"""Event-time reward accounting for neural Expected SARSA."""
from __future__ import annotations

from copy import copy
from dataclasses import replace
import math

from dual_objective import (
    CountRewardProfile, UtilityRewardProfile, REWARD_COMPONENT_NAMES,
    _reset_reward_cursors, physical_episode_reward_attribution,
)
from task_generator import TaskStatus


# Serialized reward identity used by existing checkpoints and evaluation reports.
REWARD_VERSION = "sarsa-v3-event-time-v1"


class EventRewardLedger:
    """Difference of observable cumulative rewards; never mutates runtime tasks.

    A task's reward is emitted when its underlying event becomes observable.
    Unfinished losses occur only at the horizon; no penalty is spread over all
    historical assignments. Repeated snapshots are idempotent.
    """
    def __init__(self, objective, utility_profile=None, horizon=1800.):
        self.objective=objective
        self.horizon=float(horizon)
        if objective == "count":
            self.profile=CountRewardProfile(horizon_seconds=horizon)
        elif objective == "utility_v2" and isinstance(utility_profile,UtilityRewardProfile):
            self.profile=replace(utility_profile,safety_observation="webots_physical")
        else:
            raise ValueError("SARSA utility reward profile is required")
        self.total=0.
        self.now=0.
        self.collisions=0
        self.finalized=False
        self.events=[]
        self.commits=[]
        self.latest={}
        self.cache={}
        self.task_rewards={}
        self.components={name:0. for name in REWARD_COMPONENT_NAMES}
        self.extra={"reward_defer":0.,"reward_invalid":0.}

    def note_commit(self,assignment,now):
        assigned=assignment.task.assignment_time
        if assigned is None or float(assigned)>float(now)+1e-8:
            raise ValueError('SARSA commit lacks a current runtime assignment timestamp')
        # Match the runtime's sub-nanosecond arrival tolerance. Never replace
        # its canonical timestamp with a slightly earlier accumulated clock.
        committed_at=max(float(now),float(assigned),float(assignment.task.arrival_time))
        row={"task_id":int(assignment.task.task_id),"committed_at":committed_at,
             "ideal_distance":float(assignment.task.ideal_distance)}
        self.commits.append(row)
        self.latest[row['task_id']]=row

    def action_penalty(self,kind,now):
        if self.finalized or kind not in {"defer","invalid"}:
            raise ValueError("invalid SARSA action penalty")
        value=0. if self.objective=="count" else -getattr(self.profile,"b_"+kind)
        self.extra['reward_'+kind]+=value
        self.total+=value
        self.events.append({"time":float(now),"kind":kind,"reward":value})

    def observe(self,tasks,now,collision_count=0,*,final=False):
        now=float(now)
        if (not math.isfinite(now) or now<self.now or now>self.horizon+1e-8 or
            isinstance(collision_count,bool) or not isinstance(collision_count,int) or
            collision_count<self.collisions or
            (final and not math.isclose(now,self.horizon,abs_tol=1e-8))):
            raise ValueError("invalid SARSA reward observation clock/collision count")
        if self.finalized:
            raise ValueError("SARSA reward ledger already finalized")
        tasks=[t for t in tasks if t.arrival_time<=now+1e-9 and t.arrival_time<self.horizon]
        if len({t.task_id for t in tasks})!=len(tasks):
            raise ValueError("duplicate SARSA reward task IDs")
        if not set(self.task_rewards).issubset({t.task_id for t in tasks}):
            raise ValueError("SARSA reward observation dropped previously observed tasks")
        components={name:0. for name in REWARD_COMPONENT_NAMES}
        for task in tasks:
            if task.completion_time is not None and task.completion_time>now+1e-8:
                raise ValueError("SARSA reward contains a future completion")
            latest=self.latest.get(task.task_id)
            fingerprint=(task.status,task.assignment_time,task.completion_time,
                task.ideal_distance,task.actual_distance,task.candidate_reward_eligible,
                bool(task.deadline_time is not None and now>task.deadline_time),final,
                tuple(latest.values()) if latest else None)
            cached=self.cache.get(task.task_id)
            if cached is None or cached[0]!=fingerprint:
                clone=copy(task)
                if latest:
                    clone.assignment_time=latest['committed_at']
                    clone.ideal_distance=latest['ideal_distance']
                _reset_reward_cursors(clone)
                rows=[]
                if self.objective=='utility_v2' and clone.assignment_time is not None:
                    rows.append(self.profile.transition([clone],[],dispatch_task=clone,
                        horizon_seconds=self.horizon,runtime_mode='webots'))
                events=[]
                if clone.status==TaskStatus.COMPLETED:
                    events.append({'type':'task_completed','task_id':clone.task_id})
                if self.objective=='utility_v2':
                    events.extend(clone.deadline_events(now,horizon_seconds=self.horizon,final=final))
                if final:events.append({'type':'episode_horizon','current_time':self.horizon})
                rows.append(self.profile.transition([clone],events,horizon_seconds=self.horizon,runtime_mode='webots'))
                values={name:sum(float(row.get(name) or 0.) for row in rows) for name in REWARD_COMPONENT_NAMES}
                reward=sum(values.values())
                delta=reward-self.task_rewards.get(task.task_id,0.)
                if delta:self.events.append({'time':now,'kind':'task_event','task_id':task.task_id,'reward':delta})
                self.task_rewards[task.task_id]=reward
                self.cache[task.task_id]=(fingerprint,values)
            for name,value in self.cache[task.task_id][1].items():components[name]+=value
        if self.objective=='utility_v2':
            components['reward_collision']=-self.profile.b_collision*collision_count
            if collision_count>self.collisions:
                self.events.append({'time':now,'kind':'physical_collision',
                    'reward':-self.profile.b_collision*(collision_count-self.collisions)})
        for name,value in self.extra.items():components[name]+=value
        previous=self.total
        self.components=components
        self.total=float(sum(components.values()))
        self.now=now;self.collisions=collision_count;self.finalized=final
        if not math.isclose(sum(e['reward'] for e in self.events),self.total,abs_tol=1e-7):
            raise RuntimeError('SARSA event rewards do not conserve cumulative return')
        if final and self.commits:
            reference=physical_episode_reward_attribution(tasks,self.commits,objective=self.objective,
                utility_profile=self.profile if self.objective=='utility_v2' else None,
                collision_count=collision_count,horizon_seconds=self.horizon)
            expected=reference['reward_audit']['reward_total']+sum(self.extra.values())
            if not math.isclose(self.total,expected,abs_tol=1e-7):
                raise RuntimeError('SARSA event return disagrees with existing objective contract')
        return self.total-previous

    def report(self):
        return {'version':REWARD_VERSION,'reward_profile_hash':self.profile.sha256,
                'reward_total':self.total,'components':self.components,
                'event_count':len(self.events),'events':self.events,
                'task_reward_by_id':{str(k):v for k,v in self.task_rewards.items()}}
