"""Unified headless integration and baseline training drivers for AI schedulers."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Optional

import numpy as np

from headless_training_runtime import summarize_runtime_telemetry
from rl_environment import RLEnvironmentConfig, SchedulingEnvironment
from training_scenarios import factory_scenario


AI_ALGORITHM_NAMES = (
    "LearnedHungarian", "GraphImitation", "NeuralSARSA", "GraphPPO",
    "DQN", "RainbowDQN",
)


@dataclass(frozen=True)
class AITrainingCapability:
    policy_interface: str
    learning_method: str
    training_driver: str
    consumes_runtime_reward: bool
    headless_execution: bool = True


AI_TRAINING_CAPABILITIES = MappingProxyType({
    "LearnedHungarian": AITrainingCapability(
        "scheduler_result", "supervised_regression",
        "run_ml_scheduler_workflow", False),
    "GraphImitation": AITrainingCapability(
        "scheduler_result", "expert_imitation",
        "run_ml_scheduler_workflow", False),
    "NeuralSARSA": AITrainingCapability(
        "graph_edge_action", "neural_expected_sarsa",
        "NeuralSARSAScheduler", True, False),
    "GraphPPO": AITrainingCapability(
        "graph_edge_action", "online_actor_critic",
        "train_graph_ppo", True),
    "DQN": AITrainingCapability(
        "pair_action", "online_double_dqn",
        "train_dqn_agent", True),
    "RainbowDQN": AITrainingCapability(
        "pair_action", "online_distributional_value_learning",
        "train_online_value_agent", True),
})

if tuple(AI_TRAINING_CAPABILITIES) != AI_ALGORITHM_NAMES:
    raise RuntimeError("AI scheduler capability registry is incomplete or reordered")


def capability_report() -> dict:
    """Return the stable JSON-safe integration contract for all AI schedulers."""
    return {
        name: {
            "policy_interface": item.policy_interface,
            "learning_method": item.learning_method,
            "training_driver": item.training_driver,
            "consumes_runtime_reward": item.consumes_runtime_reward,
            "headless_execution": item.headless_execution,
        }
        for name, item in AI_TRAINING_CAPABILITIES.items()
    }


def _strict_seeds(values: Iterable[int]) -> tuple:
    seeds = tuple(values)
    if (not seeds or any(isinstance(seed, bool) or
                         not isinstance(seed, (int, np.integer))
                         for seed in seeds)):
        raise ValueError("training seeds must be integers")
    return tuple(int(seed) for seed in seeds)


def _environment(env_config=None) -> SchedulingEnvironment:
    return SchedulingEnvironment(env_config, simulation_mode="headless")


def run_scheduler_episode(scheduler, seed: int, *, max_decisions: int = 64,
                          env_config: Optional[RLEnvironmentConfig] = None
                          ) -> dict:
    """Run any project scheduler against the shared headless runtime."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if isinstance(max_decisions, bool) or not isinstance(max_decisions, int) \
            or max_decisions <= 0:
        raise ValueError("max_decisions must be a positive integer")
    environment = _environment(env_config)
    robots, tasks, context = factory_scenario(int(seed))
    environment.reset(robots, tasks, context, seed=int(seed))
    reset = getattr(scheduler, "reset", None)
    if callable(reset):
        reset()
    episode_return = 0.0
    decisions = 0
    rejected = 0
    fallback_decisions = 0
    terminated = False
    for _ in range(max_decisions):
        _, reward, terminated, truncated, info = (
            environment.step_scheduler(scheduler))
        episode_return += float(reward)
        decisions += 1
        rejected += int(bool(info.get("scheduler_output_rejected") or
                             info.get("assignment_rejected") or
                             info.get("invalid_action")))
        diagnostics = info.get("scheduler_diagnostics", {})
        fallback_decisions += int(bool(diagnostics.get("fallback", False)))
        if terminated or truncated:
            break
    return {
        "scheduler": getattr(scheduler, "name", type(scheduler).__name__),
        "seed": int(seed),
        "decisions": decisions,
        "rejected_outputs": rejected,
        "fallback_decisions": fallback_decisions,
        "terminated": bool(terminated),
        "episode_return": float(episode_return),
        "runtime": environment.runtime_telemetry(),
    }


def train_dqn_agent(agent, episode_seeds: Iterable[int], *,
                    env_config: Optional[RLEnvironmentConfig] = None,
                    max_steps: int = 64) -> dict:
    """Train the existing DQN agent on Webots-logic transitions."""
    seeds = _strict_seeds(episode_seeds)
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) \
            or max_steps <= 0:
        raise ValueError("max_steps must be a positive integer")
    environment = _environment(env_config)
    if (agent.state_dim != environment.observation_dim or
            agent.action_dim != environment.action_dim or
            agent.no_op_action != environment.no_op_action):
        raise ValueError("DQN dimensions do not match training environment")
    returns, losses, runtime_rows = [], [], []
    for seed in seeds:
        robots, tasks, context = factory_scenario(seed)
        state, _ = environment.reset(robots, tasks, context, seed=seed)
        episode_return = 0.0
        for step_index in range(max_steps):
            mask = environment.get_action_mask()
            action = agent.select_action(state, mask, training=True)
            next_state, reward, terminated, truncated, _ = (
                environment.step(action))
            done = bool(terminated or truncated or step_index + 1 >= max_steps)
            next_mask = environment.get_action_mask()
            agent.remember(
                state, action, reward, next_state, done, next_mask)
            loss = agent.train_step()
            if loss is not None:
                losses.append(float(loss))
            episode_return += float(reward)
            state = next_state
            if done:
                break
        agent.episode += 1
        returns.append(episode_return)
        runtime_rows.append(environment.runtime_telemetry())
    return {
        "episodes": len(seeds),
        "episode_seeds": list(seeds),
        "updates": len(losses),
        "mean_return": float(np.mean(returns)),
        "mean_loss": float(np.mean(losses)) if losses else None,
        "gamma": agent.config.gamma,
        "epsilon": agent.epsilon,
        "epsilon_decay_steps": agent.config.epsilon_decay_steps,
        "physical_epsilon_cap": agent.config.physical_epsilon_cap,
        "reward_attribution": "environment_action_transition",
        "runtime": summarize_runtime_telemetry(runtime_rows),
    }


