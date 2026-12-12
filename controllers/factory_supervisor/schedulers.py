"""Shared scheduling contracts and the supported scheduler factory."""

import math
import time
import numpy as np
from dataclasses import dataclass, field
from typing import Callable, List, Dict, Optional, Tuple, Any
from abc import ABC, abstractmethod
from task_generator import TransportTask
from config import TaskStatus, RobotState, MIN_TASK_BATTERY


class ModelValidationError(RuntimeError):
    """Raised when a learned scheduler checkpoint is absent or incompatible."""


@dataclass(frozen=True)
class SchedulingContext:
    """Algorithm-independent snapshot used to validate a proposed assignment."""

    current_time: float = 0.0
    congestion_map: Optional[List[List[float]]] = None
    path_cost_provider: Optional[Callable[[int, TransportTask], float]] = None
    failed_pairs: frozenset = frozenset()
    map_context: Any = None
    traffic_context: Any = None
    configuration: Dict[str, Any] = field(default_factory=dict)
    random_generator: Any = None


@dataclass(frozen=True)
class Assignment:
    robot_id: int
    task: TransportTask
    estimated_cost: Optional[float] = None


@dataclass
class SchedulerResult:
    assignments: List[Assignment] = field(default_factory=list)
    objective_value: Optional[float] = None
    computation_time: float = 0.0
    is_feasible: bool = False
    algorithm_name: str = ""
    diagnostics: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CostMatrix:
    robot_ids: Tuple[int, ...]
    tasks: Tuple[TransportTask, ...]
    values: np.ndarray
    feasible: np.ndarray
    # The operational matrix floors negative priority/waiting-adjusted costs
    # at zero.  Objective-specific training experts also need the value before
    # that irreversible floor so they can remove those bonuses exactly.
    unfloored_values: Optional[np.ndarray] = None


def validate_assignment(assignment: Optional[Assignment],
                        pending_tasks: List[TransportTask],
                        robot_states: Dict[int, dict],
                        context: Optional[SchedulingContext] = None
                        ) -> Tuple[bool, str]:
    """Validate one mutually-exclusive robot/task assignment without side effects."""
    if assignment is None:
        return False, "empty_assignment"
    if assignment.robot_id not in robot_states:
        return False, "unknown_robot"
    task_by_id = {task.task_id: task for task in pending_tasks}
    if len(task_by_id) != len(pending_tasks):
        return False, "duplicate_task_id"
    if assignment.task.task_id not in task_by_id:
        return False, "unknown_task"
    canonical_task = task_by_id[assignment.task.task_id]
    if canonical_task is not assignment.task:
        return False, "noncanonical_task_object"
    if assignment.task.status != TaskStatus.PENDING:
        return False, "task_not_pending"
    robot = robot_states[assignment.robot_id]
    if robot.get("state") != RobotState.IDLE:
        return False, "robot_not_idle"
    if robot.get("current_task") is not None:
        return False, "robot_has_task"
    if robot.get("faulted", False) or robot.get("failed", False):
        return False, "robot_faulted"
    if robot.get("battery", 100.0) <= MIN_TASK_BATTERY:
        return False, "battery_too_low"
    context = context or SchedulingContext()
    if (assignment.robot_id, assignment.task.task_id) in context.failed_pairs:
        return False, "pair_temporarily_blocked"
    if assignment.estimated_cost is not None and not math.isfinite(assignment.estimated_cost):
        return False, "nonfinite_cost"
    if context.path_cost_provider is not None:
        try:
            cost = float(context.path_cost_provider(assignment.robot_id, assignment.task))
        except Exception as exc:
            return False, f"path_cost_error:{type(exc).__name__}"
        if not math.isfinite(cost) or cost < 0:
            return False, "unreachable"
    return True, "ok"


def validate_assignments(assignments: List[Assignment],
                         pending_tasks: List[TransportTask],
                         robot_states: Dict[int, dict],
                         context: Optional[SchedulingContext] = None
                         ) -> Tuple[bool, str]:
    """Validate a complete matching, including cross-assignment uniqueness."""
    if not assignments:
        return False, "empty_assignments"
    robot_ids = [item.robot_id for item in assignments]
    task_ids = [item.task.task_id for item in assignments]
    if len(robot_ids) != len(set(robot_ids)):
        return False, "duplicate_robot_assignment"
    if len(task_ids) != len(set(task_ids)):
        return False, "duplicate_task_assignment"
    for assignment in assignments:
        valid, reason = validate_assignment(
            assignment, pending_tasks, robot_states, context)
        if not valid:
            return False, reason
    return True, "ok"


# ABSTRACT BASE SCHEDULER

class BaseScheduler(ABC):
    """Abstract base class for all task schedulers."""
    
    def __init__(self, name: str):
        self.name = name
        self.assignments_made = 0
    
    @abstractmethod
    def assign_task(self, 
                    pending_tasks: List[TransportTask],
                    robot_states: Dict[int, dict],
                    congestion_map: Optional[List[List[float]]] = None
                    ) -> Optional[Tuple[int, TransportTask]]:
        """
        Select a task and assign it to a robot.
        
        Args:
            pending_tasks: List of unassigned tasks.
            robot_states: Dict of robot_id -> {
                'position': (x, z),
                'state': RobotState,
                'battery': float,
                'current_task': Optional[TransportTask],
            }
            congestion_map: Optional congestion grid.
            
        Returns:
            Tuple of (robot_id, task) or None if no assignment possible.
        """
        pass
    
    def get_idle_robots(self, robot_states: Dict[int, dict]) -> List[int]:
        """Get list of robot IDs that are idle and available for tasks.

        A robot is "available" iff:
          - state is IDLE  (NOT charging, NOT returning to charge, etc.)
          - battery > MIN_TASK_BATTERY (15%)  — prevent assigning a task
            the robot can't physically finish.
        """
        return [rid for rid, state in robot_states.items()
                if state['state'] == RobotState.IDLE
                and state.get('battery', 100) > MIN_TASK_BATTERY]
    
    def reset(self):
        """Reset scheduler state for new experiment."""
        self.assignments_made = 0

    def assign(self, pending_tasks: List[TransportTask],
               robot_states: Dict[int, dict],
               context: Optional[SchedulingContext] = None) -> SchedulerResult:
        """Structured, validated adapter around the legacy assign_task interface."""
        context = context or SchedulingContext()
        started = time.perf_counter()
        try:
            pair = self.assign_task(pending_tasks, robot_states,
                                    context.congestion_map)
            assignment = Assignment(pair[0], pair[1]) if pair else None
            feasible, reason = validate_assignment(
                assignment, pending_tasks, robot_states, context)
        except Exception as exc:
            assignment = None
            feasible = False
            reason = f"scheduler_exception:{type(exc).__name__}"
        elapsed = time.perf_counter() - started
        return SchedulerResult(
            assignments=[assignment] if feasible and assignment else [],
            objective_value=assignment.estimated_cost if assignment else None,
            computation_time=elapsed,
            is_feasible=feasible,
            algorithm_name=self.name,
            diagnostics={"reason": reason},
        )

    def on_assignment_committed(self, assignment: Assignment) -> None:
        """Record side effects only after Supervisor commits a feasible path."""
        self.assignments_made += 1

    def on_assignment_rejected(self, assignment: Optional[Assignment],
                               reason: str) -> None:
        """Hook for algorithm diagnostics; intentionally side-effect free by default."""
        return None


# FIRST-COME-FIRST-SERVED (FCFS) SCHEDULER

class FCFSScheduler(BaseScheduler):
    """
    First-Come-First-Served scheduler.
    Assigns the oldest pending task to the first available idle robot.
    Simple, fast, but ignores robot locations and workload balance.
    """
    
    def __init__(self):
        super().__init__("FCFS")
    
    def assign_task(self, pending_tasks, robot_states, congestion_map=None):
        result = self.assign(
            pending_tasks, robot_states,
            SchedulingContext(congestion_map=congestion_map))
        if not result.assignments:
            return None
        item = result.assignments[0]
        return item.robot_id, item.task

    def assign(self, pending_tasks, robot_states,
               context: Optional[SchedulingContext] = None) -> SchedulerResult:
        """Select the oldest task that has at least one feasible robot.

        FCFS orders tasks, not robot/task pairs.  An unreachable oldest task
        therefore cannot prevent a later pending task from being dispatched.
        Once the first dispatchable task is found, its lowest-cost feasible
        robot is selected deterministically.
        """
        context = context or SchedulingContext()
        started = time.perf_counter()
        try:
            matrix = build_cost_matrix(pending_tasks, robot_states, context)
        except ValueError as exc:
            return SchedulerResult(
                computation_time=time.perf_counter() - started,
                algorithm_name=self.name,
                diagnostics={"reason": str(exc)})

        columns = sorted(
            range(len(matrix.tasks)),
            key=lambda column: (
                matrix.tasks[column].arrival_time,
                matrix.tasks[column].task_id,
            ),
        )
        for column in columns:
            feasible_rows = [
                row for row in range(len(matrix.robot_ids))
                if matrix.feasible[row, column]
            ]
            if not feasible_rows:
                continue
            row = min(
                feasible_rows,
                key=lambda candidate: (
                    float(matrix.values[candidate, column]),
                    matrix.robot_ids[candidate],
                ),
            )
            return _result_from_matching(
                self.name, matrix, [(row, column)], pending_tasks,
                robot_states, context, started,
                diagnostics={
                    "reason": "ok",
                    "policy_order": "arrival_time_then_task_id",
                    "cost_source": (
                        "path" if context.path_cost_provider else "euclidean"),
                },
            )

        return _result_from_matching(
            self.name, matrix, [], pending_tasks, robot_states, context,
            started,
            diagnostics={
                "reason": "no_feasible_pair",
                "policy_order": "arrival_time_then_task_id",
            },
        )


# NEAREST-NEIGHBOUR SCHEDULER

class NearestNeighbourScheduler(BaseScheduler):
    """
    Nearest-Neighbour scheduler.
    For each pending task, assigns it to the closest idle robot.
    Reduces empty travel distance but may lead to unbalanced workloads.
    """
    
    def __init__(self):
        super().__init__("NearestNeighbour")
    
    def assign_task(self, pending_tasks, robot_states, congestion_map=None):
        result = self.assign(
            pending_tasks, robot_states,
            SchedulingContext(congestion_map=congestion_map))
        if not result.assignments:
            return None
        item = result.assignments[0]
        return item.robot_id, item.task

    def assign(self, pending_tasks, robot_states,
               context: Optional[SchedulingContext] = None) -> SchedulerResult:
        """Select the cheapest non-blocked pair using the shared cost contract."""
        context = context or SchedulingContext()
        started = time.perf_counter()
        try:
            matrix = build_cost_matrix(pending_tasks, robot_states, context)
        except ValueError as exc:
            return SchedulerResult(
                computation_time=time.perf_counter() - started,
                algorithm_name=self.name,
                diagnostics={"reason": str(exc)})
        best = None
        diagnostics = {
            "reason": "no_feasible_pair",
            "cost_source": ("path" if context.path_cost_provider else "euclidean"),
        }
        for row, robot_id in enumerate(matrix.robot_ids):
            for column, task in enumerate(matrix.tasks):
                if not matrix.feasible[row, column]:
                    continue
                cost = float(matrix.values[row, column])
                candidate = Assignment(robot_id, task, cost)
                feasible, reason = validate_assignment(
                    candidate, pending_tasks, robot_states, context)
                if feasible and (best is None or cost < best.estimated_cost):
                    best = candidate
                elif not feasible:
                    diagnostics["last_rejection"] = reason
        elapsed = time.perf_counter() - started
        if best is None:
            return SchedulerResult(
                computation_time=elapsed, is_feasible=False,
                algorithm_name=self.name, diagnostics=diagnostics)
        return SchedulerResult(
            assignments=[best], objective_value=best.estimated_cost,
            computation_time=elapsed, is_feasible=True,
            algorithm_name=self.name,
            diagnostics={
                "reason": "ok",
                "cost_source": (
                    "path" if context.path_cost_provider else "euclidean"),
            },
        )


# ROUND-ROBIN SCHEDULER

def _unfloored_pair_cost(robot_id: int, task: TransportTask,
                         robot_states: Dict[int, dict],
                         context: SchedulingContext) -> float:
    if context.path_cost_provider is not None:
        try:
            travel = float(context.path_cost_provider(robot_id, task))
        except Exception:
            return float("inf")
        if not math.isfinite(travel) or travel < 0:
            return float("inf")
    else:
        robot_pos = robot_states[robot_id]["position"]
        pickup = task.pickup_position
        delivery = task.delivery_position
        empty = math.hypot(robot_pos[0] - pickup[0], robot_pos[1] - pickup[1])
        loaded = math.hypot(pickup[0] - delivery[0], pickup[1] - delivery[1])
        travel = empty + loaded
    weights = {
        "travel": 1.0,
        "priority": 1.0,
        "waiting": 0.01,
        "congestion": 0.05,
    }
    weights.update(context.configuration.get("cost_weights", {}))
    waiting = max(0.0, context.current_time - float(task.arrival_time))
    congestion = 0.0
    grid = context.congestion_map
    if grid and grid[0]:
        height, width = len(grid), len(grid[0])
        resolution = float(context.configuration.get(
            "congestion_grid_resolution", 1.0))
        half_w, half_h = width * resolution / 2.0, height * resolution / 2.0
        samples = []
        for x, y in (task.pickup_position, task.delivery_position):
            column = int((x + half_w) / resolution)
            row = int((y + half_h) / resolution)
            if 0 <= row < height and 0 <= column < width:
                samples.append(float(grid[row][column]))
        congestion = sum(samples) / len(samples) if samples else 0.0
    cost = (
        weights["travel"] * travel
        - weights["priority"] * max(0.0, float(task.priority) - 1.0)
        - weights["waiting"] * waiting
        + weights["congestion"] * congestion
    )
    return float(cost)


def _pair_cost(robot_id: int, task: TransportTask,
               robot_states: Dict[int, dict],
               context: SchedulingContext) -> float:
    cost = _unfloored_pair_cost(robot_id, task, robot_states, context)
    return max(0.0, cost) if math.isfinite(cost) else float("inf")


def build_cost_matrix(pending_tasks: List[TransportTask],
                      robot_states: Dict[int, dict],
                      context: Optional[SchedulingContext] = None
                      ) -> CostMatrix:
    """Build the single shared robot-row/task-column cost matrix."""
    context = context or SchedulingContext()
    task_ids = [task.task_id for task in pending_tasks]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("duplicate task IDs are not allowed")
    robots = tuple(sorted(
        rid for rid, state in robot_states.items()
        if state.get("state") == RobotState.IDLE
        and state.get("current_task") is None
        and state.get("battery", 100.0) > MIN_TASK_BATTERY
        and not state.get("faulted", False)
        and not state.get("failed", False)))
    tasks = tuple(sorted(
        (task for task in pending_tasks if task.status == TaskStatus.PENDING),
        key=lambda task: task.task_id))
    values = np.full((len(robots), len(tasks)), np.inf, dtype=float)
    unfloored_values = np.full_like(values, np.inf)
    feasible = np.zeros_like(values, dtype=bool)
    for row, robot_id in enumerate(robots):
        for column, task in enumerate(tasks):
            if (robot_id, task.task_id) in context.failed_pairs:
                continue
            unfloored_cost = _unfloored_pair_cost(
                robot_id, task, robot_states, context)
            if math.isfinite(unfloored_cost):
                unfloored_values[row, column] = unfloored_cost
                values[row, column] = max(0.0, unfloored_cost)
                feasible[row, column] = True
    return CostMatrix(
        robots, tasks, values, feasible,
        unfloored_values=unfloored_values)


def _result_from_matching(name: str, matrix: CostMatrix,
                          pairs: List[Tuple[int, int]],
                          pending_tasks: List[TransportTask],
                          robot_states: Dict[int, dict],
                          context: SchedulingContext,
                          started: float,
                          diagnostics: Optional[Dict[str, Any]] = None
                          ) -> SchedulerResult:
    assignments = []
    for row, column in pairs:
        if (row < 0 or column < 0 or
                row >= len(matrix.robot_ids) or column >= len(matrix.tasks) or
                not matrix.feasible[row, column]):
            continue
        candidate = Assignment(
            matrix.robot_ids[row], matrix.tasks[column],
            float(matrix.values[row, column]))
        valid, _ = validate_assignment(
            candidate, pending_tasks, robot_states, context)
        if valid:
            assignments.append(candidate)
    matching_valid, matching_reason = validate_assignments(
        assignments, pending_tasks, robot_states, context)
    if not matching_valid:
        assignments = []
    objective = (sum(item.estimated_cost for item in assignments)
                 if assignments else None)
    info = dict(diagnostics or {})
    info.setdefault(
        "reason", "ok" if assignments else matching_reason)
    info["matching_size"] = len(assignments)
    info["runtime_commit_contract"] = "first_assignment_only"
    info["unattempted_solution_pairs"] = max(0, len(assignments) - 1)
    if assignments:
        first = assignments[0]
        info["first_assignment"] = {
            "robot_id": first.robot_id,
            "task_id": first.task.task_id,
            "estimated_cost": first.estimated_cost,
        }
    return SchedulerResult(
        assignments=assignments,
        objective_value=objective,
        computation_time=time.perf_counter() - started,
        is_feasible=bool(assignments),
        algorithm_name=name,
        diagnostics=info,
    )


# PPO-BASED DEEP RL SCHEDULER

SUPPORTED_SCHEDULERS = (
    "NearestNeighbour",
    "FCFS",
    "TrafficHungarian",
    "LearnedHungarian",
    "GraphImitation",
    "NeuralSARSA",
    "GraphPPO",
    "DQN",
    "RainbowDQN",
)


def _retained_fallback(scheduler_type: str, error: Exception):
    fallback = NearestNeighbourScheduler()
    fallback.name = f"{scheduler_type}_FALLBACK_NEAREST_NEIGHBOUR"
    fallback.fallback_reason = str(error)
    print(f"[Scheduler] {scheduler_type} unavailable; "
          f"using NearestNeighbour: {error}")
    return fallback


def create_scheduler(scheduler_type: str, model_path: Optional[str] = None,
                     *, seed: int = 42,
                     allow_safe_fallback: bool = True) -> BaseScheduler:
    """Create one of the schedulers exposed by this project."""
    if scheduler_type not in SUPPORTED_SCHEDULERS:
        raise ValueError(
            f"Unknown scheduler type: {scheduler_type}. "
            f"Available: {list(SUPPORTED_SCHEDULERS)}")

    if scheduler_type == "FCFS":
        return FCFSScheduler()
    if scheduler_type == "NearestNeighbour":
        return NearestNeighbourScheduler()

    try:
        if scheduler_type == "TrafficHungarian":
            from graph_expert_scheduler import TrafficHungarianScheduler
            return TrafficHungarianScheduler(model_path)

        if scheduler_type in {"LearnedHungarian", "GraphImitation"}:
            from learning_scheduler import (
                GraphImitationScheduler, LearnedCostHungarianScheduler)
            scheduler_class = (
                LearnedCostHungarianScheduler
                if scheduler_type == "LearnedHungarian"
                else GraphImitationScheduler)
            return scheduler_class(model_path)

        if scheduler_type == "NeuralSARSA":
            from neural_sarsa_runtime import NeuralSARSAScheduler
            return NeuralSARSAScheduler(model_path, seed=seed)

        from rl_schedulers import RLSchedulerSafetyWrapper
        if scheduler_type == "GraphPPO":
            from graph_ppo_scheduler import GraphPPOScheduler
            scheduler = GraphPPOScheduler(model_path, seed=seed)
        elif scheduler_type == "DQN":
            from rl_schedulers import DQNScheduler
            scheduler = DQNScheduler(model_path, seed=seed)
        else:
            from advanced_rl_schedulers import RainbowDQNScheduler
            scheduler = RainbowDQNScheduler(model_path, seed=seed)
        return RLSchedulerSafetyWrapper(scheduler)
    except ModelValidationError as exc:
        if not allow_safe_fallback:
            raise
        return _retained_fallback(scheduler_type, exc)
