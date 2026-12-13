"""Common single-policy inputs and commit-aware NeuralSARSA episodes."""

from dataclasses import replace

import run_strict_1800_workflow as strict
from config import RobotState
from dual_objective import count_evaluation, utility_evaluation
from headless_training_runtime import HeadlessFactoryRuntime, HeadlessRuntimeConfig
from task_generator import load_task_manifest
from training_scenarios import factory_scenario


def policy_spec(scheduler: str, objective: str) -> dict:
    return next(dict(row) for row in strict.AI_SPECS
                if row["scheduler"] == scheduler and row["objective"] == objective)


def episode_input(partition: str, scenario: str, seed: int) -> dict:
    manifest = load_task_manifest(strict.manifest_path(partition, scenario, seed))
    key = manifest["consistency_key"]
    if (key["scenario_id"], key["seed"], key["duration_seconds"]) != (
            scenario, seed, strict.DURATION_SECONDS):
        raise ValueError(f"Unexpected manifest for {scenario}/{seed}")
    return manifest


def sarsa_episode(agent, manifest: dict, scenario: str, seed: int, *, training: bool):
    """Only advance SARSA after the runtime accepts or rejects the proposal."""
    from neural_sarsa_runtime import NeuralSARSAScheduler

    robots, tasks, context = factory_scenario(
        seed, scenario_id=scenario, duration_seconds=strict.DURATION_SECONDS,
        manifest=manifest)
    context = replace(context, configuration={
        **context.configuration, "graph_traffic_enabled": True})
    runtime = HeadlessFactoryRuntime(
        robots, tasks, context, seed=seed,
        config=HeadlessRuntimeConfig(
            episode_end_time=strict.DURATION_SECONDS, fixed_horizon=True))
    scheduler = NeuralSARSAScheduler(
        agent=agent, seed=seed, training=training, physical=False)
    profile = strict.utility_profile() if agent.objective == "utility_v2" else None
    iterations = 0
    while not runtime.is_terminal():
        iterations += 1
        if iterations > 50000:
            raise RuntimeError("headless neural SARSA made no bounded progress")
        scheduler.observe(
            runtime.tasks, runtime.current_time, utility_profile=profile)
        pending = runtime.arrived_pending_tasks()
        idle = any(
            state.get("state") == RobotState.IDLE and
            state.get("current_task") is None
            for state in runtime.robots.values())
        if idle and pending:
            decision = scheduler.assign(
                pending, runtime.robots, runtime.context)
            if decision.assignments:
                selected = decision.assignments[0]
                event = runtime.dispatch(selected)
                if event.get("type") == "assignment_committed":
                    scheduler.on_assignment_committed(selected)
                else:
                    scheduler.on_assignment_rejected(
                        selected, event.get("reason", "runtime_rejected"))
            else:
                delay = (max(0.032, scheduler.wait_until - runtime.current_time)
                         if scheduler.wait_until > runtime.current_time else 2.0)
                runtime.advance_until_event(max_seconds=delay)
        else:
            runtime.advance_until_event(max_seconds=30.0)

    learning = scheduler.finalize(
        runtime.tasks, runtime.current_time, utility_profile=profile)
    telemetry = runtime.telemetry_snapshot()
    # The commit-aware loop uses HeadlessFactoryRuntime directly. Supply
    # the same runtime labels as SchedulingEnvironment.runtime_telemetry().
    telemetry.update(runtime_mode="headless_webots_logic",
                     physics_fidelity="business_logic_only")
    strict._assert_formal_standalone_runtime({"runtime": telemetry})
    count = count_evaluation(runtime.tasks, horizon_seconds=strict.DURATION_SECONDS)
    utility = utility_evaluation(
        runtime.tasks, strict.utility_score_config(), route_distances={
            task.task_id: {
                "ideal_distance": task.ideal_distance,
                "actual_distance": task.actual_distance}
            for task in runtime.tasks if task.assignment_time is not None})
    return {
        "scenario": scenario, "seed": seed, "learning": learning,
        "duration_seconds": strict.DURATION_SECONDS,
        "runtime_mode": telemetry["runtime_mode"],
        "physics_fidelity": telemetry["physics_fidelity"],
        "completed_tasks": count["total_tasks_completed"],
        "utility_score_deadline_v2": utility["utility_score_deadline_v2"],
        "task_manifest_sha256": manifest["task_manifest_sha256"],
        "assignments_rejected": telemetry["assignments_rejected"],
    }
