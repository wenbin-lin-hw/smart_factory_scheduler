"""Evaluate one frozen policy on a registered validation or Webots episode."""

import argparse
from pathlib import Path

import run_experiments
import run_strict_1800_workflow as strict
import run_webots_1800_workflow as physical
from evaluation_purity import pure_policy_eligibility
from policy_runtime import episode_input, policy_spec, sarsa_episode


def check_model(scheduler, objective, model):
    if scheduler in strict.EVALUATED_NON_AI_SCHEDULERS:
        if model is not None:
            raise ValueError("FCFS and NearestNeighbour take no model")
        return None
    if model is None or not model.is_file():
        raise ValueError(f"{scheduler} requires an existing --model")
    if scheduler in strict.TRAINABLE_ALGORITHMS:
        spec = policy_spec(scheduler, objective)
        identity = strict.load_json(strict.model_identity_path(model))
        if not isinstance(identity, dict):
            raise ValueError("Keep the .identity.json beside the model")
        if (identity.get("scheduler"), identity.get("objective")) != (scheduler, objective):
            raise strict.ModelValidationError(
                f"Expected {scheduler}/{objective}, found "
                f"{identity.get('scheduler')}/{identity.get('objective')}")
        for key in ("training_parameters", "trial_config_sha256"):
            spec[key] = identity.get(key)
        strict.validate_model_identity(spec, model)
    elif scheduler == "TrafficHungarian":
        scheduler_obj = strict.create_scheduler(
            scheduler, model, allow_safe_fallback=False)
        if scheduler_obj.identity.objective != objective:
            raise ValueError("TrafficHungarian objective mismatch")
    elif scheduler == "NeuralSARSA":
        from neural_sarsa_agent import NeuralSARSAAgent
        NeuralSARSAAgent.load(model, objective=objective)
    return strict.sha256_file(model)


def standalone(args, manifest):
    if args.scheduler == "NeuralSARSA":
        from neural_sarsa_agent import NeuralSARSAAgent
        agent = NeuralSARSAAgent.load(args.model, objective=args.objective)
        return sarsa_episode(agent, manifest, args.scenario, args.seed, training=False)
    scheduler = strict.create_scheduler(
        args.scheduler, str(args.model) if args.model else None,
        seed=args.seed, allow_safe_fallback=False)
    return strict.evaluate_frozen_scheduler(
        scheduler, manifest, args.scenario, args.seed, args.objective)


def webots(args, directory):
    envelope, _ = physical.run_or_resume_episode(
        canonical_path=directory / "result.json", webots=args.webots,
        scenario=args.scenario, seed=args.seed,
        manifest=strict.manifest_path("final_evaluation", args.scenario, args.seed),
        scheduler=args.scheduler, model_path=args.model, fine_tune_objective=None)
    result = envelope["result"]
    formal = result["formal_evaluation"]
    summary = result["summary_metrics"]
    return {
        "scenario": args.scenario, "seed": args.seed,
        "duration_seconds": strict.DURATION_SECONDS,
        "runtime_mode": "webots",
        "completed_tasks": formal["count_evaluation"]["total_tasks_completed"],
        "utility_score_deadline_v2":
            formal["utility_v2_evaluation"]["utility_score_deadline_v2"],
        "physical_collision_count": summary["physical_collision_count"],
        **pure_policy_eligibility(summary),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheduler", choices=run_experiments.SCHEDULER_TYPES,
                        required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--objective", choices=strict.TRAINABLE_OBJECTIVES, default="count")
    parser.add_argument("--scenario", choices=strict.SCENARIOS, default="A")
    parser.add_argument("--runtime", choices=("standalone", "webots"), default="standalone")
    parser.add_argument("--webots", type=Path, default=run_experiments.default_webots())
    parser.add_argument("--seed", type=int, help="Default 31000 standalone, 61000 Webots")
    parser.add_argument("--output-dir", type=Path, default=strict.ROOT / "results" / "validation")
    args = parser.parse_args()
    if args.runtime == "standalone":
        partition, seeds = "standalone_validation", strict.VALIDATION_SEEDS
    else:
        partition, seeds = "final_evaluation", strict.FINAL_EVALUATION_SEEDS
    if args.seed is None:
        args.seed = seeds[0]
    if args.seed not in seeds:
        parser.error(f"Use {partition} seeds {seeds}")
    manifest = episode_input(partition, args.scenario, args.seed)
    try:
        digest = check_model(args.scheduler, args.objective, args.model)
    except (ValueError, strict.ModelValidationError) as exc:
        parser.error(str(exc))
    directory = (args.output_dir.resolve() / partition / args.scheduler /
                 args.objective / (digest or "baseline")[:16] / args.scenario / str(args.seed))
    result = (standalone(args, manifest) if args.runtime == "standalone"
              else webots(args, directory))
    if args.model and strict.sha256_file(args.model) != digest:
        raise RuntimeError("Checkpoint changed during evaluation")
    result.update(scheduler=args.scheduler, objective=args.objective,
                  checkpoint_sha256=digest, partition=partition,
                  manifest_sha256=manifest["manifest_sha256"],
                  formal_protocol_sha256=strict.formal_protocol_sha256())
    strict.atomic_json(directory / "summary.json", result)
    print(f"[EVALUATED] {args.scheduler} {args.runtime} {args.scenario}/{args.seed} "
          f"count={result['completed_tasks']} "
          f"utility={result['utility_score_deadline_v2']:.4f}")
    print(directory / "summary.json")


if __name__ == "__main__":
    main()
