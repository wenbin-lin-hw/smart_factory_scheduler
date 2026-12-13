"""Train one scheduler on the standalone training manifests, without Webots."""

import argparse
from pathlib import Path
import statistics

import run_strict_1800_workflow as strict
from coefficient_optimizer import OPTIMIZER_VERSION, SeparableCMAES
from expert_coefficients import (default_bundle, row_from_log_multipliers,
                                 search_fields, with_optimized_rows)
from graph_expert_scheduler import expert_descriptor
from policy_runtime import episode_input, policy_spec, sarsa_episode

POLICIES = (*strict.TRAINABLE_ALGORITHMS, "NeuralSARSA", "TrafficHungarian")


def calibrate(args, episodes, output: Path):
    """Optimize only on training tasks. Compare every vector on identical tasks."""
    objective = args.objective
    if not args.generations:
        strict.atomic_json(output, expert_descriptor(objective))
        return []
    optimizer = SeparableCMAES.create(len(search_fields(objective)), seed=args.seed)
    history = []
    best = -float("inf")
    candidate_path = output.parent / "candidate.json"
    for generation in range(args.generations):
        vectors = optimizer.ask(args.population)
        scores = []
        for index, vector in enumerate(vectors):
            rows = default_bundle()["objectives"]
            rows[objective] = row_from_log_multipliers(objective, vector)
            bundle = with_optimized_rows(rows, method=OPTIMIZER_VERSION)
            descriptor = expert_descriptor(objective, bundle)
            strict.atomic_json(candidate_path, descriptor)
            values = []
            for scenario, seed in episodes:
                print(f"[SEARCH] generation={generation} candidate={index} "
                      f"{scenario}/{seed}", flush=True)
                scheduler = strict.create_scheduler(
                    args.scheduler, candidate_path, seed=seed, allow_safe_fallback=False)
                data = episode_input("standalone_training", scenario, seed)
                result = strict.evaluate_frozen_scheduler(
                    scheduler, data, scenario, seed, objective)
                if not result["pure_policy_eligible"]:
                    raise RuntimeError("Candidate produced invalid scheduling decisions")
                values.append(result["completed_tasks"] if objective == "count"
                              else result["utility_score_deadline_v2"])
            scores.append(statistics.fmean(values))
            if scores[-1] > best:
                best = scores[-1]
                strict.atomic_json(output, descriptor)
        history.append({"generation": generation, "vectors": vectors.tolist(),
                        "scores": scores, "best_score": best})
        optimizer = optimizer.tell(vectors, scores)
    candidate_path.unlink()
    return history


def train(args, episodes, root: Path):
    if args.scheduler == "TrafficHungarian":
        model = root / "model.json"
        return model, calibrate(args, episodes, model)
    if args.scheduler == "NeuralSARSA":
        from neural_sarsa_agent import NeuralSARSAAgent
        agent = NeuralSARSAAgent(args.objective, seed=args.seed, device=args.device)
        final = root / "model.pt"
    else:
        spec = policy_spec(args.scheduler, args.objective)
        previous = spec["source"]  # The strict workflow treats this as a fresh start.
        final = root / ("model" + spec["extension"])
    history, transitions = [], []
    for index, (scenario, seed) in enumerate(episodes, 1):
        print(f"[TRAIN] {args.scheduler} {args.objective} "
              f"{index}/{len(episodes)} {scenario}/{seed}", flush=True)
        data = episode_input("standalone_training", scenario, seed)
        directory = root / "episodes" / f"{index:04d}_{scenario}_{seed}"
        model = directory / final.name
        if args.scheduler == "NeuralSARSA":
            metrics = sarsa_episode(agent, data, scenario, seed, training=True)
            agent.save(model)
        else:
            artifact = directory / "transitions.npz"
            metrics = strict.run_headless_episode(
                spec, previous, model, artifact, data, scenario, seed,
                transitions, fit_supervised=True)
            if artifact.is_file():
                transitions.append(artifact)
            previous = model
        record = {"scenario": scenario, "seed": seed,
                  "manifest_sha256": data["manifest_sha256"],
                  "checkpoint_sha256": strict.sha256_file(model), "metrics": metrics}
        strict.atomic_json(directory / "result.json", record)
        history.append(str(directory.relative_to(root)))
    if args.scheduler == "NeuralSARSA":
        NeuralSARSAAgent.load(model, objective=args.objective, device=args.device)
        strict.atomic_copy(model, final)
    else:
        strict.atomic_copy_model(spec, model, final)
    return final, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheduler", choices=POLICIES, required=True)
    parser.add_argument("--objective", choices=strict.TRAINABLE_OBJECTIVES, default="count")
    parser.add_argument("--scenario", choices=(*strict.SCENARIOS, "all"), default="A")
    parser.add_argument("--seed", type=int, default=strict.TRAINING_SEEDS[0],
                        help="First standalone training seed")
    parser.add_argument("--rounds", type=int, default=1,
                        help="Consecutive training seeds per selected scenario")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu",
                        help="NeuralSARSA only")
    parser.add_argument("--generations", type=int, default=0,
                        help="TrafficHungarian CMA-ES generations (0 exports defaults)")
    parser.add_argument("--population", type=int, help="TrafficHungarian candidates per generation")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    seeds = range(args.seed, args.seed + args.rounds)
    if (not 1 <= args.rounds <= len(strict.TRAINING_SEEDS)
            or not set(seeds).issubset(strict.TRAINING_SEEDS)):
        parser.error("Choose consecutive training seeds within 21000..21199")
    if args.generations < 0 or (args.generations and args.scheduler != "TrafficHungarian"):
        parser.error("--generations is a nonnegative TrafficHungarian option")
    if args.population is not None and (not args.generations or args.population < 2):
        parser.error("--population requires --generations and at least two candidates")
    if args.device != "cpu" and args.scheduler != "NeuralSARSA":
        parser.error("--device applies only to NeuralSARSA")
    scenarios = strict.SCENARIOS if args.scenario == "all" else (args.scenario,)
    episodes = [(scenario, seed) for seed in seeds for scenario in scenarios]
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        parser.error("Choose an empty --output-dir to protect existing checkpoints")
    model, history = train(args, episodes, root)
    strict.create_scheduler(args.scheduler, str(model), seed=args.seed,
                            allow_safe_fallback=False)
    strict.atomic_json(root / "training.json", {
        "scheduler": args.scheduler, "objective": args.objective,
        "partition": "standalone_training", "model": model.name,
        "checkpoint_sha256": strict.sha256_file(model),
        "episodes": episodes if history else [], "history": history,
        "formal_protocol_sha256": strict.formal_protocol_sha256()})
    print(f"[MODEL] {model}")


if __name__ == "__main__":
    main()
