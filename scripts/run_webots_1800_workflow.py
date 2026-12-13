"""Resumable Webots-physical fine tuning and all-scheduler evaluation.

Every formal episode is exactly 1800 simulation seconds.  A completed episode
is copied to a canonical, atomically-written ``result.json``.  Resume accepts
only canonical files whose runtime, manifest, scoring contract, physical
collision observation, and input checkpoint hash still match.  An interrupted
episode is intentionally restarted; prior episodes and balanced-round PPO
checkpoints are retained.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SUPERVISOR_DIR = ROOT / "controllers" / "factory_supervisor"
for entry in (str(ROOT / "scripts"), str(SUPERVISOR_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import run_experiments  # noqa: E402
from config import RL_ENVIRONMENT_VERSION  # noqa: E402
from evaluation_purity import PURE_POLICY_COUNTERS, pure_policy_eligibility  # noqa: E402
from task_generator import load_task_manifest
from webots_finetune_guard import FINAL_EVALUATION_SEEDS
from learning_scheduler import (  # noqa: E402
    FEATURE_VERSION, GRAPH_FEATURE_NAMES, PAIR_FEATURE_NAMES,
    TRAFFIC_PAIR_FEATURE_NAMES, TRAFFIC_PAIR_FEATURE_VERSION, TRAFFIC_VERSION,
    WEBOTS_SHARED_SUPERVISION_VERSION,
)
from dual_objective import CountRewardProfile  # noqa: E402


DURATION_SECONDS = 1800.0
ATOMIC_REPLACE_ATTEMPTS = 20
ATOMIC_REPLACE_INITIAL_DELAY_SECONDS = 0.025
ATOMIC_REPLACE_MAX_DELAY_SECONDS = 0.25
_RETRYABLE_WINDOWS_REPLACE_ERRORS = {5, 32, 33}
# Physical fine tuning must keep committed actions on-policy.  The production
# 50 ms inference gate remains active during evaluation, but collection gets a
# generous wall-clock ceiling so a dense path-cost query cannot turn a normal
# temporary wait state into a false training failure.
PHYSICAL_FINE_TUNE_TIMEOUT_SECONDS = 5.0
SCENARIOS = ("A", "B", "C")
CALIBRATION = ROOT / "config" / "formal_1800" / "calibration.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _replace_with_retry(source: Path, destination: Path) -> None:
    """Replace a file despite short-lived Windows reader/AV locks.

    Windows can reject ``os.replace`` while another process has the target
    open, even when that process is only reading it.  The report generator and
    monitor both read workflow state while training updates it, so a transient
    sharing violation must not terminate a multi-hour resumable workflow.
    Non-locking failures still fail immediately.
    """
    delay = ATOMIC_REPLACE_INITIAL_DELAY_SECONDS
    for attempt in range(ATOMIC_REPLACE_ATTEMPTS):
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            retryable = (
                isinstance(error, PermissionError) or
                getattr(error, "winerror", None) in
                _RETRYABLE_WINDOWS_REPLACE_ERRORS)
            if not retryable or attempt + 1 >= ATOMIC_REPLACE_ATTEMPTS:
                raise
            time.sleep(delay)
            delay = min(delay * 2.0, ATOMIC_REPLACE_MAX_DELAY_SECONDS)


def _discard_temporary(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        # Do not mask the original commit error with a cleanup failure.  Temp
        # names are unique, so an orphan cannot corrupt a later commit.
        pass


def atomic_json(path: Path, document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="\n", delete=False,
                dir=path.parent, prefix=path.name + ".tmp-") as handle:
            temporary = Path(handle.name)
            json.dump(
                document, handle, indent=2, sort_keys=True,
                ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(temporary, path)
        temporary = None
    finally:
        _discard_temporary(temporary)


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with source.open("rb") as reader, tempfile.NamedTemporaryFile(
                mode="wb", delete=False, dir=destination.parent,
                prefix=destination.name + ".tmp-") as writer:
            temporary = Path(writer.name)
            for block in iter(lambda: reader.read(1024 * 1024), b""):
                writer.write(block)
            writer.flush()
            os.fsync(writer.fileno())
        _replace_with_retry(temporary, destination)
        temporary = None
    finally:
        _discard_temporary(temporary)


def load_json(path: Path):
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError, TypeError):
        return None


def validate_webots(webots: Path) -> None:
    completed = subprocess.run(
        [str(webots), "--version"], cwd=ROOT, capture_output=True,
        text=True, encoding="utf-8", errors="replace", timeout=15)
    if completed.returncode != 0:
        raise RuntimeError(
            "Webots version preflight failed: " +
            (completed.stdout + completed.stderr)[-1000:])


def common_environment(manifest: Path) -> dict:
    return {
        "SMART_FACTORY_SIM_DURATION": "1800",
        "SMART_FACTORY_TASK_MANIFEST": str(manifest.resolve()),
        "SMART_FACTORY_UTILITY_SCORE_CONFIG_PATH": str(
            CALIBRATION.resolve()),
        "SMART_FACTORY_SUPERVISOR_QUIET": "1",
        # Dense scenario C can be close to real time.  This is a wall-clock
        # failure bound, not the simulated horizon.
        "SMART_FACTORY_WEBOTS_WALL_TIMEOUT_SECONDS": "3900",
    }


def _result_document(envelope):
    return envelope.get("result") if isinstance(envelope, dict) else None


def _formal_calibration_hashes() -> tuple[str, str]:
    document = load_json(CALIBRATION)
    if not isinstance(document, dict):
        raise ValueError("formal calibration is missing or unreadable")
    reward_hash = document.get("utility_reward_profile_sha256")
    score_hash = document.get("utility_score_config_sha256")
    if any(not isinstance(value, str) or len(value) != 64
           for value in (reward_hash, score_hash)):
        raise ValueError("formal calibration hashes are invalid")
    canonical = lambda value: hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False).encode("utf-8")).hexdigest()
    if (not isinstance(document.get("utility_reward_profile"), dict) or
            not isinstance(document.get("utility_score_config"), dict) or
            canonical(document["utility_reward_profile"]) != reward_hash or
            canonical(document["utility_score_config"]) != score_hash):
        raise ValueError("formal calibration content hash mismatch")
    return reward_hash, score_hash


def _physical_utility_reward_hash() -> str:
    """Return the Utility reward contract actually used inside Webots.

    The registered calibration deliberately describes headless safety as
    unobserved.  The Webots supervisor upgrades only that field to physical
    contact observation before constructing ``UtilityRewardProfile``.  Bind
    fine-tune validation to the upgraded canonical contract instead of the
    headless calibration hash.
    """
    _formal_calibration_hashes()
    document = load_json(CALIBRATION)
    reward_profile = dict(document["utility_reward_profile"])
    reward_profile["safety_observation"] = "webots_physical"
    return hashlib.sha256(json.dumps(
        reward_profile, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False).encode("utf-8")).hexdigest()


def _valid_shared_supervision(document) -> bool:
    if not isinstance(document, dict) or not (
            document.get("schema_version") == 2 and
            document.get("dataset_version") ==
                WEBOTS_SHARED_SUPERVISION_VERSION and
            document.get("environment_version") == RL_ENVIRONMENT_VERSION and
            document.get("feature_version") == FEATURE_VERSION):
        return False
    try:
        selected = np.asarray(
            document.get("selected_pair_features"), dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return False
    if (selected.shape != (len(PAIR_FEATURE_NAMES),) or
            not np.all(np.isfinite(selected))):
        return False
    ridge_by_objective = document.get("ridge_by_objective")
    graph_by_objective = document.get("graph_by_objective")
    if (not isinstance(ridge_by_objective, dict) or
            not isinstance(graph_by_objective, dict)):
        return False
    for objective in ("count", "utility_v2"):
        ridge = ridge_by_objective.get(objective)
        if not isinstance(ridge, dict):
            return False
        try:
            ridge_features = np.asarray(
                ridge.get("features"), dtype=np.float64)
            targets = np.asarray(
                ridge.get("targets"), dtype=np.float64).reshape(-1)
        except (TypeError, ValueError, OverflowError):
            return False
        sample_count = ridge.get("sample_count")
        if (ridge_features.shape !=
                (len(targets), len(PAIR_FEATURE_NAMES)) or
                not len(targets) or
                not np.all(np.isfinite(ridge_features)) or
                not np.all(np.isfinite(targets)) or
                isinstance(sample_count, bool) or
                not isinstance(sample_count, int) or
                sample_count != len(targets)):
            return False
        batch = graph_by_objective.get(objective)
        if not isinstance(batch, dict):
            return False
        try:
            features = np.asarray(batch.get("features"), dtype=np.float64)
            labels = np.asarray(
                batch.get("labels"), dtype=np.float64).reshape(-1)
        except (TypeError, ValueError, OverflowError):
            return False
        positive = batch.get("positive_count")
        negative = batch.get("negative_count")
        if (features.ndim != 2 or
                features.shape != (len(labels), len(GRAPH_FEATURE_NAMES)) or
                not len(labels) or not np.all(np.isfinite(features)) or
                not np.all(np.isin(labels, (0.0, 1.0))) or
                isinstance(positive, bool) or not isinstance(positive, int) or
                isinstance(negative, bool) or not isinstance(negative, int) or
                positive < 1 or negative < 0 or
                positive + negative != len(labels) or
                int(np.count_nonzero(labels == 1.0)) != positive or
                int(np.count_nonzero(labels == 0.0)) != negative):
            return False
        if "traffic_ridge_by_objective" in document:
            collection = document["traffic_ridge_by_objective"]
            if not isinstance(collection, dict):
                return False
            traffic = collection.get(objective)
            if not isinstance(traffic, dict) or (
                    traffic.get("feature_version") != TRAFFIC_PAIR_FEATURE_VERSION or
                    traffic.get("traffic_version") != TRAFFIC_VERSION):
                return False
            try:
                traffic_x = np.asarray(traffic.get("features"), dtype=np.float64)
                traffic_y = np.asarray(traffic.get("targets"), dtype=np.float64).reshape(-1)
            except (TypeError, ValueError, OverflowError):
                return False
            count = traffic.get("sample_count")
            if (traffic_x.shape != (len(traffic_y), len(TRAFFIC_PAIR_FEATURE_NAMES)) or
                    not len(traffic_y) or not np.all(np.isfinite(traffic_x)) or
                    not np.all(np.isfinite(traffic_y)) or isinstance(count, bool) or
                    not isinstance(count, int) or count != len(traffic_y)):
                return False
    return True


def valid_action_reward_rollout(
        physical: dict, *, require_shared_supervision: bool = False) -> bool:
    """Validate the dense action-reward and resume contract fail closed."""
    if (not isinstance(physical, dict) or
            physical.get("reward_attribution_version") !=
            "physical_action_reward_v1"):
        return False
    rollout = physical.get("rollout")
    if (not isinstance(rollout, list) or not rollout or
            physical.get("rollout_step_count") != len(rollout)):
        return False
    total = 0.0
    for index, row in enumerate(rollout):
        if not isinstance(row, dict):
            return False
        values = []
        for name in ("reward", "task_reward", "shared_reward"):
            value = row.get(name)
            if (isinstance(value, bool) or
                    not isinstance(value, (int, float)) or
                    not math.isfinite(float(value))):
                return False
            values.append(float(value))
        if not math.isclose(
                values[0], values[1] + values[2],
                rel_tol=0.0, abs_tol=1e-9):
            return False
        if bool(row.get("done")) != (index == len(rollout) - 1):
            return False
        if (require_shared_supervision and
                not _valid_shared_supervision(
                    row.get("shared_supervision"))):
            return False
        total += values[0]
    audit = physical.get("reward_audit")
    if not isinstance(audit, dict):
        return False
    expected = audit.get("reward_total")
    episode_return = physical.get("episode_return")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(float(value))
           for value in (expected, episode_return)):
        return False
    return bool(
        math.isclose(total, float(expected), rel_tol=0.0, abs_tol=1e-9)
        and math.isclose(
            total, float(episode_return), rel_tol=0.0, abs_tol=1e-9))


def valid_pure_policy_result(envelope) -> bool:
    """Require a physical episode to contain only native policy commits."""
    document = _result_document(envelope)
    if not isinstance(document, dict):
        return False
    summary = document.get("summary_metrics", {})
    if not isinstance(summary, dict):
        return False
    values = [summary.get(name) for name in (
        "fallback_scheduler_commits", "invalid_scheduler_outputs",
        "scheduler_timeout_count")]
    return bool(all(
        not isinstance(value, bool) and isinstance(value, int) and value == 0
        for value in values))


def valid_episode(
        envelope, *, scenario: str, seed: int, manifest: Path,
        input_model_sha256: str | None, fine_tune_objective: str | None,
        fine_tune_algorithm: str | None = None,
        expected_scheduler: str | None = None,
        ) -> bool:
    document = _result_document(envelope)
    if not isinstance(document, dict):
        return False
    info = document.get("experiment_info", {})
    summary = document.get("summary_metrics", {})
    formal = document.get("formal_evaluation", {})
    if not all(isinstance(value, dict) for value in (info, summary, formal)):
        return False
    try:
        manifest_document = load_task_manifest(manifest)
        if envelope.get("manifest_sha256") != sha256_file(manifest):
            return False
        _, utility_score_hash = _formal_calibration_hashes()
    except (OSError, KeyError, TypeError, ValueError):
        return False
    utility_evaluation = formal.get("utility_v2_evaluation", {})
    count_evaluation = formal.get("count_evaluation", {})
    if not isinstance(count_evaluation, dict) or not isinstance(utility_evaluation, dict):
        return False
    key = manifest_document["consistency_key"]
    if (key["scenario_id"], key["seed"], key["duration_seconds"]) != (
            scenario, seed, DURATION_SECONDS):
        return False
    if not all(type(summary.get(k)) is int and summary[k] >= 0 for k in PURE_POLICY_COUNTERS):
        return False
    duration = info.get("sim_duration")
    collision_count = summary.get("physical_collision_count")
    completed_tasks = count_evaluation.get("total_tasks_completed")
    utility_score = utility_evaluation.get("utility_score_deadline_v2")
    checks = (
        envelope.get("schema_version") == 1,
        envelope.get("input_model_sha256") == input_model_sha256,
        info.get("runtime_mode") == "webots",
        (expected_scheduler is None or
         info.get("scheduler") == expected_scheduler),
        info.get("scenario") == scenario,
        info.get("seed") == seed,
        not isinstance(duration, bool) and
            isinstance(duration, (int, float)) and
            math.isfinite(float(duration)) and math.isclose(
                float(duration), DURATION_SECONDS,
                rel_tol=0.0, abs_tol=1e-9),
        info.get("task_manifest_matches_expected") is True,
        info.get("expected_manifest_sha256") == manifest_document["manifest_sha256"],
        info.get("task_manifest_sha256") ==
            manifest_document.get("task_manifest_sha256"),
        summary.get("physical_collision_observation_status") == "observed",
        not isinstance(collision_count, bool) and
            isinstance(collision_count, int) and collision_count >= 0,
        not isinstance(completed_tasks, bool) and
            isinstance(completed_tasks, int) and completed_tasks >= 0,
        utility_evaluation.get("utility_score_config_hash") ==
            utility_score_hash,
        not isinstance(utility_score, bool) and
            isinstance(utility_score, (int, float)) and
            math.isfinite(float(utility_score)),
    )
    if not all(checks):
        return False
    if fine_tune_objective is None:
        return "physical_fine_tune" not in formal
    if fine_tune_objective in {"count", "utility_v2"}:
        physical = formal.get("physical_fine_tune", {})
        if not isinstance(physical, dict) or not isinstance(physical.get("reward_audit"), dict):
            return False
        expected_reward_hash = (
            CountRewardProfile(horizon_seconds=DURATION_SECONDS).sha256
            if fine_tune_objective == "count" else
            _physical_utility_reward_hash())
        if not (
                physical.get("status") == "complete" and
                physical.get("objective") == fine_tune_objective and
                (fine_tune_algorithm is None or
                 physical.get("algorithm") == fine_tune_algorithm) and
                physical.get("reward_audit", {}).get(
                    "reward_profile_hash") == expected_reward_hash and
                valid_pure_policy_result(envelope) and
                valid_action_reward_rollout(
                    physical, require_shared_supervision=True)):
            return False
        return True
    return False


def run_or_resume_episode(
        *, canonical_path: Path, webots: Path, scenario: str, seed: int,
        manifest: Path, scheduler: str, model_path: Path | None,
        fine_tune_objective: str | None,
        fine_tune_algorithm: str | None = None) -> tuple[dict, bool]:
    model_hash = sha256_file(model_path) if model_path else None
    cached = load_json(canonical_path)
    if valid_episode(
            cached, scenario=scenario, seed=seed, manifest=manifest,
            input_model_sha256=model_hash,
            fine_tune_objective=fine_tune_objective,
            fine_tune_algorithm=fine_tune_algorithm,
            expected_scheduler=scheduler):
        print(f"[RESUME] {canonical_path.parent}", flush=True)
        return cached, True

    run_dir = canonical_path.parent / "raw"
    environment = common_environment(manifest)
    if fine_tune_objective is not None:
        algorithm = fine_tune_algorithm or scheduler
        environment.update({
            "SMART_FACTORY_PHYSICAL_FINE_TUNE": "1",
            "SMART_FACTORY_GRAPH_PPO_FINE_TUNE": (
                "1" if algorithm == "GraphPPO" else "0"),
            "SMART_FACTORY_FINE_TUNE_ALGORITHM": algorithm,
            "SMART_FACTORY_FINE_TUNE_OBJECTIVE": fine_tune_objective,
            "RL_SCHEDULER_TIMEOUT_SECONDS": str(
                PHYSICAL_FINE_TUNE_TIMEOUT_SECONDS),
        })
    else:
        environment["SMART_FACTORY_PHYSICAL_FINE_TUNE"] = "0"
        environment["SMART_FACTORY_GRAPH_PPO_FINE_TUNE"] = "0"
        environment.pop("SMART_FACTORY_FINE_TUNE_ALGORITHM", None)
        environment.pop("SMART_FACTORY_FINE_TUNE_OBJECTIVE", None)
        # Evaluation deliberately uses the production default (50 ms unless
        # the caller explicitly configured another value).
        environment.pop("RL_SCHEDULER_TIMEOUT_SECONDS", None)
    print(
        f"[RUN] scheduler={scheduler} scenario={scenario} seed={seed} "
        f"duration={DURATION_SECONDS:.0f}s", flush=True)
    result = run_experiments.run_single_experiment(
        scenario, scheduler, seed, webots_path=str(webots),
        model_path=str(model_path) if model_path else None,
        extra_env=environment,
        results_dir=str(run_dir))
    if model_path and sha256_file(model_path) != model_hash:
        raise RuntimeError("Model changed during Webots execution")
    envelope = {
        "schema_version": 1,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "input_model_path": str(model_path.resolve()) if model_path else None,
        "input_model_sha256": model_hash,
        "manifest_path": str(manifest.resolve()),
        "manifest_sha256": sha256_file(manifest),
        "result": result,
    }
    if not valid_episode(
            envelope, scenario=scenario, seed=seed, manifest=manifest,
            input_model_sha256=model_hash,
            fine_tune_objective=fine_tune_objective,
            fine_tune_algorithm=fine_tune_algorithm,
            expected_scheduler=scheduler):
        raise RuntimeError(
            f"Webots episode failed formal validation: {scheduler}/"
            f"{scenario}/{seed}")
    atomic_json(canonical_path, envelope)
    return envelope, False


def aggregate_evaluation(
        output_dir: Path, policies,
        validation_seeds=FINAL_EVALUATION_SEEDS) -> dict:
    validation_seeds = tuple(validation_seeds)
    if (not validation_seeds or len(validation_seeds) !=
            len(set(validation_seeds)) or
            any(isinstance(seed, bool) or not isinstance(seed, int) or
                seed < 0 for seed in validation_seeds)):
        raise ValueError("validation seeds must be unique nonnegative integers")
    rows = []
    for policy in policies:
        model_path = policy.get("model_path")
        expected_model_sha256 = policy.get("model_sha256")
        if "model_sha256" not in policy:
            expected_model_sha256 = (
                sha256_file(model_path) if model_path else None)
        count_values = []
        utility_values = []
        collisions = 0
        fallbacks = 0
        invalid = 0
        scheduler_timeouts = 0
        execution_totals = Counter()
        fallback_reasons = Counter()
        failure_reasons = Counter()
        for scenario in SCENARIOS:
            for seed in validation_seeds:
                canonical = (
                    output_dir / "episodes" / policy["policy_id"] /
                    scenario / str(seed) / "result.json")
                envelope = load_json(canonical)
                manifest = CALIBRATION.parent / "manifests" / "final_evaluation" / scenario / f"{seed}.json"
                if not valid_episode(
                        envelope, scenario=scenario, seed=seed, manifest=manifest,
                        input_model_sha256=expected_model_sha256,
                        fine_tune_objective=None, expected_scheduler=policy["scheduler"]):
                    raise ValueError(f"Missing or invalid evaluation: {canonical}")
                result = envelope["result"]
                formal = result["formal_evaluation"]
                summary = result["summary_metrics"]
                count_values.append(float(
                    formal["count_evaluation"]["total_tasks_completed"]))
                utility_values.append(float(
                    formal["utility_v2_evaluation"]
                    ["utility_score_deadline_v2"]))
                collisions += int(summary["physical_collision_count"])
                fallbacks += int(summary.get(
                    "fallback_scheduler_commits", 0))
                invalid += int(summary.get(
                    "invalid_scheduler_outputs", 0))
                scheduler_timeouts += int(summary.get(
                    "scheduler_timeout_count", 0))
                for field in (
                        "solver_joint_solution_count",
                        "solver_proposed_pair_count",
                        "solver_unattempted_pair_count",
                        "first_assignment_attempt_count",
                        "first_assignment_commit_count",
                        "first_assignment_rejection_count"):
                    value = summary.get(field, 0)
                    if (isinstance(value, bool) or
                            not isinstance(value, int) or value < 0):
                        raise ValueError(f"{field} must be nonnegative")
                    execution_totals[field] += value
                for field, target in (
                        ("scheduler_fallback_reasons", fallback_reasons),
                        ("scheduler_failure_reasons", failure_reasons)):
                    values = summary.get(field, {})
                    if not isinstance(values, dict):
                        raise ValueError(f"{field} must be a mapping")
                    for reason, value in values.items():
                        if (isinstance(value, bool) or
                                not isinstance(value, int) or value < 0):
                            raise ValueError(
                                f"{field}[{reason}] must be nonnegative")
                        target[str(reason)] += value
        row = {
            "policy_id": policy["policy_id"],
            "scheduler": policy["scheduler"],
            "training_objective": policy.get("training_objective"),
            "model_path": (str(model_path.resolve())
                           if model_path else None),
            "model_sha256": expected_model_sha256,
            "model_identity_sha256": policy.get(
                "model_identity_sha256"),
            "evaluation_metrics": ["count", "utility_v2"],
            "run_count": len(count_values),
            "count_mean": statistics.fmean(count_values),
            "count_sum": sum(count_values),
            "utility_v2_mean": statistics.fmean(utility_values),
            "utility_v2_min": min(utility_values),
            "physical_collision_count": collisions,
            "fallback_scheduler_commits": fallbacks,
            "invalid_scheduler_outputs": invalid,
            "scheduler_timeout_count": scheduler_timeouts,
            **dict(execution_totals),
            "scheduler_fallback_reasons": dict(sorted(
                fallback_reasons.items())),
            "scheduler_failure_reasons": dict(sorted(
                failure_reasons.items())),
        }
        row.update(pure_policy_eligibility(row))
        rows.append(row)
    pure_rows = [row for row in rows if row["pure_policy_eligible"]]
    # Baselines are valid comparators in both systems.  A trainable model is
    # ranked only under the objective that produced its checkpoint, so Count
    # and Utility models can never be silently mixed while every physical
    # episode still records both metrics for auditability.
    count_rows = [
        row for row in pure_rows
        if row["training_objective"] in {None, "count"}
    ]
    utility_rows = [
        row for row in pure_rows
        if row["training_objective"] in {None, "utility_v2"}
    ]
    count_ranking = sorted(
        count_rows, key=lambda row: (-row["count_mean"],
                                     row["physical_collision_count"],
                                     row["policy_id"]))
    utility_ranking = sorted(
        utility_rows, key=lambda row: (-row["utility_v2_mean"],
                                       row["physical_collision_count"],
                                       row["policy_id"]))
    return {
        "schema_version": 2,
        "status": "complete",
        "runtime_mode": "webots",
        "duration_seconds_per_run": DURATION_SECONDS,
        "scenarios": list(SCENARIOS),
        "validation_seeds": list(validation_seeds),
        "policy_count": len(policies),
        "run_count": len(policies) * len(SCENARIOS) * len(validation_seeds),
        "policies": rows,
        "pure_policy_count": len(pure_rows),
        "objective_ranking_contract": (
            "baselines_in_both; trainable_models_in_own_objective_only"),
        "excluded_from_pure_ranking": {
            row["policy_id"]: row["pure_policy_exclusion_reasons"]
            for row in rows if not row["pure_policy_eligible"]
        },
        "count_ranking": [row["policy_id"] for row in count_ranking],
        "utility_v2_ranking": [
            row["policy_id"] for row in utility_ranking],
    }
