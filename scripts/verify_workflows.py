"""Small contract tests. No simulator, saved runs or network required."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import evaluate
import generate_strict_1800_report as report
import run_experiments as runner
import run_strict_1800_workflow as strict
import run_webots_1800_workflow as webots
from policy_runtime import episode_input, policy_spec
from task_generator import load_task_manifest


def example(scheduler="FCFS", scenario="A", seed=61000, digest=None):
    """Minimal synthetic envelope using a real manifest and calibration."""
    path = strict.manifest_path("final_evaluation", scenario, seed)
    data = load_task_manifest(path)
    return {
        "schema_version": 1, "manifest_sha256": strict.sha256_file(path),
        "input_model_sha256": digest,
        "result": {
            "experiment_info": {
                "runtime_mode": "webots", "scenario": scenario,
                "scheduler": scheduler, "seed": seed, "sim_duration": 1800,
                "expected_manifest_sha256": data["manifest_sha256"],
                "task_manifest_sha256": data["task_manifest_sha256"],
                "task_manifest_matches_expected": True,
            },
            "summary_metrics": {
                "physical_collision_observation_status": "observed",
                "physical_collision_count": 0, "fallback_scheduler_commits": 0,
                "scheduler_timeout_count": 0, "invalid_scheduler_outputs": 0,
            },
            "formal_evaluation": {
                "count_evaluation": {"total_tasks_completed": 10},
                "utility_v2_evaluation": {
                    "utility_score_config_hash": strict.utility_score_config().sha256,
                    "utility_score_deadline_v2": 20.5,
                },
            },
        },
    }


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_manifest_partitions(self):
        seen = set()
        for partition, seeds in (
                ("standalone_training", strict.TRAINING_SEEDS),
                ("standalone_validation", strict.VALIDATION_SEEDS),
                ("webots_finetune", strict.WEBOTS_FINETUNE_SEEDS),
                ("webots_regression", strict.WEBOTS_REGRESSION_SEEDS),
                ("final_evaluation", strict.FINAL_EVALUATION_SEEDS)):
            self.assertTrue(seen.isdisjoint(seeds))
            seen.update(seeds)
            for scenario in strict.SCENARIOS:
                episode_input(partition, scenario, seeds[0])

    def test_checkpoint_roundtrip_and_identity(self):
        for name in ("GraphPPO", "RainbowDQN", "DQN"):
            with self.subTest(name=name):
                spec = policy_spec(name, "count")
                model = self.root / (name + spec["extension"])
                strict.atomic_save_model(spec, strict._fresh_model(spec, 42), model)
                digest = evaluate.check_model(name, "count", model)
                self.assertEqual(digest, strict.sha256_file(model))
                with self.assertRaises(strict.ModelValidationError):
                    evaluate.check_model(name, "utility_v2", model)
                model.write_bytes(b"damaged")
                with self.assertRaises(strict.ModelValidationError):
                    evaluate.check_model(name, "count", model)

    def test_no_silent_model_fallback(self):
        for scheduler in runner.SCHEDULER_TYPES:
            if scheduler in strict.EVALUATED_NON_AI_SCHEDULERS:
                self.assertIsNone(evaluate.check_model(scheduler, "count", None))
            else:
                with self.assertRaises(ValueError):
                    evaluate.check_model(scheduler, "count", None)

    def test_webots_cache(self):
        path = self.root / "result.json"
        envelope = example()
        strict.atomic_json(path, envelope)
        manifest = strict.manifest_path("final_evaluation", "A", 61000)
        with patch.object(runner, "run_single_experiment") as launch:
            cached, resumed = webots.run_or_resume_episode(
                canonical_path=path, webots=Path("unused"), scenario="A", seed=61000,
                manifest=manifest, scheduler="FCFS", model_path=None, fine_tune_objective=None)
            launch.assert_not_called()
            self.assertTrue(resumed)
            self.assertEqual(cached, envelope)
        for field, value in (
                ("manifest_sha256", "invalid"), ("input_model_sha256", "changed"),
                ("runtime_mode", "headless_webots_logic"), ("scheduler", "DQN"),
                ("seed", 61001), ("sim_duration", 100), ("scheduler_timeout_count", None),
                ("count_evaluation", None), ("physical_fine_tune", {})):
            with self.subTest(field=field):
                altered = copy.deepcopy(envelope)
                for section in [altered, *altered["result"].values()]:
                    if field in section or (field == "physical_fine_tune"
                                            and "count_evaluation" in section):
                        section[field] = value
                self.assertFalse(webots.valid_episode(
                    altered, scenario="A", seed=61000, manifest=manifest,
                    input_model_sha256=None, fine_tune_objective=None,
                    expected_scheduler="FCFS"))

    def test_rollout_conservation(self):
        row = {"reward": 2, "task_reward": 1, "shared_reward": 1, "done": True}
        physical = {"reward_attribution_version": "physical_action_reward_v1",
                    "rollout_step_count": 1, "rollout": [row],
                    "reward_audit": {"reward_total": 2}, "episode_return": 2}
        self.assertTrue(webots.valid_action_reward_rollout(physical))
        self.assertFalse(webots.valid_action_reward_rollout(
            physical, require_shared_supervision=True))
        row["reward"] = 3
        self.assertFalse(webots.valid_action_reward_rollout(physical))

    def test_aggregate_and_report_exclude_fallbacks(self):
        directory = self.root / "evaluation"
        policies = strict.baseline_evaluation_policies()
        for objective in ("count", "utility_v2"):
            policies.append({"policy_id": "DQN_" + objective, "scheduler": "DQN",
                             "model_path": None, "model_sha256": "a" * 64,
                             "training_objective": objective})
        for policy in policies:
            for scenario in strict.SCENARIOS:
                item = example(policy["scheduler"], scenario, digest=policy["model_sha256"])
                if policy["scheduler"] == "FCFS" and scenario == "B":
                    item["result"]["summary_metrics"]["fallback_scheduler_commits"] = 1
                path = directory / "episodes" / policy["policy_id"] / scenario / "61000"
                strict.atomic_json(path / "result.json", item)
        data = webots.aggregate_evaluation(directory, policies, validation_seeds=[61000])
        self.assertEqual(data["run_count"], 12)
        self.assertEqual(data["count_ranking"], ["DQN_count", "NearestNeighbour"])
        self.assertEqual(data["utility_v2_ranking"], ["DQN_utility_v2", "NearestNeighbour"])
        target = directory / "all_schedulers_evaluation.json"
        strict.atomic_json(target, data)
        markdown = report.build_report(self.root)
        self.assertIn("12 episodes", markdown)
        self.assertIn("| FCFS |", markdown)
        self.assertNotIn("1. FCFS", markdown)
        report.atomic_write_text(self.root / "report.md", markdown)
        self.assertEqual(markdown, (self.root / "report.md").read_text(encoding="utf-8"))
        data["run_count"] -= 1
        strict.atomic_json(target, data)
        with self.assertRaises(ValueError):
            report.build_report(self.root)


if __name__ == "__main__":
    unittest.main()
