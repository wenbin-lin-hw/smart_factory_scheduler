"""Render a completed strict Webots aggregate as a Markdown report."""

import argparse
import json
import sys
from pathlib import Path
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "controllers" / "factory_supervisor"))
from evaluation_purity import pure_policy_eligibility


def atomic_write_text(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=path.name + ".", delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_text(content, encoding="utf-8", newline="\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def build_report(output_dir: Path, *, baselines=False) -> str:
    filename = ("baselines_evaluation.json" if baselines
                else "all_schedulers_evaluation.json")
    data = json.loads((output_dir / "evaluation" / filename).read_text(encoding="utf-8"))
    rows = data["policies"]
    runs = len(data["scenarios"]) * len(data["validation_seeds"])
    if (not rows or not runs or data["status"] != "complete"
            or data["runtime_mode"] != "webots"
            or data["duration_seconds_per_run"] != 1800
            or len(rows) != data["policy_count"] or data["run_count"] != len(rows) * runs
            or len({r["policy_id"] for r in rows}) != len(rows)
            or any(r["run_count"] != runs for r in rows)):
        raise ValueError("Incomplete or inconsistent Webots aggregate")
    title = "Baseline evaluation" if baselines else "Final evaluation"
    lines = [
        f"# Smart factory scheduling — {title}", "",
        f"Webots ran **{data['run_count']} episodes** of 1,800 simulated seconds each. "
        f"Each policy used {runs} episodes across scenarios "
        f"{', '.join(data['scenarios'])} with seeds "
        f"{', '.join(map(str, data['validation_seeds']))}.", "",
        "Count and Utility are means per episode. The remaining numeric columns "
        "show totals across all episodes for that policy.", "",
        "| Policy | Count | Utility | Collisions | Fallback commits | Invalid outputs | Timeouts | Eligible |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    eligible = {}
    for row in rows:
        pure = pure_policy_eligibility(row)["pure_policy_eligible"]
        if pure != row["pure_policy_eligible"]:
            raise ValueError("Policy eligibility disagrees with runtime counters")
        if pure:
            eligible[row["policy_id"]] = row["training_objective"]
        lines.append(
            f"| {row['policy_id']} | {row['count_mean']:.3f} | "
            f"{row['utility_v2_mean']:.3f} | {row['physical_collision_count']} | "
            f"{row['fallback_scheduler_commits']} | {row['invalid_scheduler_outputs']} | "
            f"{row['scheduler_timeout_count']} | {'Yes' if pure else 'No'} |")
    lines += ["", "## Rankings", "",
              "A fallback commit, invalid output or scheduler timeout excludes the policy. "
              "Baselines enter both rankings. Trained policies enter only the ranking "
              "for their training objective. Ties use fewer collisions, then policy ID."]
    for key, label in (("count", "Count"), ("utility_v2", "Utility")):
        order = data[key + "_ranking"]
        expected = {name for name, obj in eligible.items() if obj in (None, key)}
        if set(order) != expected or len(order) != len(expected):
            raise ValueError(f"Inconsistent {label} ranking")
        lines += ["", f"### {label}", ""]
        lines += [f"{n}. {name}" for n, name in enumerate(order, 1)] or ["No eligible policies."]
    lines += ["", "## Reproducibility", "", f"Source file `evaluation/{filename}`.", ""]
    for row in rows:
        if row.get("model_sha256"):
            lines.append(f"- {row['policy_id']} SHA-256 `{row['model_sha256']}`")
    return "\n".join(lines).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Strict workflow root")
    parser.add_argument("--report-path", type=Path, required=True)
    parser.add_argument("--baselines", action="store_true")
    args = parser.parse_args()
    atomic_write_text(args.report_path, build_report(args.output_dir, baselines=args.baselines))
    print(args.report_path.resolve())


if __name__ == "__main__":
    main()
