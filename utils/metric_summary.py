from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def _numeric_items(metric: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in metric.items()
        if isinstance(value, (int, float))
    }


def _latest_metric_file(iter_dir: Path) -> Path | None:
    metric_files = sorted(
        iter_dir.glob("eval_*/metric.json"),
        key=lambda path: (path.parent.name, path.stat().st_mtime),
    )
    if not metric_files:
        metric_file = iter_dir / "metric.json"
        return metric_file if metric_file.exists() else None
    return metric_files[-1]


def collect_iter_metrics(root: Path) -> dict[str, dict[str, Any]]:
    root = root.resolve()
    if root.name.startswith("eval_") and root.parent.name.startswith("iter"):
        root = root.parent.parent
    elif root.name.startswith("iter"):
        root = root.parent

    collected = {}
    for iter_dir in sorted(root.glob("iter*")):
        if not iter_dir.is_dir():
            continue
        metric_file = _latest_metric_file(iter_dir)
        if metric_file is None:
            continue
        with open(metric_file, "r") as f:
            metric = json.load(f)
        collected[iter_dir.name] = {
            "metric_file": str(metric_file),
            "metrics": _numeric_items(metric),
        }
    return collected


def summarize_metrics(root: str | Path, output_file: str | Path | None = None) -> dict[str, Any]:
    root = Path(root).resolve()
    if root.is_file():
        root = root.parent
    if root.name.startswith("eval_") and root.parent.name.startswith("iter"):
        summary_root = root.parent.parent
    elif root.name.startswith("iter"):
        summary_root = root.parent
    else:
        summary_root = root

    per_iter = collect_iter_metrics(summary_root)
    metric_names = sorted(
        {
            name
            for iter_payload in per_iter.values()
            for name in iter_payload["metrics"].keys()
        }
    )

    summary = {
        "root": str(summary_root),
        "n_iters": len(per_iter),
        "metrics": {},
        "per_iter": per_iter,
    }
    for metric_name in metric_names:
        values = [
            iter_payload["metrics"][metric_name]
            for iter_payload in per_iter.values()
            if metric_name in iter_payload["metrics"]
        ]
        summary["metrics"][metric_name] = {
            "values": values,
            "mean": statistics.mean(values) if values else None,
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "variance": statistics.variance(values) if len(values) > 1 else 0.0,
            "population_std": statistics.pstdev(values) if values else None,
            "population_variance": statistics.pvariance(values) if values else None,
        }

    output_path = Path(output_file) if output_file is not None else summary_root / "metric_summary.json"
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    summary["output_file"] = str(output_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize metric.json files across iter*/eval_* folders."
    )
    parser.add_argument(
        "root",
        help="Experiment root, iter folder, eval folder, or metric.json path.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output summary JSON path. Defaults to <experiment_root>/metric_summary.json.",
    )
    args = parser.parse_args()

    summary = summarize_metrics(args.root, args.output)
    print(f"Saved summary to {summary['output_file']}")
    for metric_name, payload in summary["metrics"].items():
        print(
            f"{metric_name}: mean={payload['mean']:.8g}, "
            f"std={payload['std']:.8g}, n={len(payload['values'])}"
        )


if __name__ == "__main__":
    main()
