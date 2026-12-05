"""Compare fine-tuned and base model test scores: 95% bootstrap CIs and a paired Wilcoxon test."""

import json
from pathlib import Path

import numpy as np
from scipy import stats

OUTPUTS = Path("outputs")


def load_scores(name: str) -> dict[str, np.ndarray]:
    """Per-reply scores for one model, keyed by metric, in test-set order."""
    # The summary file lists the metrics evaluation.py scored
    metrics = json.loads((OUTPUTS / f"eval_{name}_summary.json").read_text())

    with open(OUTPUTS / f"eval_{name}.jsonl") as f:
        rows = [json.loads(line) for line in f]

    return {metric: np.array([row[metric] for row in rows]) for metric in metrics}


def mean_ci(values: np.ndarray) -> dict:
    """Mean and 95% bootstrap confidence interval."""
    ci = stats.bootstrap((values,), np.mean).confidence_interval

    return {"mean": float(values.mean()), "ci_low": float(ci.low), "ci_high": float(ci.high)}


def compare(finetuned: dict[str, np.ndarray], base: dict[str, np.ndarray]) -> dict:
    """For each metric: both models' means with 95% CIs, the paired difference, and Wilcoxon p."""
    results = {}

    for metric in finetuned:
        # Same questions in the same order, so the difference is paired per question
        difference = finetuned[metric] - base[metric]

        results[metric] = {
            "finetuned": mean_ci(finetuned[metric]),
            "base": mean_ci(base[metric]),
            "difference": mean_ci(difference),
            "wilcoxon_p": float(stats.wilcoxon(finetuned[metric], base[metric]).pvalue),
        }

    return results


def main() -> None:
    results = compare(load_scores("finetuned"), load_scores("base"))

    (OUTPUTS / "stats.json").write_text(json.dumps(results, indent=2))

    for metric, r in results.items():
        f, b, d = r["finetuned"], r["base"], r["difference"]
        print(
            f"{metric:13} fine-tuned {f['mean']:.3f} [{f['ci_low']:.3f}, {f['ci_high']:.3f}]  "
            f"base {b['mean']:.3f} [{b['ci_low']:.3f}, {b['ci_high']:.3f}]  "
            f"difference {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]  "
            f"p = {r['wilcoxon_p']:.2g}"
        )


if __name__ == "__main__":
    main()
