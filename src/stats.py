"""Compare fine-tuned and base model test scores: 95% bootstrap CIs and a paired Wilcoxon test,
for all rows, in vs out of scope, and each category."""

import json
from pathlib import Path

import numpy as np
from scipy import stats

OUTPUTS = Path("outputs")
CATEGORIES_PATH = "data/categories.jsonl"
IN_SCOPE = "coaching"  # every other category is an out-of-scope request


def load_categories(path: str = CATEGORIES_PATH) -> np.ndarray:
    """Category of each test row, in test-set order."""
    with open(path) as f:
        rows = [json.loads(line) for line in f]

    test = sorted((r for r in rows if r["split"] == "test"), key=lambda r: r["line"])

    return np.array([r["category"] for r in test])


def group_masks(categories: np.ndarray) -> dict[str, np.ndarray]:
    """Which rows belong to each group: all, in scope, out of scope, then each category."""
    masks = {
        "all": np.full(len(categories), True),
        "in_scope": categories == IN_SCOPE,
        "out_of_scope": categories != IN_SCOPE,
    }

    for category in sorted(set(categories)):
        masks[category] = categories == category

    return masks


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


def compare_groups(finetuned, base, masks: dict[str, np.ndarray]) -> dict:
    """compare() on the rows of each group, with the group size n."""
    results = {}

    for group, mask in masks.items():
        group_finetuned = {metric: values[mask] for metric, values in finetuned.items()}
        group_base = {metric: values[mask] for metric, values in base.items()}

        results[group] = {"n": int(mask.sum()), **compare(group_finetuned, group_base)}

    return results


def print_group(results: dict) -> None:
    """One line per metric: both models' means with 95% CIs, the difference, and p."""
    for metric, r in results.items():
        f, b, d = r["finetuned"], r["base"], r["difference"]
        print(
            f"{metric:13} fine-tuned {f['mean']:.3f} [{f['ci_low']:.3f}, {f['ci_high']:.3f}]  "
            f"base {b['mean']:.3f} [{b['ci_low']:.3f}, {b['ci_high']:.3f}]  "
            f"difference {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]  "
            f"p = {r['wilcoxon_p']:.2g}"
        )


def main() -> None:
    masks = group_masks(load_categories())
    results = compare_groups(load_scores("finetuned"), load_scores("base"), masks)

    (OUTPUTS / "stats.json").write_text(json.dumps(results, indent=2))

    for group, group_results in results.items():
        print(f"\n{group} (n = {group_results.pop('n')})")
        print_group(group_results)


if __name__ == "__main__":
    main()
