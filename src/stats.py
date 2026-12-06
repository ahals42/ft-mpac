"""Compare the fine-tuned model with each other model: 95% bootstrap CIs, a paired Wilcoxon test
and Benjamini-Hochberg adjusted p, for all rows, in vs out of scope, each category, and each
M-PAC process and construct of the in-scope rows."""

import json
from pathlib import Path

import numpy as np
from scipy import stats

from train import load_config

OUTPUTS = Path("outputs")
IN_SCOPE = "coaching"  # every other category is an out-of-scope request


def load_labels(path: str) -> dict[str, np.ndarray]:
    """Category, M-PAC process and construct of each test row, in test-set order."""
    with open(path) as f:
        rows = [json.loads(line) for line in f]

    test = sorted((r for r in rows if r["split"] == "test"), key=lambda r: r["line"])

    return {key: np.array([r[key] for r in test]) for key in ["category", "process", "construct"]}


def group_masks(labels: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Which rows belong to each group: all, in scope, out of scope, each category, then each
    M-PAC process and construct of the in-scope rows."""
    categories = labels["category"]
    in_scope = categories == IN_SCOPE
    masks = {"all": np.full(len(categories), True), "in_scope": in_scope, "out_of_scope": ~in_scope}

    for category in sorted(set(categories)):
        masks[category] = categories == category

    # Only in-scope rows are M-PAC questions, so only they have a process and construct
    for key in ["process", "construct"]:
        for value in sorted(set(labels[key][in_scope])):
            masks[value] = in_scope & (labels[key] == value)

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


def compare(finetuned: dict[str, np.ndarray], other: dict[str, np.ndarray]) -> dict:
    """For each metric: both models' means with 95% CIs, the paired difference, and Wilcoxon p."""
    results = {}

    for metric in finetuned:
        # Same questions in the same order, so the difference is paired per question
        difference = finetuned[metric] - other[metric]

        results[metric] = {
            "finetuned": mean_ci(finetuned[metric]),
            "other": mean_ci(other[metric]),
            "difference": mean_ci(difference),
            "wilcoxon_p": float(stats.wilcoxon(finetuned[metric], other[metric]).pvalue),
        }

    return results


def compare_groups(finetuned, other, masks: dict[str, np.ndarray]) -> dict:
    """compare() on the rows of each group, with the group size n."""
    results = {}

    for group, mask in masks.items():
        group_finetuned = {metric: values[mask] for metric, values in finetuned.items()}
        group_other = {metric: values[mask] for metric, values in other.items()}

        results[group] = {"n": int(mask.sum()), "metrics": compare(group_finetuned, group_other)}

    return results


def add_bh(results: dict) -> None:
    """Add a Benjamini-Hochberg adjusted p (wilcoxon_p_bh) to every test, over all tests."""
    tests = [
        test
        for groups in results.values()
        for group in groups.values()
        for test in group["metrics"].values()
    ]
    adjusted = stats.false_discovery_control([test["wilcoxon_p"] for test in tests])

    for test, p in zip(tests, adjusted):
        test["wilcoxon_p_bh"] = float(p)


def print_group(name: str, metrics: dict) -> None:
    """One line per metric: both models' means with 95% CIs, the difference, p and BH-adjusted p."""
    for metric, r in metrics.items():
        f, o, d = r["finetuned"], r["other"], r["difference"]
        print(
            f"{metric:13} fine-tuned {f['mean']:.3f} [{f['ci_low']:.3f}, {f['ci_high']:.3f}]  "
            f"{name} {o['mean']:.3f} [{o['ci_low']:.3f}, {o['ci_high']:.3f}]  "
            f"difference {d['mean']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]  "
            f"p = {r['wilcoxon_p']:.2g}, BH p = {r['wilcoxon_p_bh']:.2g}"
        )


def main() -> None:
    cfg = load_config()
    masks = group_masks(load_labels(cfg["data"]["categories_path"]))
    finetuned = load_scores("finetuned")

    # Prompted base, then the frontier models: compare against those evaluated so far
    models = ["base", cfg["evaluation"]["claude_model"], cfg["evaluation"]["gpt_model"]]
    others = [name for name in models if (OUTPUTS / f"eval_{name}.jsonl").exists()]
    results = {name: compare_groups(finetuned, load_scores(name), masks) for name in others}
    add_bh(results)

    (OUTPUTS / "stats.json").write_text(json.dumps(results, indent=2))

    for name, groups in results.items():
        print(f"\n=== fine-tuned vs {name} ===")

        for group, r in groups.items():
            print(f"\n{group} (n = {r['n']})")
            print_group(name, r["metrics"])


if __name__ == "__main__":
    main()
