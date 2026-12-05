"""Tests for stats.py on small made-up scores."""

import json

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("torch")  # stats.py reads the config through train.py
import stats  # noqa: E402  (our src/stats.py, via pytest.ini pythonpath)


def test_mean_ci_brackets_the_mean():
    values = np.linspace(0.2, 0.8, 50)

    result = stats.mean_ci(values)

    assert result["mean"] == pytest.approx(0.5)
    assert result["ci_low"] < result["mean"] < result["ci_high"]


def test_compare_finds_a_clear_improvement():
    rng = np.random.default_rng(0)
    base = rng.uniform(0.3, 0.5, 200)
    finetuned = base + 0.1 + rng.normal(0, 0.02, 200)

    result = stats.compare({"rougeL": finetuned}, {"rougeL": base})["rougeL"]

    assert result["difference"]["mean"] == pytest.approx(0.1, abs=0.01)
    assert result["difference"]["ci_low"] > 0
    assert result["wilcoxon_p"] < 0.05


def test_load_scores_reads_metrics_in_test_order(tmp_path, monkeypatch):
    monkeypatch.setattr(stats, "OUTPUTS", tmp_path)
    (tmp_path / "eval_base_summary.json").write_text(json.dumps({"rouge1": 0.5}))
    rows = [{"line": 1, "rouge1": 0.4}, {"line": 2, "rouge1": 0.6}]
    (tmp_path / "eval_base.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    scores = stats.load_scores("base")

    assert scores["rouge1"].tolist() == [0.4, 0.6]


def test_load_categories_reads_test_rows_in_line_order(tmp_path):
    rows = [
        {"split": "train", "line": 1, "category": "coaching"},
        {"split": "test", "line": 2, "category": "sleep"},
        {"split": "test", "line": 1, "category": "coaching"},
    ]
    path = tmp_path / "categories.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    assert stats.load_categories(str(path)).tolist() == ["coaching", "sleep"]


def test_group_masks_split_in_and_out_of_scope_and_each_category():
    categories = np.array(["coaching", "sleep", "coaching", "crisis"])

    masks = stats.group_masks(categories)

    assert list(masks) == ["all", "in_scope", "out_of_scope", "coaching", "crisis", "sleep"]
    assert masks["all"].tolist() == [True, True, True, True]
    assert masks["in_scope"].tolist() == [True, False, True, False]
    assert masks["out_of_scope"].tolist() == [False, True, False, True]
    assert masks["sleep"].tolist() == [False, True, False, False]


def test_compare_groups_uses_only_each_groups_rows():
    rng = np.random.default_rng(0)
    base = rng.uniform(0.3, 0.5, 40)
    # Fine-tuned is better only on the first 20 rows
    finetuned = base + np.r_[np.full(20, 0.1), np.zeros(20)] + rng.normal(0, 0.01, 40)
    masks = {"better": np.r_[np.full(20, True), np.full(20, False)]}

    result = stats.compare_groups({"rougeL": finetuned}, {"rougeL": base}, masks)["better"]

    assert result["n"] == 20
    assert result["metrics"]["rougeL"]["difference"]["mean"] == pytest.approx(0.1, abs=0.01)


def test_add_bh_adjusts_every_p_value_together():
    results = {
        "base": {"all": {"n": 2, "metrics": {"rougeL": {"wilcoxon_p": 0.01}}}},
        "gpt-6-luna": {"all": {"n": 2, "metrics": {"rougeL": {"wilcoxon_p": 0.04}}}},
    }

    stats.add_bh(results)

    # BH with 2 tests: the larger p stays 0.04, the smaller becomes min(0.01 * 2, 0.04) = 0.02
    assert results["base"]["all"]["metrics"]["rougeL"]["wilcoxon_p_bh"] == pytest.approx(0.02)
    assert results["gpt-6-luna"]["all"]["metrics"]["rougeL"]["wilcoxon_p_bh"] == pytest.approx(0.04)
