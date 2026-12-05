"""Tests for stats.py on small made-up scores."""

import json

import numpy as np
import pytest

pytest.importorskip("scipy")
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
