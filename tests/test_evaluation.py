"""Tests for evaluation.py, with Hugging Face evaluate metrics mocked so nothing is downloaded."""

from unittest import mock

import pytest

pytest.importorskip("torch")
pytest.importorskip("evaluate")
import evaluation  # noqa: E402


def fake_metric(name):
    """Stand-in for evaluate.load with fixed scores."""
    metric = mock.Mock()

    if name == "rouge":
        metric.compute.return_value = {"rouge1": 0.6, "rouge2": 0.5, "rougeL": 0.4}
    else:
        metric.compute.return_value = {"f1": [0.9, 0.7]}

    return metric


@mock.patch("evaluation.evaluate.load", side_effect=fake_metric)
def test_score_returns_rouge_and_mean_bertscore(load):
    scores = evaluation.score(["a", "b"], ["a", "c"])

    expected = {"rouge1": 0.6, "rouge2": 0.5, "rougeL": 0.4, "bertscore_f1": 0.8}
    assert scores == pytest.approx(expected)


def test_load_test_splits_prompt_and_gold_reply():
    prompts, references = evaluation.load_test("data/test.jsonl")

    assert len(prompts) == len(references) == 500
    assert prompts[0][-1]["role"] == "user"
