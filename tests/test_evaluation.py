"""Tests for evaluation.py, with Hugging Face evaluate metrics mocked so nothing is downloaded."""

from unittest import mock

import pytest

pytest.importorskip("torch")
pytest.importorskip("evaluate")
import evaluation  # noqa: E402


def fake_metric(name):
    """Stand-in for evaluate.load with fixed per-reply scores for two replies."""
    metric = mock.Mock()

    if name == "rouge":
        metric.compute.return_value = {
            "rouge1": [1.0, 0.2],
            "rouge2": [1.0, 0.0],
            "rougeL": [1.0, 0.1],
        }
    else:
        metric.compute.return_value = {"f1": [0.9, 0.7]}

    return metric


@mock.patch("evaluation.evaluate.load", side_effect=fake_metric)
def test_score_gives_one_row_per_reply(load):
    scores = evaluation.score(["a", "b"], ["a", "c"])

    assert scores == [
        {"rouge1": 1.0, "rouge2": 1.0, "rougeL": 1.0, "bertscore_f1": 0.9},
        {"rouge1": 0.2, "rouge2": 0.0, "rougeL": 0.1, "bertscore_f1": 0.7},
    ]


def test_summarise_averages_each_metric():
    scores = [
        {"rouge1": 1.0, "rouge2": 1.0, "rougeL": 1.0, "bertscore_f1": 0.9},
        {"rouge1": 0.2, "rouge2": 0.0, "rougeL": 0.1, "bertscore_f1": 0.7},
    ]

    summary = evaluation.summarise(scores)

    expected = {"rouge1": 0.6, "rouge2": 0.5, "rougeL": 0.55, "bertscore_f1": 0.8}
    assert summary == pytest.approx(expected)


def test_load_test_splits_prompt_and_gold_reply():
    prompts, references = evaluation.load_test("data/test.jsonl")

    assert len(prompts) == len(references) == 500
    assert prompts[0][-1]["role"] == "user"
