"""Tests for plot_loss.py on a tiny made-up log."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("matplotlib")
import plot_loss  # noqa: E402

LOG = [
    {"epoch": 0.5, "loss": 1.5, "grad_norm": 0.8},
    {"epoch": 1.0, "loss": 1.2, "grad_norm": 0.9},
    {"epoch": 1.0, "eval_loss": 1.1},
    {"epoch": 1.0, "train_loss": 1.3, "train_runtime": 100},
]


def test_split_losses_separates_training_and_validation():
    train, val = plot_loss.split_losses(LOG)

    assert train == [(0.5, 1.5), (1.0, 1.2)]
    assert val == [(1.0, 1.1)]


def test_find_log_picks_the_latest_checkpoint(tmp_path):
    for step in (168, 504, 336):
        (tmp_path / f"checkpoint-{step}").mkdir()

    assert plot_loss.find_log(str(tmp_path)) == tmp_path / "checkpoint-504" / "trainer_state.json"


def test_find_log_explains_missing_checkpoints(tmp_path):
    with pytest.raises(FileNotFoundError, match="run full training first"):
        plot_loss.find_log(str(tmp_path))


def test_plot_saves_a_png(tmp_path):
    train, val = plot_loss.split_losses(LOG)

    plot_loss.plot(train, val, tmp_path / "loss.png")

    assert (tmp_path / "loss.png").stat().st_size > 0
