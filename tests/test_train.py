"""Tests for train.py, with the dataset and trainer replaced by mocks (no GPU or downloads)."""

from unittest import mock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
import train  # noqa: E402


def test_quantization_config_is_none_for_plain_lora():
    cfg = {"quantize_4bit": False, "training": {}}

    assert train.build_quantization_config(cfg) is None


def test_quantization_config_uses_fp16_nf4_on_t4():
    cfg = {"quantize_4bit": True, "training": {"fp16": True}}

    quantization = train.build_quantization_config(cfg)

    assert quantization.load_in_4bit
    assert quantization.bnb_4bit_quant_type == "nf4"
    assert quantization.bnb_4bit_compute_dtype == torch.float16


@mock.patch("train.SFTTrainer")
@mock.patch("train.load_dataset")
def test_build_trainer_passes_config_values(load_dataset, trainer):
    train.build_trainer(train.load_config())

    args = trainer.call_args.kwargs["args"]

    assert args.learning_rate == 2e-4
    assert args.assistant_only_loss
    assert trainer.call_args.kwargs["peft_config"].target_modules == "all-linear"


@mock.patch("train.SFTTrainer")
@mock.patch("train.load_dataset")
def test_smoke_test_neither_saves_nor_pushes(load_dataset, trainer):
    train.build_trainer(train.load_config(), max_steps=5)

    args = trainer.call_args.kwargs["args"]

    assert args.max_steps == 5
    assert not args.push_to_hub
    assert not args.load_best_model_at_end
