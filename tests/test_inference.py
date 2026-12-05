"""Tests for inference.py, with the model and processor replaced by small fakes."""

from unittest import mock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
import inference  # noqa: E402


class FakeInputs(dict):
    def to(self, device):
        return self


def test_generate_reply_returns_only_the_new_tokens():
    processor = mock.Mock()
    processor.apply_chat_template.return_value = FakeInputs(input_ids=torch.tensor([[1, 2, 3]]))
    processor.decode.return_value = "  Sounds like a good start.  "
    model = mock.Mock()
    model.generate.return_value = torch.tensor([[1, 2, 3, 7, 8]])

    reply = inference.generate_reply(model, processor, [{"role": "user", "content": "hi"}])

    assert reply == "Sounds like a good start."
    assert processor.decode.call_args.args[0].tolist() == [7, 8]


@mock.patch("inference.PeftModel")
@mock.patch("inference.AutoModelForMultimodalLM")
@mock.patch("inference.AutoProcessor")
def test_load_model_uses_training_dtype(processor_class, model_class, peft):
    inference.load_model(inference.load_config())

    assert model_class.from_pretrained.call_args.kwargs["dtype"] == "float16"


def test_generate_reply_turns_thinking_off_and_is_greedy():
    processor = mock.Mock()
    processor.apply_chat_template.return_value = FakeInputs(input_ids=torch.tensor([[1]]))
    processor.decode.return_value = "ok"
    model = mock.Mock()
    model.generate.return_value = torch.tensor([[1, 2]])

    inference.generate_reply(model, processor, [])

    assert processor.apply_chat_template.call_args.kwargs["enable_thinking"] is False
    assert model.generate.call_args.kwargs["do_sample"] is False
