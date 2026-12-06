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
    processor.batch_decode.return_value = ["  Sounds like a good start.  "]
    model = mock.Mock()
    model.generate.return_value = torch.tensor([[1, 2, 3, 7, 8]])

    reply = inference.generate_reply(model, processor, [{"role": "user", "content": "hi"}])

    assert reply == "Sounds like a good start."
    assert processor.batch_decode.call_args.args[0].tolist() == [[7, 8]]


def test_generate_replies_keeps_order_across_batches():
    processor = mock.Mock()
    processor.apply_chat_template.return_value = FakeInputs(input_ids=torch.tensor([[1]]))
    processor.batch_decode.side_effect = [["a", "b"], ["c"]]
    model = mock.Mock()
    model.generate.return_value = torch.tensor([[1, 2]])
    conversations = [[{"role": "user", "content": str(i)}] for i in range(3)]

    replies = inference.generate_replies(model, processor, conversations, batch_size=2)

    assert replies == ["a", "b", "c"]
    batches = [call.args[0] for call in processor.apply_chat_template.call_args_list]
    assert batches == [conversations[:2], conversations[2:]]
    assert processor.apply_chat_template.call_args.kwargs["padding"] is True


@mock.patch("inference.PeftModel")
@mock.patch("inference.AutoModelForMultimodalLM")
@mock.patch("inference.AutoProcessor")
def test_load_model_uses_training_dtype(processor_class, model_class, peft):
    inference.load_model(inference.load_config())

    assert model_class.from_pretrained.call_args.kwargs["dtype"] == "float16"


@mock.patch("inference.PeftModel")
@mock.patch("inference.AutoModelForMultimodalLM")
@mock.patch("inference.AutoProcessor")
def test_load_model_pads_on_the_left(processor_class, model_class, peft):
    _, processor = inference.load_model(inference.load_config())

    assert processor.tokenizer.padding_side == "left"


def test_generate_reply_turns_thinking_off_and_is_greedy():
    processor = mock.Mock()
    processor.apply_chat_template.return_value = FakeInputs(input_ids=torch.tensor([[1]]))
    processor.batch_decode.return_value = ["ok"]
    model = mock.Mock()
    model.generate.return_value = torch.tensor([[1, 2]])

    inference.generate_reply(model, processor, [])

    assert processor.apply_chat_template.call_args.kwargs["enable_thinking"] is False
    assert model.generate.call_args.kwargs["do_sample"] is False


def test_generate_reply_stops_at_the_tokenizers_end_of_turn():
    processor = mock.Mock()
    processor.tokenizer.eos_token_id = 248046  # <|im_end|> in Qwen3.5
    processor.apply_chat_template.return_value = FakeInputs(input_ids=torch.tensor([[1]]))
    processor.batch_decode.return_value = ["ok"]
    model = mock.Mock()
    model.generate.return_value = torch.tensor([[1, 2]])

    inference.generate_reply(model, processor, [])

    assert model.generate.call_args.kwargs["eos_token_id"] == 248046
