"""Tests for evaluate_frontier.py, with the API clients replaced by mocks (no calls, no cost)."""

from unittest import mock

import pytest

pytest.importorskip("torch")
pytest.importorskip("anthropic")
pytest.importorskip("openai")
import evaluate_frontier  # noqa: E402

MESSAGES = [
    {"role": "system", "content": "full rules"},
    {"role": "user", "content": "how do i start walking"},
]


def test_reply_claude_sends_system_separately_with_thinking_off():
    client = mock.Mock()
    text_block = mock.Mock(type="text", text=" Try a short walk. ")
    client.messages.create.return_value.content = [text_block]

    reply = evaluate_frontier.reply_claude(client, "claude-haiku-5-5", MESSAGES)

    kwargs = client.messages.create.call_args.kwargs
    assert reply == "Try a short walk."
    assert kwargs["system"] == "full rules"
    assert kwargs["messages"] == MESSAGES[1:]
    assert kwargs["thinking"] == {"type": "disabled"}
    assert kwargs["max_tokens"] == 200
    assert kwargs["model"] == "claude-haiku-5-5"


def test_reply_gpt_sends_instructions_with_reasoning_off():
    client = mock.Mock()
    client.responses.create.return_value.output_text = " Try a short walk. "

    reply = evaluate_frontier.reply_gpt(client, "gpt-6-luna", MESSAGES)

    kwargs = client.responses.create.call_args.kwargs
    assert reply == "Try a short walk."
    assert kwargs["instructions"] == "full rules"
    assert kwargs["input"] == MESSAGES[1:]
    assert kwargs["reasoning"] == {"effort": "none"}
    assert kwargs["max_output_tokens"] == 200
    assert kwargs["model"] == "gpt-6-luna"


def test_reply_all_keeps_prompt_order():
    prompts = [[{"role": "user", "content": str(number)}] for number in range(20)]

    def fake_reply(client, model, messages):
        return messages[-1]["content"]

    replies = evaluate_frontier.reply_all(fake_reply, None, "model", prompts, workers=8)

    assert replies == [str(number) for number in range(20)]
