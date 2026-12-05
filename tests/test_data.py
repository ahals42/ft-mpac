"""Checks that the data files load and are in the chat format training expects."""

import json

import pytest

SYSTEM_PROMPT = (
    "You are a helpful assistant who is an expert in the Multi-Process Action Control (M-PAC) "
    "framework for physical activity behaviour change."
)
SIZES = {"train": 2677, "val": 300, "test": 500}


def read(name: str) -> list[dict]:
    with open(f"data/{name}.jsonl") as f:
        return [json.loads(line) for line in f]


@pytest.mark.parametrize("name", SIZES)
def test_file_loads_with_expected_rows(name):
    assert len(read(name)) == SIZES[name]


@pytest.mark.parametrize("name", SIZES)
def test_rows_are_chat_messages(name):
    for row in read(name):
        messages = row["messages"]
        roles = [m["role"] for m in messages[1:]]

        assert list(row) == ["messages"]
        assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert roles and roles == ["user", "assistant"] * (len(roles) // 2)
        assert all(m["content"].strip() for m in messages)
