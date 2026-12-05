"""Score frontier API models on the test set with the same system prompt and scoring as the base model."""

import argparse

import anthropic
import openai
from dotenv import load_dotenv

from evaluation import BASE_SYSTEM_PROMPT_PATH, load_test, save_results, with_system_prompt
from train import load_config

MAX_TOKENS = 200  # same reply cap as the open-weight models in inference.py


def reply_claude(client: anthropic.Anthropic, messages: list[dict]) -> str:
    """Claude Haiku 5.5 reply with thinking off; the system message goes in the system field."""
    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=MAX_TOKENS,
        thinking={"type": "disabled"},
        system=messages[0]["content"],
        messages=messages[1:],
    )

    return "".join(block.text for block in response.content if block.type == "text").strip()


def reply_gpt(client: openai.OpenAI, messages: list[dict]) -> str:
    """GPT-6 Luna reply with reasoning off; the system message goes in instructions."""
    response = client.responses.create(
        model="gpt-6-luna",
        reasoning={"effort": "none"},
        max_output_tokens=MAX_TOKENS,
        instructions=messages[0]["content"],
        input=messages[1:],
    )

    return response.output_text.strip()


# Model name (used in output file names) -> (client class, reply function)
MODELS = {
    "claude-haiku-5-5": (anthropic.Anthropic, reply_claude),
    "gpt-6-luna": (openai.OpenAI, reply_gpt),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    args = parser.parse_args()

    load_dotenv()  # API keys from .env; does nothing if the file is missing (e.g. Colab Secrets)

    prompts, references = load_test(load_config()["data"]["test_path"])
    prompts = with_system_prompt(prompts, BASE_SYSTEM_PROMPT_PATH.read_text().strip())

    client_class, reply = MODELS[args.model]
    client = client_class()
    predictions = [reply(client, p) for p in prompts]

    save_results(args.model, prompts, references, predictions)


if __name__ == "__main__":
    main()
