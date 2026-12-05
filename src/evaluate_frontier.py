"""Score frontier API models on the test set, with the base model's system prompt and scoring."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import anthropic
import openai
from dotenv import load_dotenv

from evaluation import load_test, save_results, with_system_prompt
from train import load_config

MAX_TOKENS = 200  # same reply cap as the open-weight models in inference.py


def reply_claude(client: anthropic.Anthropic, model: str, messages: list[dict]) -> str:
    """Claude reply with thinking off; the system message goes in the system field."""
    response = client.messages.create(
        model=model,
        max_tokens=MAX_TOKENS,
        thinking={"type": "disabled"},
        system=messages[0]["content"],
        messages=messages[1:],
    )

    return "".join(block.text for block in response.content if block.type == "text").strip()


def reply_gpt(client: openai.OpenAI, model: str, messages: list[dict]) -> str:
    """GPT reply with reasoning off; the system message goes in instructions."""
    response = client.responses.create(
        model=model,
        reasoning={"effort": "none"},
        max_output_tokens=MAX_TOKENS,
        instructions=messages[0]["content"],
        input=messages[1:],
    )

    return response.output_text.strip()


def reply_all(reply, client, model: str, prompts: list[list[dict]], workers: int) -> list[str]:
    """Send prompts in parallel; replies come back in the same order as the prompts."""
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(partial(reply, client, model), prompts))


# Provider -> (client class, reply function); the model IDs are in the config
PROVIDERS = {
    "claude": (anthropic.Anthropic, reply_claude),
    "gpt": (openai.OpenAI, reply_gpt),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=PROVIDERS, required=True)
    args = parser.parse_args()

    load_dotenv()  # API keys from .env; does nothing if the file is missing (e.g. Colab Secrets)

    cfg = load_config()
    model = cfg["evaluation"][f"{args.provider}_model"]

    prompts, references = load_test(cfg["data"]["test_path"])
    system_prompt = Path(cfg["evaluation"]["base_system_prompt_path"]).read_text().strip()
    prompts = with_system_prompt(prompts, system_prompt)

    client_class, reply = PROVIDERS[args.provider]
    client = client_class()
    workers = cfg["evaluation"]["frontier_workers"]
    predictions = reply_all(reply, client, model, prompts, workers)

    print(model, save_results(model, prompts, references, predictions))


if __name__ == "__main__":
    main()
