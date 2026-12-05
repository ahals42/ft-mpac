"""Score test-set replies against the gold replies with Hugging Face evaluate (ROUGE, BERTScore)."""

import argparse
import json
from pathlib import Path

import evaluate

from inference import generate_reply, load_model
from train import load_config

ROUGE_TYPES = ["rouge1", "rouge2", "rougeL"]


def load_test(path: str) -> tuple[list[list[dict]], list[str]]:
    """Split each test conversation into the prompt (all but the last reply) and the gold reply."""
    with open(path) as f:
        conversations = [json.loads(line)["messages"] for line in f]

    return [c[:-1] for c in conversations], [c[-1]["content"] for c in conversations]


def score(predictions: list[str], references: list[str]) -> dict:
    """Average ROUGE-1, ROUGE-2, ROUGE-L and BERTScore F1 over all replies."""
    rouge = evaluate.load("rouge").compute(
        predictions=predictions,
        references=references,
        rouge_types=ROUGE_TYPES,
    )

    bertscore = evaluate.load("bertscore").compute(
        predictions=predictions,
        references=references,
        lang="en",
    )

    # ROUGE returns NumPy floats, which json can't save; BERTScore returns one F1 per reply
    f1 = bertscore["f1"]
    return {**{name: float(rouge[name]) for name in ROUGE_TYPES}, "bertscore_f1": sum(f1) / len(f1)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", action="store_true", help="score the base model, no adapter")
    parser.add_argument("--replies", help='score saved replies: one {"reply": ...} per test row')
    args = parser.parse_args()

    cfg = load_config()
    prompts, references = load_test(cfg["data"]["test_path"])

    if args.replies:
        name = "existing"
        with open(args.replies) as f:
            predictions = [json.loads(line)["reply"] for line in f]
    else:
        name = "base" if args.base else "finetuned"
        model, processor = load_model(cfg, adapter=not args.base)
        predictions = [generate_reply(model, processor, p) for p in prompts]

    scores = score(predictions, references)

    out = Path("outputs") / f"eval_{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(scores, indent=2))

    print(name, scores)


if __name__ == "__main__":
    main()
