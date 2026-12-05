"""Score test-set replies against the gold replies with Hugging Face evaluate (ROUGE, BERTScore)."""

import argparse
import json
from pathlib import Path
from statistics import mean

import evaluate

from inference import generate_replies, load_model
from train import load_config

ROUGE_TYPES = ["rouge1", "rouge2", "rougeL"]
METRICS = ROUGE_TYPES + ["bertscore_f1"]


def with_system_prompt(prompts: list[list[dict]], system_prompt: str) -> list[list[dict]]:
    """Replace the system message at the start of each conversation with system_prompt."""
    return [[{"role": "system", "content": system_prompt}] + p[1:] for p in prompts]


def load_test(path: str) -> tuple[list[list[dict]], list[str]]:
    """Split each test conversation into the prompt (all but the last reply) and the gold reply."""
    with open(path) as f:
        conversations = [json.loads(line)["messages"] for line in f]

    return [c[:-1] for c in conversations], [c[-1]["content"] for c in conversations]


def score(predictions: list[str], references: list[str]) -> list[dict]:
    """ROUGE-1, ROUGE-2, ROUGE-L and BERTScore F1 for each reply."""
    # use_aggregator=False returns one ROUGE score per reply instead of the average
    rouge = evaluate.load("rouge").compute(
        predictions=predictions,
        references=references,
        rouge_types=ROUGE_TYPES,
        use_aggregator=False,
    )

    bertscore = evaluate.load("bertscore").compute(
        predictions=predictions,
        references=references,
        lang="en",
    )

    # float() because ROUGE returns NumPy floats, which json can't save
    return [
        {**{name: float(rouge[name][i]) for name in ROUGE_TYPES}, "bertscore_f1": f1}
        for i, f1 in enumerate(bertscore["f1"])
    ]


def summarise(scores: list[dict]) -> dict:
    """Average of each metric over all replies."""
    return {metric: mean(s[metric] for s in scores) for metric in METRICS}


def save_results(name: str, prompts, references: list[str], predictions: list[str]) -> dict:
    """Score the replies, save rows and averages to outputs/eval_<name>*, return the averages."""
    scores = score(predictions, references)

    # One line per test question: what was asked, the gold reply, the model's reply, its scores
    rows = [
        {"line": i + 1, "question": p[-1]["content"], "gold": ref, "reply": pred, **s}
        for i, (p, ref, pred, s) in enumerate(zip(prompts, references, predictions, scores))
    ]
    summary = summarise(scores)

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    (out / f"eval_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / f"eval_{name}_summary.json").write_text(json.dumps(summary, indent=2))

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base", action="store_true", help="score the base model, no adapter, full system prompt"
    )
    args = parser.parse_args()

    cfg = load_config()
    prompts, references = load_test(cfg["data"]["test_path"])

    # Base model gets the full M-PAC, style and scope rules: everything the fine-tune learned
    if args.base:
        system_prompt = Path(cfg["evaluation"]["base_system_prompt_path"]).read_text().strip()
        prompts = with_system_prompt(prompts, system_prompt)

    name = "base" if args.base else "finetuned"
    model, processor = load_model(cfg, adapter=not args.base)
    predictions = generate_replies(model, processor, prompts, cfg["evaluation"]["batch_size"])

    print(name, save_results(name, prompts, references, predictions))


if __name__ == "__main__":
    main()
