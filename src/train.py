"""Fine-tune the base model with QLoRA using TRL, then push the adapter to the Hub."""

import argparse

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

CONFIG_PATH = "configs/lora_config.yaml"


def load_config(path: str = CONFIG_PATH) -> dict:
    """Read the YAML config."""
    with open(path) as f:
        return yaml.safe_load(f)


def build_quantization_config(cfg: dict) -> BitsAndBytesConfig | None:
    """Return the 4-bit loading config for QLoRA, or None for plain LoRA."""
    if not cfg["quantize_4bit"]:
        return None

    # fp16 on the T4; bf16 on GPUs that support it
    compute_dtype = torch.float16 if cfg["training"].get("fp16") else torch.bfloat16

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )


def build_trainer(cfg: dict, max_steps: int | None = None) -> SFTTrainer:
    """Build the SFTTrainer from the config. max_steps turns it into a quick smoke test."""
    data = load_dataset(
        "json",
        data_files={"train": cfg["data"]["train_path"], "validation": cfg["data"]["val_path"]},
    )

    training = dict(cfg["training"])

    if max_steps:
        # Smoke test: a few steps, one validation check, nothing saved or pushed
        training.update(
            max_steps=max_steps,
            eval_strategy="steps",
            eval_steps=max_steps,
            save_strategy="no",
            load_best_model_at_end=False,
            push_to_hub=False,
        )

    trainer = SFTTrainer(
        model=cfg["model_id"],
        args=SFTConfig(**training),
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        peft_config=LoraConfig(**cfg["lora"]),
        quantization_config=build_quantization_config(cfg),
    )

    # TRL stores LoRA weights in bf16 for 4-bit models, but the fp16 gradient scaler
    # needs float32 (PEFT's own default for adapters)
    for param in trainer.model.parameters():
        if param.requires_grad:
            param.data = param.data.float()

    return trainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_steps", type=int, help="run only this many steps (smoke test)")
    args = parser.parse_args()

    trainer = build_trainer(load_config(), args.max_steps)

    trainer.train()

    # push_to_hub saves the best adapter to output_dir, then uploads it
    if not args.max_steps:
        trainer.push_to_hub()


if __name__ == "__main__":
    main()
