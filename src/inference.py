"""Load the base model plus the trained adapter and chat with it."""

from peft import PeftModel
from transformers import AutoModelForMultimodalLM, AutoProcessor

from train import build_quantization_config, load_config

SYSTEM_PROMPT = (
    "You are a helpful assistant who is an expert in the Multi-Process Action Control (M-PAC) "
    "framework for physical activity behaviour change."
)


def load_model(cfg: dict, adapter: bool = True):
    """Load the base model (4-bit if set) and, unless adapter is False, attach the adapter."""
    # Qwen3.5 ships with a vision encoder, so the model card loads it as a multimodal model
    processor = AutoProcessor.from_pretrained(cfg["model_id"])
    # Batched generation needs padding on the left so every reply starts right after its prompt
    processor.tokenizer.padding_side = "left"

    model = AutoModelForMultimodalLM.from_pretrained(
        cfg["model_id"],
        quantization_config=build_quantization_config(cfg),
        dtype=cfg["training"]["model_init_kwargs"]["dtype"],  # same dtype as training
        device_map="auto",
    )

    if adapter:
        model = PeftModel.from_pretrained(model, cfg["training"]["hub_model_id"])

    return model, processor


def generate_replies(model, processor, conversations: list[list[dict]], batch_size: int):
    """Reply to each conversation, batch_size at a time, with thinking off."""
    replies = []

    for start in range(0, len(conversations), batch_size):
        inputs = processor.apply_chat_template(
            conversations[start : start + batch_size],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            padding=True,
        ).to(model.device)

        # Greedy decoding so replies are repeatable; 200 tokens covers 2 to 3 sentences.
        # Stop at <|im_end|> (the tokenizer's end of turn): the model config stops only at
        # <|endoftext|>, which the fine-tuned model often skips, so it ran on into made-up turns
        output = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            eos_token_id=processor.tokenizer.eos_token_id,
        )

        new_tokens = output[:, inputs["input_ids"].shape[1] :]
        decoded = processor.batch_decode(new_tokens, skip_special_tokens=True)
        replies += [reply.strip() for reply in decoded]

    return replies


def generate_reply(model, processor, messages: list[dict]) -> str:
    """Reply to one conversation."""
    return generate_replies(model, processor, [messages], batch_size=1)[0]


def main() -> None:
    model, processor = load_model(load_config())
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("Chat with the model. Type quit to stop.")

    while (text := input("you: ")) != "quit":
        messages.append({"role": "user", "content": text})

        reply = generate_reply(model, processor, messages)
        messages.append({"role": "assistant", "content": reply})

        print("model:", reply)


if __name__ == "__main__":
    main()
