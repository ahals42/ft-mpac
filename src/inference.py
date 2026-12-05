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

    model = AutoModelForMultimodalLM.from_pretrained(
        cfg["model_id"],
        quantization_config=build_quantization_config(cfg),
        dtype=cfg["training"]["model_init_kwargs"]["dtype"],  # same dtype as training
        device_map="auto",
    )

    if adapter:
        model = PeftModel.from_pretrained(model, cfg["training"]["hub_model_id"])

    return model, processor


def generate_reply(model, processor, messages: list[dict]) -> str:
    """Reply to a conversation using the training chat template, with thinking off."""
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)

    # Greedy decoding so replies are repeatable; 200 tokens covers 2 to 3 sentences
    output = model.generate(**inputs, max_new_tokens=200, do_sample=False)

    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return processor.decode(new_tokens, skip_special_tokens=True).strip()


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
