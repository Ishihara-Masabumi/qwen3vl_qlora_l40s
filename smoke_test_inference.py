#!/usr/bin/env python3
import argparse

import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal Qwen3-VL load test on one L40S.")
    parser.add_argument("--model-id", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--prompt", default="Reply with exactly: OK")
    parser.add_argument("--image", default=None, help="Optional absolute path to an image.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-pixels", type=int, default=1024 * 1024)
    return parser.parse_args()


def is_fp8_model(model_id: str) -> bool:
    return model_id.endswith("-FP8")


def choose_attention_implementation() -> str:
    try:
        import flash_attn  # noqa: F401

        return "flash_attention_2"
    except Exception:
        return "sdpa"


def build_messages(prompt: str, image_path: str | None) -> list[dict]:
    content: list[dict] = []
    if image_path:
        content.append({"type": "image", "image": image_path})
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def extract_images_from_messages(messages: list[dict]) -> list[Image.Image]:
    images: list[Image.Image] = []
    for message in messages:
        for item in message.get("content", []):
            if item.get("type") != "image":
                continue
            with Image.open(item["image"]) as image:
                images.append(image.convert("RGB"))
    return images


def main(args: argparse.Namespace) -> None:
    processor = AutoProcessor.from_pretrained(args.model_id, max_pixels=args.max_pixels)
    if is_fp8_model(args.model_id):
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model_id,
            dtype="auto",
            attn_implementation=choose_attention_implementation(),
            device_map="auto",
        )
    else:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model_id,
            torch_dtype=torch.bfloat16,
            quantization_config=quant_config,
            attn_implementation=choose_attention_implementation(),
            device_map={"": 0},
        )
    model.eval()

    messages = build_messages(args.prompt, args.image)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs = extract_images_from_messages(messages)
    if image_inputs:
        inputs = processor(
            text=[text],
            images=image_inputs,
            padding=True,
            return_tensors="pt",
        )
    else:
        inputs = processor(
            text=[text],
            padding=True,
            return_tensors="pt",
        )
    inputs = {key: value.to(model.device) if torch.is_tensor(value) else value for key, value in inputs.items()}

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)

    trimmed_ids = generated_ids[:, inputs["input_ids"].shape[1] :]
    output = processor.batch_decode(trimmed_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Allocated GB: {torch.cuda.memory_allocated() / 1024**3:.2f}")
    print(f"Reserved GB: {torch.cuda.memory_reserved() / 1024**3:.2f}")
    print("Model response:")
    print(output[0].strip())


if __name__ == "__main__":
    main(parse_args())
