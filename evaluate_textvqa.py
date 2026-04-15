#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path

import torch
from datasets import load_dataset
from PIL import Image
from peft import PeftModel
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Qwen3-VL on TextVQA with ANLS + exact match.")
    parser.add_argument("--model-id", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--dataset-id", default="lmms-lab/textvqa")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-pixels", type=int, default=1024 * 1024)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--question-prefix", default="Answer the question based on the text in the image.")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--offload-dir", default="outputs/offload")
    parser.add_argument("--streaming", action="store_true")
    return parser.parse_args()


def is_fp8_model(model_id: str) -> bool:
    return model_id.endswith("-FP8")


def choose_attention_implementation() -> str:
    try:
        import flash_attn  # noqa: F401

        return "flash_attention_2"
    except Exception:
        return "sdpa"


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        curr = [i]
        for j, char_b in enumerate(b, start=1):
            insert_cost = curr[j - 1] + 1
            delete_cost = prev[j] + 1
            replace_cost = prev[j - 1] + (char_a != char_b)
            curr.append(min(insert_cost, delete_cost, replace_cost))
        prev = curr
    return prev[-1]


def anls_score(prediction: str, answers: list[str]) -> float:
    prediction = normalize_text(prediction)
    if not answers:
        return 0.0

    best = 0.0
    for answer in answers:
        answer = normalize_text(answer)
        max_len = max(len(prediction), len(answer))
        if max_len == 0:
            similarity = 1.0
        else:
            distance = levenshtein(prediction, answer)
            normalized_distance = distance / max_len
            similarity = 0.0 if normalized_distance > 0.5 else 1.0 - normalized_distance
        best = max(best, similarity)
    return best


def textvqa_accuracy(prediction: str, answers: list[str]) -> float:
    """TextVQA official accuracy: min(matches/3, 1), comparing a prediction
    against each human annotator's answer (normalised)."""
    if not answers:
        return 0.0
    norm_pred = normalize_text(prediction)
    norm_answers = [normalize_text(a) for a in answers]
    # For each annotator, count how many of the OTHER annotators agree with prediction
    # Standard TextVQA metric: average over annotators of min(count/3, 1)
    accs = []
    n = len(norm_answers)
    for i in range(n):
        others = norm_answers[:i] + norm_answers[i + 1:]
        matches = sum(1 for a in others if a == norm_pred)
        accs.append(min(matches / 3.0, 1.0))
    return sum(accs) / len(accs)


def build_messages(question: str, image, prefix: str) -> list[dict]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": f"{prefix}\nQuestion: {question}\nAnswer briefly."},
            ],
        }
    ]


def extract_images_from_messages(messages: list[dict]) -> list[Image.Image]:
    images: list[Image.Image] = []
    for message in messages:
        for item in message.get("content", []):
            if item.get("type") != "image":
                continue
            image_value = item.get("image")
            if isinstance(image_value, Image.Image):
                images.append(image_value.convert("RGB"))
            else:
                raise TypeError(f"Unsupported image type in evaluation: {type(image_value)}")
    return images


def load_model_and_processor(args: argparse.Namespace):
    processor = AutoProcessor.from_pretrained(args.model_id, max_pixels=args.max_pixels)
    processor.tokenizer.padding_side = "left"
    if args.device_map == "cuda:0":
        device_map = {"": 0}
    elif args.device_map == "auto":
        device_map = "auto"
    else:
        raise ValueError(f"Unsupported --device-map value: {args.device_map}")

    offload_dir = Path(args.offload_dir)
    offload_dir.mkdir(parents=True, exist_ok=True)

    if is_fp8_model(args.model_id):
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model_id,
            dtype="auto",
            attn_implementation=choose_attention_implementation(),
            device_map=device_map,
            offload_folder=str(offload_dir),
            max_memory={0: "43GiB", "cpu": "48GiB"},
        )
    else:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_enable_fp32_cpu_offload=True,
        )
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model_id,
            torch_dtype=torch.bfloat16,
            quantization_config=quant_config,
            attn_implementation=choose_attention_implementation(),
            device_map=device_map,
            offload_folder=str(offload_dir),
            max_memory={0: "43GiB", "cpu": "48GiB"},
        )
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()
    return model, processor


def generate_answer(model, processor, question: str, image, prefix: str, max_new_tokens: int) -> str:
    messages = build_messages(question, image, prefix)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs = extract_images_from_messages(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = {key: value.to(model.device) if torch.is_tensor(value) else value for key, value in inputs.items()}

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )

    trimmed_ids = generated_ids[:, inputs["input_ids"].shape[1] :]
    output = processor.batch_decode(trimmed_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return output[0].strip()


def main(args: argparse.Namespace) -> None:
    model, processor = load_model_and_processor(args)
    dataset = load_dataset(args.dataset_id, split=args.split, streaming=args.streaming)
    if args.streaming:
        iterator = iter(dataset)
    else:
        if args.max_samples is not None:
            dataset = dataset.select(range(min(args.max_samples, len(dataset))))
        iterator = iter(dataset)

    predictions = []
    anls_scores = []
    acc_scores = []

    for index, sample in enumerate(iterator):
        if args.max_samples is not None and index >= args.max_samples:
            break
        answers = sample.get("answers") or []
        prediction = generate_answer(
            model=model,
            processor=processor,
            question=sample["question"],
            image=sample["image"],
            prefix=args.question_prefix,
            max_new_tokens=args.max_new_tokens,
        )
        anls = anls_score(prediction, answers)
        acc = textvqa_accuracy(prediction, answers)
        anls_scores.append(anls)
        acc_scores.append(acc)
        predictions.append(
            {
                "index": index,
                "question_id": sample.get("question_id"),
                "question": sample["question"],
                "answers": answers,
                "prediction": prediction,
                "anls": anls,
                "textvqa_accuracy": acc,
            }
        )
        upper = args.max_samples if args.max_samples is not None else "?"
        print(f"[{index + 1}/{upper}] ANLS={anls:.4f} ACC={acc:.4f} prediction={prediction!r}")

    mean_anls = sum(anls_scores) / max(len(anls_scores), 1)
    mean_acc = sum(acc_scores) / max(len(acc_scores), 1)
    metrics = {
        "dataset_id": args.dataset_id,
        "split": args.split,
        "num_samples": len(predictions),
        "mean_anls": mean_anls,
        "mean_textvqa_accuracy": mean_acc,
        "adapter_path": args.adapter_path,
        "model_id": args.model_id,
    }
    output = {"metrics": metrics, "predictions": predictions}

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(parse_args())
