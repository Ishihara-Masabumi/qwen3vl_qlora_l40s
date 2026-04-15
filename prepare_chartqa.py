#!/usr/bin/env python3
import argparse
import io
import json
import os
from pathlib import Path

from datasets import load_dataset
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export ChartQA samples into local images + JSONL for QLoRA training.")
    parser.add_argument("--dataset-id", default="HuggingFaceM4/ChartQA")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--question-prefix", default="Answer the question about the chart image.")
    parser.add_argument("--streaming", action="store_true")
    return parser.parse_args()


def image_to_rgb(image_field) -> Image.Image:
    if isinstance(image_field, Image.Image):
        return image_field.convert("RGB")
    if isinstance(image_field, dict):
        if image_field.get("bytes") is not None:
            return Image.open(io.BytesIO(image_field["bytes"])).convert("RGB")
        if image_field.get("path") is not None:
            return Image.open(image_field["path"]).convert("RGB")
    raise TypeError(f"Unsupported image field type: {type(image_field)}")


def build_messages(image_path: str, question: str, answer: str, prefix: str) -> list[dict]:
    prompt = f"{prefix}\nQuestion: {question}\nAnswer with a short phrase or number."
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": answer}],
        },
    ]


def coerce_answer(label_value) -> str:
    if isinstance(label_value, list):
        for item in label_value:
            if isinstance(item, str) and item.strip():
                return item.strip()
        return ""
    if isinstance(label_value, str):
        return label_value.strip()
    return str(label_value).strip()


def main(args: argparse.Namespace) -> None:
    output_jsonl = Path(args.output_jsonl)
    image_dir = Path(args.image_dir)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(args.dataset_id, split=args.split, streaming=args.streaming)
    iterator = iter(dataset)

    with output_jsonl.open("w", encoding="utf-8") as handle:
        written = 0
        for index, sample in enumerate(iterator):
            if args.max_samples is not None and written >= args.max_samples:
                break

            answer = coerce_answer(sample.get("label"))
            if not answer:
                continue

            image = image_to_rgb(sample["image"])
            sample_id = sample.get("id", f"chartqa_{index}")
            image_path = image_dir / f"{sample_id}.png"
            image.save(image_path)

            record = {
                "sample_id": sample_id,
                "dataset": "ChartQA",
                "messages": build_messages(str(image_path.resolve()), sample["query"], answer, args.question_prefix),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    print(f"Wrote {output_jsonl}", flush=True)
    print(f"Saved images under {image_dir}", flush=True)
    if args.streaming:
        os._exit(0)


if __name__ == "__main__":
    main(parse_args())
