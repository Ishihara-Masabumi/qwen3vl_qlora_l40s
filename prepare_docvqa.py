#!/usr/bin/env python3
import argparse
import io
import json
import os
from pathlib import Path

from datasets import load_dataset
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export DocVQA samples into local images + JSONL for QLoRA training.")
    parser.add_argument("--dataset-id", default="pixparse/docvqa-single-page-questions")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--question-prefix", default="Answer the question about the document image.")
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--append", action="store_true")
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
    prompt = f"{prefix}\nQuestion: {question}\nAnswer briefly."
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


def main(args: argparse.Namespace) -> None:
    output_jsonl = Path(args.output_jsonl)
    image_dir = Path(args.image_dir)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    existing_ids: set[str] = set()
    existing_count = 0
    if args.append and output_jsonl.exists():
        with output_jsonl.open("r", encoding="utf-8") as existing_handle:
            for line in existing_handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                question_id = str(record.get("question_id"))
                if question_id:
                    existing_ids.add(question_id)
                existing_count += 1

    dataset = load_dataset(args.dataset_id, split=args.split, streaming=args.streaming)

    if args.streaming:
        iterator = iter(dataset)
    else:
        if args.max_samples is not None:
            dataset = dataset.select(range(min(args.max_samples, len(dataset))))
        iterator = iter(dataset)

    target_total = args.max_samples
    open_mode = "a" if args.append and output_jsonl.exists() else "w"
    with output_jsonl.open(open_mode, encoding="utf-8") as handle:
        written = 0
        for index, sample in enumerate(iterator):
            if target_total is not None and existing_count + written >= target_total:
                break
            image = image_to_rgb(sample["image"])
            question_id = sample.get("question_id", index)
            question_id_str = str(question_id)
            if question_id_str in existing_ids:
                continue
            image_path = image_dir / f"{question_id}.png"
            image.save(image_path)

            answers = sample.get("answers") or []
            if not answers:
                continue
            answer = answers[0]
            record = {
                "question_id": question_id,
                "dataset": "DocVQA",
                "messages": build_messages(str(image_path.resolve()), sample["question"], answer, args.question_prefix),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    print(f"Wrote {output_jsonl}")
    print(f"Saved images under {image_dir}")
    if args.streaming:
        os._exit(0)


if __name__ == "__main__":
    main(parse_args())
