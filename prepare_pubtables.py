#!/usr/bin/env python3
import argparse
import io
import json
import os
from pathlib import Path

from datasets import load_dataset
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export PubTables samples into local images + JSONL for QLoRA training.")
    parser.add_argument("--dataset-id", default="ds4sd/PubTables-1M_OTSL")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--question-prefix", default="Convert the table image into HTML.")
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


def render_html(html_tokens) -> str:
    if isinstance(html_tokens, list):
        return "".join(str(token) for token in html_tokens)
    if isinstance(html_tokens, str):
        return html_tokens
    return str(html_tokens)


def build_messages(image_path: str, html_target: str, prefix: str) -> list[dict]:
    prompt = f"{prefix}\nReturn only the table HTML without explanation."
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
            "content": [{"type": "text", "text": html_target}],
        },
    ]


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

            html_target = render_html(sample.get("html_restored") or sample.get("html"))
            if not html_target.strip():
                continue

            image = image_to_rgb(sample["image"])
            sample_id = sample.get("filename") or f"pubtables_{index}.jpg"
            stem = Path(sample_id).stem
            image_path = image_dir / f"{stem}.png"
            image.save(image_path)

            record = {
                "sample_id": stem,
                "dataset": "PubTables",
                "messages": build_messages(str(image_path.resolve()), html_target, args.question_prefix),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    print(f"Wrote {output_jsonl}", flush=True)
    print(f"Saved images under {image_dir}", flush=True)
    if args.streaming:
        os._exit(0)


if __name__ == "__main__":
    main(parse_args())
