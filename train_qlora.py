#!/usr/bin/env python3
import argparse
import json
import os
from dataclasses import dataclass
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from PIL import Image, PngImagePlugin

PngImagePlugin.MAX_TEXT_CHUNK = 256 * 1024 * 1024
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for Qwen3-VL on a single L40S 46GB.")
    parser.add_argument("--model-id", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-pixels", type=int, default=1024 * 1024)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--resume-from-checkpoint", default=None)
    return parser.parse_args()


def is_fp8_model(model_id: str) -> bool:
    return model_id.endswith("-FP8")


def read_jsonl(path: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "messages" not in record:
                raise ValueError(f"{path}:{line_number} is missing a 'messages' field.")
            validate_messages(record["messages"], path, line_number)
            records.append(record)
    if not records:
        raise ValueError(f"No training examples were found in {path}.")
    return records


def validate_messages(messages: list[dict[str, Any]], path: str, line_number: int) -> None:
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{path}:{line_number} has an invalid messages list.")
    if messages[-1].get("role") != "assistant":
        raise ValueError(f"{path}:{line_number} must end with an assistant message.")
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            raise ValueError(f"{path}:{line_number} has non-list content.")
        for item in content:
            if item.get("type") == "image":
                image_path = item.get("image")
                if not image_path:
                    raise ValueError(f"{path}:{line_number} has an image item without 'image'.")
                if not os.path.exists(image_path):
                    raise FileNotFoundError(f"{path}:{line_number} references a missing image: {image_path}")


def choose_attention_implementation() -> str:
    try:
        import flash_attn  # noqa: F401

        return "flash_attention_2"
    except Exception:
        return "sdpa"


def build_model_and_processor(args: argparse.Namespace):
    processor = AutoProcessor.from_pretrained(args.model_id, max_pixels=args.max_pixels)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    attn_implementation = choose_attention_implementation()
    if is_fp8_model(args.model_id):
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model_id,
            dtype="auto",
            attn_implementation=attn_implementation,
            device_map="auto",
            offload_folder=os.path.join(args.output_dir, "offload"),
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
            attn_implementation=attn_implementation,
            device_map="auto",
            offload_folder=os.path.join(args.output_dir, "offload"),
            max_memory={0: "43GiB", "cpu": "48GiB"},
        )

    model.config.use_cache = False
    if not is_fp8_model(args.model_id):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, processor


def ensure_rgb(path: str) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def extract_images_from_messages(messages: list[dict[str, Any]]) -> list[Image.Image]:
    images: list[Image.Image] = []
    for message in messages:
        for item in message.get("content", []):
            if item.get("type") != "image":
                continue
            image_value = item.get("image")
            if isinstance(image_value, Image.Image):
                images.append(image_value.convert("RGB"))
            elif isinstance(image_value, str):
                images.append(ensure_rgb(image_value))
            else:
                raise TypeError(f"Unsupported image type: {type(image_value)}")
    return images


@dataclass
class Qwen3VLCollator:
    processor: AutoProcessor
    max_length: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts: list[str] = []
        messages_batch: list[list[dict[str, Any]]] = []

        for feature in features:
            messages = feature["messages"]
            rendered = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            texts.append(rendered)
            messages_batch.append(messages)

        image_inputs: list[Any] = []
        for messages in messages_batch:
            imgs = extract_images_from_messages(messages)
            image_inputs.append(imgs[0] if len(imgs) == 1 else imgs)

        batch = self.processor(
            text=texts,
            images=image_inputs,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        labels = batch["input_ids"].clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        batch["labels"] = labels
        return batch


class JsonlListDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


def main(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    records = read_jsonl(args.train_file)
    dataset = JsonlListDataset(records)

    model, processor = build_model_and_processor(args)
    collator = Qwen3VLCollator(processor=processor, max_length=args.max_length)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        bf16=True,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        dataloader_num_workers=args.num_workers,
        remove_unused_columns=False,
        report_to=args.report_to,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        max_grad_norm=1.0,
        gradient_checkpointing=True,
        ddp_find_unused_parameters=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)


if __name__ == "__main__":
    args = parse_args()
    main(args)
