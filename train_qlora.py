#!/usr/bin/env python3
import argparse
import json
import os
from dataclasses import dataclass
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen3VLMoeForConditionalGeneration,
    Trainer,
    TrainingArguments,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for Qwen3-VL on a single L40S 46GB.")
    parser.add_argument("--model-id", default="Qwen/Qwen3-VL-30B-A3B-Instruct")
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
    return parser.parse_args()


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

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    attn_implementation = choose_attention_implementation()
    model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        quantization_config=quant_config,
        attn_implementation=attn_implementation,
        device_map={"": 0},
    )

    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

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


def count_prompt_tokens(processor: AutoProcessor, messages: list[dict[str, Any]]) -> int:
    prompt_messages = messages[:-1]
    prompt_text = processor.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_image_inputs, prompt_video_inputs = process_vision_info(prompt_messages)
    prompt_batch = processor(
        text=[prompt_text],
        images=prompt_image_inputs,
        videos=prompt_video_inputs,
        padding=False,
        return_tensors="pt",
    )
    return int(prompt_batch["input_ids"].shape[1])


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
        video_inputs: list[Any] = []
        prompt_lengths: list[int] = []

        for messages in messages_batch:
            imgs, vids = process_vision_info(messages)
            image_inputs.append(imgs)
            video_inputs.append(vids)
            prompt_lengths.append(count_prompt_tokens(self.processor, messages))

        batch = self.processor(
            text=texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        labels = batch["input_ids"].clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        for row_index, prompt_length in enumerate(prompt_lengths):
            clamped = min(prompt_length, labels.shape[1])
            labels[row_index, :clamped] = -100

        batch["labels"] = labels
        return batch


def main(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    records = read_jsonl(args.train_file)
    dataset = Dataset.from_list(records)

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

    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)


if __name__ == "__main__":
    args = parse_args()
    main(args)
