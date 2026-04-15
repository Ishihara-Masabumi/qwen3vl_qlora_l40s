#!/usr/bin/env python3
import os
from pathlib import Path

import gradio as gr
import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration


MODEL_ID = os.environ.get("QWEN3VL_MODEL_ID", "Qwen/Qwen3-VL-8B-Instruct")
MAX_PIXELS = int(os.environ.get("QWEN3VL_MAX_PIXELS", str(1024 * 1024)))
MAX_NEW_TOKENS = int(os.environ.get("QWEN3VL_MAX_NEW_TOKENS", "256"))
HOST = os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0")
PORT = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))


def choose_attention_implementation() -> str:
    try:
        import flash_attn  # noqa: F401

        return "flash_attention_2"
    except Exception:
        return "sdpa"


def load_model_bundle():
    processor = AutoProcessor.from_pretrained(MODEL_ID, max_pixels=MAX_PIXELS, local_files_only=True)
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        quantization_config=quant_config,
        attn_implementation=choose_attention_implementation(),
        device_map={"": 0},
        local_files_only=True,
    )
    model.eval()
    return model, processor


MODEL, PROCESSOR = load_model_bundle()


def infer(image, prompt: str, max_new_tokens: int):
    if not prompt.strip():
        return "Prompt is required."

    messages = [{"role": "user", "content": []}]
    if image is not None:
        if not isinstance(image, Image.Image):
            image = Image.open(image).convert("RGB")
        else:
            image = image.convert("RGB")
        messages[0]["content"].append({"type": "image", "image": image})
    messages[0]["content"].append({"type": "text", "text": prompt})

    text = PROCESSOR.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [image] if image is not None else None
    if images is None:
        inputs = PROCESSOR(text=[text], padding=True, return_tensors="pt")
    else:
        inputs = PROCESSOR(text=[text], images=images, padding=True, return_tensors="pt")
    inputs = {key: value.to(MODEL.device) if torch.is_tensor(value) else value for key, value in inputs.items()}

    with torch.inference_mode():
        generated_ids = MODEL.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True)

    trimmed_ids = generated_ids[:, inputs["input_ids"].shape[1] :]
    output = PROCESSOR.batch_decode(trimmed_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
    return output


def build_ui():
    with gr.Blocks(title="Qwen3-VL Gradio Demo") as demo:
        gr.Markdown("# Qwen3-VL Demo")
        gr.Markdown(f"Model: `{MODEL_ID}`")

        with gr.Row():
            image_input = gr.Image(type="pil", label="Image", sources=["upload", "clipboard"])
            with gr.Column():
                prompt_input = gr.Textbox(
                    label="Prompt",
                    lines=6,
                    value="Describe the image briefly.",
                )
                tokens_input = gr.Slider(
                    minimum=16,
                    maximum=1024,
                    step=16,
                    value=min(MAX_NEW_TOKENS, 256),
                    label="Max new tokens",
                )
                run_button = gr.Button("Run")
        output_text = gr.Textbox(label="Model output", lines=12)

        run_button.click(
            infer,
            inputs=[image_input, prompt_input, tokens_input],
            outputs=[output_text],
        )
    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.queue(api_open=False).launch(server_name=HOST, server_port=PORT, share=False)
