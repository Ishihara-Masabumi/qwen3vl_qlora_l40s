# Qwen3-VL QLoRA on L40S 46GB

This directory contains a practical single-GPU starter kit for fine-tuning `Qwen/Qwen3-VL-30B-A3B-Instruct` with QLoRA on one `NVIDIA L40S 46GB`.

What is included:

- `setup_env.sh`: environment setup script for this machine
- `requirements.txt`: Python dependencies
- `train_qlora.py`: single-GPU QLoRA training script
- `smoke_test_inference.py`: minimal load-and-generate test
- `run_train.sh`: example training command
- `run_smoke_test.sh`: example smoke test command
- `data/example_train.jsonl`: sample multimodal SFT dataset

## Recommended environment

Do not use the system `Python 3.13` for this workflow. Use a dedicated conda environment with `Python 3.11`.

The setup script does that for you:

```bash
cd /home/ubuntu/qwen3vl_qlora_l40s
bash setup_env.sh
conda activate qwen3vl-qlora
```

If you need Hugging Face access:

```bash
huggingface-cli login
```

## Dependency notes

- `transformers` is installed from source because the model card recommends the latest version.
- `flash-attn` is optional in the script. If unavailable, the code falls back to `sdpa`.
- `qwen-vl-utils` is used to prepare image inputs cleanly.

## Data format

Use JSONL, one sample per line.

Each record should have a `messages` array. The final message must be the assistant target we want to train on.

Example:

```json
{
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image", "image": "/absolute/path/to/image.jpg"},
        {"type": "text", "text": "Describe the image in one sentence."}
      ]
    },
    {
      "role": "assistant",
      "content": [
        {"type": "text", "text": "A dog is running through shallow water."}
      ]
    }
  ]
}
```

## Quick start

1. Prepare a JSONL dataset like `data/example_train.jsonl`.
2. Run the smoke test first.
3. Start training with conservative image resolution and batch size.

```bash
cd /home/ubuntu/qwen3vl_qlora_l40s
conda activate qwen3vl-qlora

bash run_smoke_test.sh
bash run_train.sh
```

## L40S-oriented defaults

The defaults in `train_qlora.py` are intentionally conservative:

- 4-bit QLoRA with NF4
- `bf16` compute
- `batch_size=1`
- `gradient_accumulation_steps=8`
- `gradient_checkpointing` enabled
- `max_pixels=1024*1024`
- text-side LoRA targets only

These settings are a reasonable first pass for a single `46GB` GPU. If you hit OOM:

- lower `--max-pixels`
- lower `--max-length`
- keep `--per-device-train-batch-size 1`
- increase gradient accumulation instead of batch size

## Output layout

- Base checkpoints and adapter weights go under `outputs/`
- Logs and training state are written by Hugging Face `Trainer`

## Typical commands

Smoke test:

```bash
python smoke_test_inference.py \
  --model-id Qwen/Qwen3-VL-30B-A3B-Instruct \
  --prompt "Reply with exactly: OK"
```

Training:

```bash
python train_qlora.py \
  --model-id Qwen/Qwen3-VL-30B-A3B-Instruct \
  --train-file data/example_train.jsonl \
  --output-dir outputs/qwen3vl_qlora_l40s \
  --num-train-epochs 1 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 1e-4 \
  --max-length 2048 \
  --max-pixels 1048576
```

## Practical caveats

- A plain BF16 LoRA run on this model is likely too large for one `L40S 46GB`.
- QLoRA is the realistic path on this machine.
- Vision-language training memory depends heavily on image size and number of image tokens.
- For the first run, keep images small and the dataset tiny until load and loss are stable.
