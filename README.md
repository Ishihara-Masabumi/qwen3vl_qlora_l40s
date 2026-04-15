# Qwen3-VL QLoRA on L40S 46GB

This directory contains a practical single-GPU starter kit for fine-tuning `Qwen/Qwen3-VL-8B-Instruct` with QLoRA on one `NVIDIA L40S 46GB`.

What is included:

- `setup_env.sh`: environment setup script for this machine
- `requirements.txt`: Python dependencies
- `train_qlora.py`: single-GPU QLoRA training script
- `smoke_test_inference.py`: minimal load-and-generate test
- `prepare_docvqa.py`: export DocVQA into local JSONL + image files
- `evaluate_docvqa.py`: DocVQA evaluation with ANLS
- `prepare_chartqa.py`: export ChartQA into local JSONL + image files
- `evaluate_chartqa.py`: ChartQA evaluation with relaxed accuracy
- `prepare_pubtables.py`: export PubTables into local JSONL + image files
- `evaluate_pubtables.py`: PubTables evaluation with HTML similarity and exact match
- `run_train.sh`: example training command
- `run_smoke_test.sh`: example smoke test command
- `run_docvqa_prepare.sh`: prepare a small DocVQA training subset
- `run_docvqa_baseline_eval.sh`: baseline DocVQA evaluation
- `run_docvqa_train.sh`: DocVQA fine-tuning example
- `run_docvqa_post_eval.sh`: post-fine-tuning DocVQA evaluation
- `run_docvqa_prepare_full.sh`: prepare the full streamed DocVQA training split
- `run_docvqa_train_full.sh`: fine-tune on the full prepared DocVQA split
- `run_issue2_detached.sh`: SSH-safe end-to-end DocVQA runner for issue `#2`
- `start_issue2_detached.sh`: launch the detached issue `#2` runner with `nohup`
- `check_issue2_detached.sh`: inspect detached issue `#2` status and recent logs
- `start_issue2_tmux.sh`: launch the issue `#2` runner inside a detached `tmux` session
- `check_issue2_tmux.sh`: inspect the `tmux` session, pane output, and dataset growth
- `run_issue2_train_post.sh`: run only DocVQA training and post-eval sequentially
- `start_issue2_train_post_tmux.sh`: launch the training and post-eval chain in detached `tmux`
- `check_issue2_train_post_tmux.sh`: inspect the training and post-eval `tmux` session and logs
- `start_issue2_train_post_nohup.sh`: launch the training and post-eval chain with `nohup`
- `check_issue2_train_post_nohup.sh`: inspect the `nohup` runner PID and recent logs
- `gradio_app.py`: minimal Gradio app for `Qwen/Qwen3-VL-8B-Instruct`
- `start_gradio_tmux.sh`: launch the Gradio app in detached `tmux`
- `check_gradio_tmux.sh`: inspect the Gradio `tmux` session and logs
- `run_chartqa_prepare.sh`: prepare a small ChartQA training subset
- `run_chartqa_baseline_eval.sh`: baseline ChartQA evaluation
- `run_chartqa_train.sh`: ChartQA fine-tuning example
- `run_chartqa_post_eval.sh`: post-fine-tuning ChartQA evaluation
- `run_pubtables_prepare.sh`: prepare a small PubTables training subset
- `run_pubtables_baseline_eval.sh`: baseline PubTables evaluation
- `run_pubtables_train.sh`: PubTables fine-tuning example
- `run_pubtables_post_eval.sh`: post-fine-tuning PubTables evaluation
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

## DocVQA issue #2 starter flow

The repository now includes a compact end-to-end starter flow for issue `#2`.

```bash
cd /home/ubuntu/qwen3vl_qlora_l40s
conda activate qwen3vl-qlora

bash run_docvqa_baseline_eval.sh
bash run_docvqa_prepare.sh
bash run_docvqa_train.sh
bash run_docvqa_post_eval.sh
```

The default scripts intentionally use a small subset to make issue kickoff practical on one machine:

- validation subset for baseline and post-eval: `32` samples
- training subset: `256` samples

Increase those values after the first end-to-end pass is stable.

## ChartQA issue #3 starter flow

The repository also includes a compact starter flow for issue `#3`.

```bash
cd /home/ubuntu/qwen3vl_qlora_l40s
conda activate qwen3vl-qlora

bash run_chartqa_baseline_eval.sh
bash run_chartqa_prepare.sh
bash run_chartqa_train.sh
bash run_chartqa_post_eval.sh
```

The default scripts intentionally start small:

- baseline and post-eval: `8` samples
- training subset: `64` samples

## PubTables issue #4 starter flow

Issue `#4` uses a compact table reconstruction task: image to restored HTML.

```bash
cd /home/ubuntu/qwen3vl_qlora_l40s
conda activate qwen3vl-qlora

bash run_pubtables_baseline_eval.sh
bash run_pubtables_prepare.sh
bash run_pubtables_train.sh
bash run_pubtables_post_eval.sh
```

The default scripts intentionally start small:

- baseline and post-eval: `4` samples
- training subset: `64` samples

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
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --prompt "Reply with exactly: OK"
```

Training:

```bash
python train_qlora.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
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
