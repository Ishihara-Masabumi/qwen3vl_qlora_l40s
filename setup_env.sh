#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-qwen3vl-qlora}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda was not found in PATH."
  echo "If Miniforge is installed here, run:"
  echo "  source /home/ubuntu/miniforge3/etc/profile.d/conda.sh"
  exit 1
fi

eval "$(conda shell.bash hook)"

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda create -y -n "${ENV_NAME}" python="${PYTHON_VERSION}"
fi

conda activate "${ENV_NAME}"

python -m pip install --upgrade pip setuptools wheel

# Install CUDA-enabled PyTorch wheels.
python -m pip install \
  --index-url https://download.pytorch.org/whl/cu124 \
  torch torchvision

python -m pip install -r requirements.txt

# Optional but recommended for lower memory use and better throughput.
if [ -d /home/ubuntu/flash-attention ]; then
  python -m pip install --no-build-isolation /home/ubuntu/flash-attention
else
  echo "Local flash-attention source was not found at /home/ubuntu/flash-attention."
  echo "The scripts will fall back to sdpa if flash-attn is unavailable."
fi

echo
echo "Environment ready."
echo "Activate with:"
echo "  conda activate ${ENV_NAME}"
