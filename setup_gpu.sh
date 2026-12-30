#!/bin/bash
# Builds one environment with the organisers' library versions, separate from the packages of Kaggle or Colab.
# Usage: bash setup_gpu.sh /kaggle/tmp/env
set -euo pipefail
ENV=${1:-/kaggle/tmp/env}
# Colab sets UV_SYSTEM_PYTHON and other UV_ options, which send packages to its own Python instead of $ENV.
for v in $(compgen -e | grep '^UV_' || true); do unset "$v"; done
unset PYTHONPATH
CHECK="import torch, vllm; assert torch.cuda.is_available(), 'no GPU'; print('torch', torch.__version__, 'vllm', vllm.__version__, torch.cuda.device_count(), 'GPU(s)', torch.cuda.get_device_name(0))"
if [ -x "$ENV/bin/python" ] && "$ENV/bin/python" -c "$CHECK" 2>/dev/null; then echo "environment already set up"; exit 0; fi
pip install -q uv
uv venv -q --clear --python 3.12 "$ENV"
CUDA=$(nvidia-smi | sed -n 's/.*CUDA[A-Za-z ]*Version: *\([0-9]*\)\..*/\1/p' | head -1)
echo "driver supports CUDA ${CUDA:-unknown}"
if [ "${CUDA:-0}" -ge 13 ]; then
  uv pip install -q --python "$ENV/bin/python" vllm==0.32.0 transformers==5.19.0 peft==0.22.0 accelerate
else  # older driver: vLLM 0.32.0 is the last release with CUDA 12.9 builds
  uv pip install -q --python "$ENV/bin/python" vllm==0.32.0 transformers==5.19.0 peft==0.22.0 accelerate \
    --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 --torch-backend=cu129
fi
"$ENV/bin/python" -c "$CHECK"
