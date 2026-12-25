#!/usr/bin/env bash
# Run from the extracted verl source directory on each AMLT node.
set -euo pipefail
mkdir -p tools
if [[ ! -x tools/uv ]]; then
  curl -fsSL --retry 8 --retry-all-errors https://astral.sh/uv/install.sh -o tools/install-uv.sh
  UV_INSTALL_DIR="$PWD/tools" UV_NO_MODIFY_PATH=1 bash tools/install-uv.sh
fi
export PATH="$PWD/tools:$PATH"
uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate
export PATH="$PWD/tools:$PWD/.venv/bin:$PATH"
if [[ "${RUNTIME_PROFILE:-default}" == "qwen4" ]]; then
  printf '%s\n' 'numpy>=2.0.0,<2.4' 'setuptools==84.2.1' 'transformers==5.27.0' 'huggingface-hub>=2.4.0,<3.0' > dependency-overrides.txt
  uv pip install --python .venv/bin/python --override dependency-overrides.txt \
   'torch==2.14.0' 'ray[default]==2.60.0' 'transformers==5.27.0' \
   'TransferQueue==0.1.11' 'tensordict==0.10.0' 'torchdata==0.11.0' \
   'peft==0.19.1' 'accelerate>=1.12.0' 'datasets>=5.0.0' 'wandb==0.31.0' \
   'numpy>=2.0.0,<2.4' 'setuptools==84.2.1' 'ml_dtypes==0.6.0' \
   hydra-core codetiming dill 'pandas==3.0.5' 'pyarrow==25.0.0' pybind11 pylatexenc packaging tensorboard \
   latex2sympy2_extended math-verify pytest pytest-asyncio pynvml 'cupy-cuda13x==14.0.1' \
   'flash-linear-attention==0.6.1'
  # Install latest vLLM nightly wheel (supports Qwen4MoeForConditionalGeneration) with transformers==5.27.0 override
  uv pip install --python .venv/bin/python --override dependency-overrides.txt \
   --extra-index-url https://wheels.vllm.ai/nightly \
   --index-strategy unsafe-best-match --prerelease=allow \
   'vllm>=0.35.0rc1.dev0'
  uv pip install --python .venv/bin/python --no-deps \
   'https://github.com/verl-project/verl-wheelhouse/releases/download/flash-attention-v2.8.3-py3.12-torch2.14.0-cu130/flash_attn-2.8.3%2Bcute.split.d51a4a1-cp312-cp312-linux_x86_64.whl'
else
  printf '%s\n' 'numpy>=2.0.0,<2.4' 'setuptools==84.2.1' > dependency-overrides.txt
  uv pip install --python .venv/bin/python --override dependency-overrides.txt \
   'torch==2.11.0' 'vllm==0.24.0' 'ray[default]==2.60.0' 'transformers==5.10.4' \
   'TransferQueue==0.1.11' 'tensordict==0.10.0' 'torchdata==0.11.0' \
   'peft==0.19.1' 'accelerate==1.12.0' 'datasets==5.0.0' 'wandb==0.31.0' \
   'liger-kernel==0.8.1' 'flash-linear-attention==0.6.1' 'numpy>=2.0.0,<2.4' 'setuptools==84.2.1' 'ml_dtypes==0.6.0' \
   hydra-core codetiming dill 'pandas==3.0.5' 'pyarrow==25.0.0' pybind11 pylatexenc packaging tensorboard \
   latex2sympy2_extended math-verify pytest pytest-asyncio pynvml 'cupy-cuda13x==14.0.1'
  uv pip install --python .venv/bin/python --no-deps \
   'https://github.com/verl-project/verl-wheelhouse/releases/download/flash-attention-v2.8.3-py3.12-torch2.11.0/flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl#sha256=578253f946f93be01b31c89f02d6ab8d7d9d52c3d6130e9fef4ade1d8b750b4c'
fi
uv pip install --python .venv/bin/python --no-deps -e .
if [[ "${TASK:-dapo}" == agentic-async ]]; then
  uv pip install --python .venv/bin/python --override dependency-overrides.txt \
    'alfworld>=0.4.0' 'thefuzz>=0.20.0'
fi
if [[ ! -x tools/azcopy ]]; then
 curl -fsSL --retry 8 --retry-all-errors https://aka.ms/downloadazcopy-v10-linux -o tools/azcopy.tar.gz
 tar -xzf tools/azcopy.tar.gz -C tools
 for binary in tools/azcopy_linux_amd64_*/azcopy; do install -m 755 "$binary" tools/azcopy; done
fi
