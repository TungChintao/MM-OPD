# Installation

Use a fresh CPython 3.12 environment on Linux x86_64. The training scripts
target NVIDIA GPUs and a driver compatible with CUDA 12.8. Run all commands
from the repository root.

## Create the environment

The Conda environment supplies Python, pip, and the CUDA 12.8 compiler and
headers for kernels built at runtime.

```bash
conda create -n mm-opd --override-channels -c conda-forge \
  python=3.12 pip cuda-version=12.8 cuda-nvcc cuda-cudart-dev cuda-cccl
conda activate mm-opd
```

If you already use conda-forge, `conda env create -f environment.yaml`
defines the same environment. Activate it with `conda activate mm-opd`.

On a machine with the CUDA 12.8 toolkit and a C++ compiler already on `PATH`,
you can use a virtual environment instead.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

## Install the training packages

Install the pinned packages, bundled [verl](verl/README.md), and MM-OPD in
one transaction so pip checks their dependencies together.

```bash
python -m pip install -r requirements.txt -e ./verl -e .
python -m pip check
```

[requirements.txt](requirements.txt) selects PyTorch 2.10.0 with CUDA 12.8,
vLLM 0.19.1, and Transformers 5.5.1. PyTorch, TorchVision, TorchAudio,
FlashAttention, and causal-conv1d use prebuilt wheels with SHA-256 checksums.
The installer needs access to PyPI, the PyTorch wheel host, and GitHub Releases.

The original training environment paired vLLM 0.18.0 with Transformers 5.5.0. That version
of vLLM declares a Transformers version below 5. The installation above uses
a compatible pair that retains Qwen3.5 support and the same PyTorch build.

## Verify the environment

Check that Python can load the CUDA extensions and the bundled training code.

```bash
python - <<'PY'
import torch
import causal_conv1d
import flash_attn
import transformers
import vllm
import verl
import mm_opd
from transformers import Qwen3_5ForConditionalGeneration
from verl.workers.rollout.vllm_rollout import vllm_async_server

print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
print("Transformers", transformers.__version__, "vLLM", vllm.__version__)
print("verl", verl.__file__)
print("MM-OPD", mm_opd.__file__)
print("Visible GPUs", torch.cuda.device_count())
PY
```

The two module paths should point to this checkout. Inspect the Hydra
configurations before downloading a model or starting a distributed job.

```bash
bash scripts/run-qwen35-4b-mm-opd.sh --cfg job
bash scripts/run-qwen35-9b-mm-opd.sh --cfg job
```

Continue with [training](README.md#training) or see the
[script reference](scripts/README.md) for overrides and checkpoint export.
