#!/usr/bin/env bash
# Create .venv with CUDA PyTorch for the RTX 5070 (Blackwell, sm_120) and the project requirements.
# Usage: bash scripts/setup_env.sh            (re-running is safe)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3.12}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}

if [ ! -x .venv/bin/python ]; then
  if $PY -m venv .venv 2>/dev/null; then :; else
    # Ubuntu without python3-venv/ensurepip: create without pip, then bootstrap pip from PyPA.
    $PY -m venv --without-pip .venv
    curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
    .venv/bin/python /tmp/get-pip.py
  fi
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch torchvision --index-url "$TORCH_INDEX"
.venv/bin/python -m pip install -r requirements.txt

# torch.compile needs a C compiler and Python headers. Without root (no gcc / python3-dev), build a
# user-space toolchain: zig's clang-based cc from PyPI + headers unpacked from Ubuntu's libpython3.12-dev.
if ! command -v gcc >/dev/null && ! command -v cc >/dev/null && [ ! -x .toolchain/bin/cc ]; then
  TC=$PWD/.toolchain
  mkdir -p "$TC/debs" "$TC/bin"
  (cd "$TC/debs" && apt-get download libpython3.12-dev && for d in *.deb; do dpkg-deb -x "$d" ..; done)
  .venv/bin/python -m pip install ziglang
  cat > "$TC/bin/cc" <<CC
#!/bin/sh
exec $PWD/.venv/bin/python -m ziglang cc -w -I$TC/usr/include -I$TC/usr/include/python3.12 -I$TC/usr/include/x86_64-linux-gnu/python3.12 "\$@"
CC
  chmod +x "$TC/bin/cc"
  echo "Built user-space C toolchain in $TC (src/training/common.py points CC at it)."
fi
.venv/bin/python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA not available"
cap = torch.cuda.get_device_capability(0)
print(f"torch {torch.__version__} | CUDA {torch.version.cuda} | {torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]}")
assert f"sm_{cap[0]}{cap[1]}" in torch.cuda.get_arch_list(), "this torch build lacks kernels for the GPU"
x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
print("BF16 matmul OK:", float((x @ x).float().abs().mean()) > 0)
PY
echo "Environment ready: source .venv/bin/activate"
