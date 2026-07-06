#!/usr/bin/env bash
# Create the GPU training environment (.venv-train) with version pins that
# Unsloth 2026.6.x actually supports. Order matters:
# PyPI's current trl (1.x) and transformers (5.x) BREAK unsloth — the pins
# below mirror Unsloth's official notebooks (verified 2026-07).
set -euo pipefail
cd "$(dirname "$0")/.."

VENV=.venv-train
FREE_GB=$(df --output=avail -BG . | tail -1 | tr -dc '0-9')
if [ "${FREE_GB}" -lt 12 ]; then
  echo "WARNING: only ${FREE_GB}GB free disk. torch+vllm+unsloth need ~10GB." >&2
  echo "         Set SKIP_VLLM=1 to save ~3GB (GRPO will use --no-vllm)." >&2
fi

if [ ! -d "$VENV" ]; then
  python3 -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install --upgrade pip

pip install unsloth
if [ "${SKIP_VLLM:-0}" != "1" ]; then
  pip install vllm==0.15.1
fi
# Pin AFTER unsloth so its resolver can't drag in unsupported majors.
pip install "transformers==4.56.2"
pip install --no-deps "trl==0.22.2"
# regexforge package + CPU deps (exrex, greenery, regex)
pip install -e .

python - <<'EOF'
import transformers, trl
print(f"transformers {transformers.__version__}, trl {trl.__version__}")
import unsloth  # noqa: F401  (verifies import works; prints its banner)
EOF
echo "training env ready: source $VENV/bin/activate"
