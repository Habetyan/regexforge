#!/usr/bin/env bash
# Full GPU pipeline: env setup -> data build -> SFT -> GRPO -> eval.
# Run when the GPU is free (needs ~6GB VRAM headroom):
#   nohup bash scripts/run_gpu_pipeline.sh > /dev/null 2>&1 &
#   tail -f logs/pipeline-*.log
#
# Env knobs:
#   SKIP_VLLM=1     install/train without vLLM (GRPO uses Unsloth inference)
#   SFT_ARGS / GRPO_ARGS   extra flags forwarded to the trainers
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p logs
LOG="logs/pipeline-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee "$LOG") 2>&1
echo "=== RegexForge GPU pipeline, log: $LOG ==="

# --- preflight: enough free VRAM? -----------------------------------------
# Failure-tolerant substitution + numeric validation: under `set -euo
# pipefail` a missing/erroring nvidia-smi would otherwise kill the script at
# the assignment, and its "No devices were found" goes to STDOUT, so a
# non-numeric value must also route to the ABORT branch.
FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n1 || true)
[[ "$FREE_MIB" =~ ^[0-9]+$ ]] || FREE_MIB=0
if [ "$FREE_MIB" -lt 6000 ]; then
  echo "ABORT: only ${FREE_MIB} MiB VRAM free (or nvidia-smi unavailable); need >= 6000 MiB." >&2
  echo "       Something else is using the GPU — rerun when it's free." >&2
  exit 1
fi

# --- environment -----------------------------------------------------------
if [ ! -f .venv-train/bin/activate ]; then
  bash scripts/setup_train_env.sh
fi
source .venv-train/bin/activate

# --- data ------------------------------------------------------------------
if [ ! -f data/processed/train.jsonl ]; then
  python -m regexforge.data --data-dir data
fi

# --- stage 1: SFT warm-start (~1-2h) ---------------------------------------
if [ ! -f outputs/sft/final/adapter_config.json ]; then
  echo "=== SFT ==="
  python -m regexforge.train_sft --data-dir data --output-dir outputs/sft ${SFT_ARGS:-}
else
  echo "=== SFT adapter exists, skipping ==="
fi

# --- stage 2: GRPO (~overnight) ---------------------------------------------
if [ ! -d outputs/grpo/final ]; then
  echo "=== GRPO ==="
  GRPO_FLAGS="${GRPO_ARGS:-}"
  if [ "${SKIP_VLLM:-0}" = "1" ]; then GRPO_FLAGS="$GRPO_FLAGS --no-vllm"; fi
  python -m regexforge.train_grpo --data-dir data --output-dir outputs/grpo $GRPO_FLAGS
else
  echo "=== GRPO adapter exists, skipping ==="
fi

# --- stage 3: evaluation ----------------------------------------------------
echo "=== Evaluation ==="
python -m regexforge.evaluate --checkpoint unsloth/Qwen2.5-Coder-1.5B-Instruct --name base --split test
python -m regexforge.evaluate --checkpoint outputs/sft/final  --name sft  --split test
python -m regexforge.evaluate --checkpoint outputs/grpo/final --name grpo --split test
python -m regexforge.evaluate --checkpoint unsloth/Qwen2.5-Coder-1.5B-Instruct --name base --split ood
python -m regexforge.evaluate --checkpoint outputs/grpo/final --name grpo --split ood

echo "=== DONE — results/summary.md ==="
cat results/summary.md
