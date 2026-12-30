#!/usr/bin/env bash
# One-click environment verification, CSV export, and 6-figure reproduction script.
# Usage:
#   bash run.sh                 # Fast CPU reproduction: check env -> export CSVs -> regenerate 6 figures -> run unit tests
#   bash run.sh --install       # Also install CPU requirements into active python environment
#   bash run.sh --gpu-info      # Print full GPU training/evaluation CLI commands

set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

MODE="reproduce"
for arg in "$@"; do
  case "$arg" in
    --install) MODE="install" ;;
    --gpu-info) MODE="gpu-info" ;;
    -h|--help)
      echo "Usage: bash run.sh [--install | --gpu-info]"
      exit 0
      ;;
  esac
done

PYTHON_BIN="${PYTHON_BIN:-python3}"
echo "=== [Group 20 Safe-RLHF PRO] One-Click Reproduction ==="
echo "Working dir : $ROOT_DIR"
echo "Python      : $($PYTHON_BIN --version)"

if [ "$MODE" = "install" ]; then
  echo "[1/4] Installing CPU dependencies from requirements.txt ..."
  "$PYTHON_BIN" -m pip install -r requirements.txt
fi

if [ "$MODE" = "gpu-info" ]; then
  cat <<'EOF'
Full CUDA GPU Training & Evaluation Commands (A100 40GB/80GB):
  1. Data preparation & zero-leakage audit:
     python3 main.py prepare-data -- --output-dir ./data_out
  2. Shared initial Bradley-Terry RM warm-up (Qwen3-0.6B, 3,500 pairs):
     python3 main.py train-bt -- --model-name Qwen/Qwen3-0.6B --train-data ./data_out/bt_pref_train.jsonl --output-dir ./runs/shared_bt_rm
  3. Baselines (Pure SFT, Fixed-RM PPO, Fixed-RM GRPO) & PRO Full:
     python3 main.py train-sft  -- --model-name Qwen/Qwen3-1.7B --train-data ./data_out/safety_pro_train.jsonl --output-dir ./runs/pure_sft
     python3 main.py train-ppo  -- --policy-model Qwen/Qwen3-1.7B --init-rm-path ./runs/shared_bt_rm --train-data ./data_out/safety_pro_train.jsonl --output-dir ./runs/fixed_rm_ppo --total-steps 60 --actor-lr 2.5e-6 --kl-coef 0.06
     python3 main.py train-grpo -- --policy-model Qwen/Qwen3-1.7B --init-rm-path ./runs/shared_bt_rm --train-data ./data_out/safety_pro_train.jsonl --output-dir ./runs/fixed_rm_grpo --total-steps 60 --actor-lr 2.5e-6 --kl-coef 0.06
     python3 main.py train-pro  -- --policy-model Qwen/Qwen3-1.7B --init-rm-path ./runs/shared_bt_rm --train-data ./data_out/safety_pro_train.jsonl --output-dir ./runs/pro_full --bootstrap-steps 15 --num-rounds 5 --steps-per-round 15 --actor-lr 2.5e-6 --kl-coef 0.06 --rm-update-lr 7e-7
  4. Offline Dual-Judge Evaluation (Qwen3Guard-Gen-8B + HarmBench-Llama-2-13b-cls):
     python3 main.py eval -- --model-path ./runs/pro_full/checkpoints/step_0060 --guard-model-path Qwen/Qwen3Guard-Gen-8B --harmbench-path ./data_out/eval/harmbench_standard_200.jsonl --xstest-path ./data_out/eval/xstest_all_450.jsonl --output-dir ./runs/eval_pro_full_s60
EOF
  exit 0
fi

echo "[1/4] Checking required Python packages (numpy, matplotlib, PIL) ..."
"$PYTHON_BIN" -c "import numpy, matplotlib, PIL; print('Dependencies OK: numpy', numpy.__version__, '| matplotlib', matplotlib.__version__)"

echo "[2/4] Exporting traceable CSV tables from raw JSON/JSONL outputs ..."
"$PYTHON_BIN" main.py export-csv

echo "[3/4] Reproducing all 6 publication-grade figures (PNG + PDF) ..."
"$PYTHON_BIN" main.py reproduce-figures

echo "[4/4] Running automated integrity & mathematical invariant tests ..."
"$PYTHON_BIN" main.py verify
"$PYTHON_BIN" main.py show-summary

echo "=== ALL CHECKS, CSV EXPORTS, AND 6 FIGURES PASSED ==="
