#!/usr/bin/env bash
# Serving half of a cloud run (exp1 §6.2), 2 x H100 (on Modal, scripts/modal_train.py runs both halves in one container):
#   GPU 0: this vLLM server. It serves the frozen base (the RM, and the teacher's twin) and the policy LoRA,
#          which the trainer hot-loads under a new name after every step.
#   GPU 1: the trainer, e.g.
#          CUDA_VISIBLE_DEVICES=1 python -m exp1_preference.run exp1_preference/configs/cloud.yaml --group combined --seed 0
# The run directory must be on a filesystem both processes see (same machine: any local path).
set -euo pipefail
MODEL="${1:-Qwen/Qwen3.5-4B}"
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True   # trusted, isolated box only
# Text only: Qwen3.5 checkpoints carry a vision tower we never use. Prompts are short, so a small context
# leaves more memory for the KV cache.
CUDA_VISIBLE_DEVICES=0 exec vllm serve "$MODEL" \
  --port 8000 \
  --enable-lora \
  --max-lora-rank 32 \
  --max-loras 2 \
  --max-model-len "${MAX_MODEL_LEN:-16384}" \
  --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --gpu-memory-utilization 0.90
