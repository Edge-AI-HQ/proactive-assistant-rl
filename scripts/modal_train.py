"""Run an experiment on Modal: one container with 2 x H100 (exp1 §6.2).

GPU 0 serves the policy LoRA and the frozen base with vLLM (scripts/serve_vllm.sh); GPU 1 runs the trainer
(<exp>.run with <exp>/configs/cloud.yaml). Model weights are cached in the `hf-cache` volume, run outputs
go to the `pinrl-runs` volume. Only the API keys the run needs are sent, not the whole .env.

    set -a && source .env && set +a      # MODAL_TOKEN_*, DEEPSEEK_API_KEY, OPENROUTER_API_KEY
    modal run scripts/modal_train.py --args "--group combined --seed 0"
    modal run scripts/modal_train.py --args "--group combined --seed 0 --set steps=2 --set batch_size=4"
    modal run scripts/modal_train.py --exp exp2_proactive --args "steps=2 batch_size=4"
    modal volume get pinrl-runs exp1 runs/modal       # download the run directories
"""

from __future__ import annotations

import os
import shlex
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
REMOTE = "/root/repo"
KEYS = ("DEEPSEEK_API_KEY", "OPENROUTER_API_KEY")

image = (
    # the devel image ships a C compiler, which Triton needs to JIT the Gated DeltaNet kernels
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm>=0.34", "peft>=0.15", "pyyaml>=6")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_dir(
        REPO,
        REMOTE,
        ignore=[
            ".git",
            ".env",
            ".env.*",
            "runs",
            "docs",
            ".claude",
            "**/__pycache__",
            ".pytest_cache",
            ".ruff_cache",
        ],
    )
)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("pinrl-runs", create_if_missing=True)
keys = modal.Secret.from_dict({k: os.environ[k] for k in KEYS} if modal.is_local() else {})

app = modal.App("pinrl", image=image)


@app.function(
    gpu="H100:2",
    timeout=6 * 3600,
    volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs},
    secrets=[keys],
)
def train(args: str, exp: str) -> None:
    os.chdir(REMOTE)
    server = subprocess.Popen(["bash", "scripts/serve_vllm.sh"])  # pins itself to GPU 0
    try:
        wait_until_ready(server)
        cmd = ["python", "-m", f"{exp}.run", f"{exp}/configs/cloud.yaml", *shlex.split(args)]
        subprocess.run(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"}, check=True)
    finally:
        server.terminate()
        runs.commit()
        hf_cache.commit()


def wait_until_ready(server: subprocess.Popen, timeout: float = 1800) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM server exited with code {server.returncode}")
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=5)
            return
        except OSError:
            time.sleep(5)
    raise TimeoutError("vLLM server did not become ready")


@app.local_entrypoint()
def main(args: str = "", exp: str = "exp1_preference") -> None:
    train.remote(args, exp)
