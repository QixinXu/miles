# ProgramBench / ProgramLab Recursive RIME (`examples/programbench`)

Recursive RIME (ACT–WRITE memory continual learning) + `abs_gain` RL training on **ProgramLab** (1,261 tasks) and **ProgramBench** (200 held-out tasks) under **Protocol B** (per-attempt scalar hidden-test pass rate + `carry best_workspace`).

This document is written as a **self-contained, environment-agnostic runbook** so an engineer or coding agent (Claude Code, Codex, Antigravity, etc.) can read it alongside the code, verify every prerequisite, and launch any of the four training experiments without guessing cluster-specific paths or hidden flags.

---

## 1. Prerequisites & Environment Setup

### 1.1 Code & Python Dependencies

Run inside a working **Miles** (Megatron-LM + SGLang + Ray) Python environment on a GPU machine (default config: 8× 80 GB GPUs with `CODEBASE_NGPU=8 CODEBASE_TP=2`; adjust `CODEBASE_NGPU` / `CODEBASE_TP` to match your machine).

```bash
git clone -b programbench-rime https://github.com/QixinXu/miles.git
cd miles

pip install programbench==1.2.4
```

> **Miles container (`miles_dev.sif`) dependency note:** Installing `programbench==1.2.4` with full dependencies upgrades `huggingface-hub` to `2.8+`, which conflicts with `transformers 5.6` (`huggingface-hub<2.0`) inside `miles_dev.sif`. Inside a Miles container, install into a target directory with `--no-deps` and append it to `PYTHONPATH`:
> ```bash
> pip install --no-deps --target /scratch/$USER/pb_pydeps \
>   programbench==1.2.4 junitparser==5.0.3 typer==0.30.1 shellingham==1.5.4 annotated-doc==0.0.7
> export PYTHONPATH="/scratch/$USER/pb_pydeps:${PYTHONPATH:-}"
> ```

**Verify (no GPU or Docker required):**
```bash
pytest examples/programbench/tests -q
```

### 1.2 Docker Setup

Each ACT attempt runs inside an isolated offline container (`docker run --network none`), and each attempt's `submission.tar.gz` is graded by `programbench.eval.eval.Evaluator` inside a fresh container running `./compile.sh` offline + the hidden behavioral `pytest` suite.

Training and evaluation use the **exact same container and evaluator interface** (`pb_env.py` routes each task automatically by `metadata.task.dataset`):
- **Training set (`programlab`)**: GHCR images `ghcr.io/programlab-agent/programlab:<instance_id>` + hidden tests `Program-Lab/ProgramLab-Tests`.
- **Test / Eval set (`programbench`)**: Docker Hub images `programbench/<instance_id_with__1776_>:task_cleanroom_v6` + hidden tests `programbench/ProgramBench-Tests`.

Requirements for the container runtime:
1. A working Docker daemon accessible to the training user without `sudo`, supporting `--network none` and `--cpus`.
2. If Miles itself runs inside a container, mount the host Docker socket (`-v /var/run/docker.sock:/var/run/docker.sock`) and ensure the `docker` CLI is installed inside the Miles container.
3. Sufficient disk space on Docker's storage volume (each task image is ~2–3 GB; images can be pulled on demand by Docker or pre-pulled in advance). Note that Docker Hub enforces anonymous pull rate limits (~100 pulls / 6 h), so consider logging into Docker Hub (`docker login`) or pre-pulling the 50 eval images in `heldout_streams.jsonl`.
4. If your environment uses a non-default Docker CLI wrapper, set `PROGRAMBENCH_DOCKER_EXECUTABLE=<binary>` (defaults to `docker`).

Standard Docker install on Linux (skip if Docker is already installed):
```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
newgrp docker
```

**Verify Docker & GHCR access:**
```bash
docker info >/dev/null
docker run --rm --network none ghcr.io/programlab-agent/programlab:filosottile__mkcert.2a46726 ls -la /workspace
```

#### Rootless Apptainer on HPC Nodes Without Docker (e.g., Babel)

On HPC compute nodes without a Docker daemon (or `/etc/subuid` for rootless podman), use the bundled Apptainer-backed Docker CLI shim [`examples/programbench/pbdocker`](pbdocker):

```bash
export PROGRAMBENCH_DOCKER_EXECUTABLE="$PWD/examples/programbench/pbdocker"
export PBDOCKER_ROOT="/scratch/$USER/pbdocker"   # SIF cache, overlays, commits (needs NVMe /scratch)
export PB_WORK_TMPDIR="/scratch/$USER/pb_tmp"

"$PROGRAMBENCH_DOCKER_EXECUTABLE" info
"$PROGRAMBENCH_DOCKER_EXECUTABLE" pull ghcr.io/programlab-agent/programlab:filosottile__mkcert.2a46726
```

`pbdocker` handles the main HPC Apptainer pitfalls automatically:
- **Isolates host `/scratch` and `/tmp`**: binds a fresh empty directory onto `/scratch` (overriding cluster `apptainer.conf` `bind path = /scratch` so agents cannot touch host scratch files) and a per-container `/scratch`-backed directory onto `/tmp` (avoiding `--containall`'s default 16 MB tmpfs OOM during Rust/Go/C++ compiles).
- **Rootless offline DNS blackhole**: binds a user-writable `resolv.conf` onto `/etc/resolv.conf` so `programbench`'s `block_build_internet_dns` works without root.
- **Fast teardown & CPU capping**: uses `apptainer instance stop -F` (avoids 10s SIGTERM stalls per test branch), maps `--cpus N` to `PYTEST_XDIST_AUTO_NUM_WORKERS=N` / `CARGO_BUILD_JOBS=N` / `GOMAXPROCS=N`, unsets `XDG_RUNTIME_DIR`/`DBUS_SESSION_BUS_ADDRESS`, and sets `PIP_NO_INDEX=1`.

> **Important (no Apptainer-in-Apptainer nesting):** `apptainer instance start` must run on the **host OS** of the compute node, not nested inside another `apptainer exec miles_dev.sif` container. For RL training when Miles runs inside `miles_dev.sif`, start the bundled host-side UNIX socket proxy (`pbdocker_proxy_server.py`) on the compute node host and point `PROGRAMBENCH_DOCKER_EXECUTABLE` inside the container to `pbdocker_proxy_client.py`:
> ```bash
> # On the compute node HOST (outside miles_dev.sif):
> mkdir -p /scratch/$USER/pbdocker_proxy /scratch/$USER/pbdocker /scratch/$USER/pb_tmp /scratch/$USER/tmp
> nohup python3 examples/programbench/pbdocker_proxy_server.py \
>   --socket /scratch/$USER/pbdocker_proxy/pbdocker.sock \
>   --pbdocker "$PWD/examples/programbench/pbdocker" \
>   > /scratch/$USER/pbdocker_proxy/proxy.log 2>&1 < /dev/null &
>
> # Bind /scratch into miles_dev.sif and pass matching temp paths so `pbdocker cp` sees identical paths:
> export PROGRAMBENCH_DOCKER_EXECUTABLE="$PWD/examples/programbench/pbdocker_proxy_client.py"
> export PBDOCKER_PROXY_SOCK="/scratch/$USER/pbdocker_proxy/pbdocker.sock"
> export PBDOCKER_ROOT="/scratch/$USER/pbdocker"
> export PB_WORK_TMPDIR="/scratch/$USER/pb_tmp"
> export TMPDIR="/scratch/$USER/tmp"
> ```
> Make sure host RHEL9 SSL env vars (`SSL_CERT_FILE SSL_CERT_DIR CURL_CA_BUNDLE REQUESTS_CA_BUNDLE`) are `unset` before invoking Apptainer / HuggingFace CLI, and pass `HF_TOKEN` when downloading from HuggingFace to avoid anonymous rate limits.

### 1.2.1 Verified 64K ACT + 25.6K WRITE & Production Scaling Recipe (4B / Qwen3.8-27B)

For full-scale formal training (including **Qwen3.8-27B** as base model), use the following recommended settings:
- **Context & WRITE budget**: `PB_BUDGET=65536` (64K ACT), `PB_WRITE_MAX_TOKENS=25600` (25.6K WRITE, default), `PB_MAX_STEPS=0` (no step cap; budget/submit only).
- **Reasoning effort (Qwen3.8-27B)**: set **`PB_REASONING_EFFORT=medium`** (passed into `apply_chat_template` for both ACT and WRITE).
- **Sampling parameters (`CODEBASE_TRAIN_EXTRA_ARGS` / `ROLLOUT_ARGS`)**: set **`--rollout-top-p 0.95 --rollout-top-k 20`** (also wired as defaults `CODEBASE_TOP_P=0.95`, `CODEBASE_TOP_K=20`, and can be explicitly enforced via `CODEBASE_TRAIN_EXTRA_ARGS="--rollout-top-p 0.95 --rollout-top-k 20"`).
- **Adjusting `CODEBASE_TP` and `CODEBASE_CP` by node / GPU count**:
  - Keep two invariants: **`(total_GPUs) % (TP * CP) == 0`** and **`CODEBASE_MAX_TOK_PER_GPU * CODEBASE_CP >= PB_BUDGET`**.
  - **Qwen3.5-4B on 1× 8×80 GB H100 (verified in `SMOKE=1`)**: `CODEBASE_NGPU=8`, `CODEBASE_TP=2`, `CODEBASE_CP=4`, `CODEBASE_MAX_TOK_PER_GPU=16384`, `CODEBASE_NO_OFFLOAD=1`, `CODEBASE_SGLANG_MEM=0.45`.
  - **Qwen3.8-27B on 1 node or multi-node 8×80 GB**: adjust `CODEBASE_TP` (typically `TP=4` or `TP=8` depending on model size and VRAM), `CODEBASE_CP` (`CP=2` or `CP=4` across available GPUs/nodes so `max_tokens_per_gpu * CP >= 65536`), `--rollout-num-gpus-per-engine` (e.g., `2` or `4` for 27B SGLang serving), and `--actor-num-nodes` / `--rollout-num-gpus` to match your node count.

```bash
# Example: 64K ACT + 25.6K WRITE on 1x 8x80GB H100 (Qwen3.5-4B; for Qwen3.8-27B also set
# CODEBASE_MODEL_SCRIPT, PB_REASONING_EFFORT=medium, and scale TP/CP/nodes accordingly)
PB_BUDGET=65536 PB_WRITE_MAX_TOKENS=25600 PB_MAX_STEPS=0 \
PB_REASONING_EFFORT=medium \
CODEBASE_TRAIN_EXTRA_ARGS="--rollout-top-p 0.95 --rollout-top-k 20" \
CODEBASE_NGPU=8 CODEBASE_TP=2 CODEBASE_CP=4 CODEBASE_MAX_TOK_PER_GPU=16384 \
CODEBASE_NO_OFFLOAD=1 CODEBASE_SGLANG_MEM=0.45 \
bash examples/programbench/train_4b_rime_absgain.sh
```

> **Verified runtime fixes included in this branch:**
> - **Qwen3.5 `AutoProcessor` + string prompts (`miles/utils/data.py`)**: Qwen3.5 models load a multimodal `AutoProcessor` (`processor is not None`), while ProgramBench stream JSONLs store plain string task IDs in `"prompt"`. `Dataset` and `filter_long_prompt` now bypass `process_vision_info` (`multimodal_inputs = None`) for plain `str` prompts instead of raising `AssertionError: prompt must be a list when processor is not None`.
> - **Cold-start Triton autotune OOM guard (`miles/backends/megatron_utils/actor.py`)**: Calls `clear_memory()` right before `actor_train` to flush cached `log_probs` blocks back to the CUDA driver before backward/Triton autotuning.
> - **Ray worker env forwarding (`run_programbench_qwen3.5_4B.sh`)**: Forwards `PBDOCKER_PROXY_SOCK`, `PBDOCKER_ROOT`, `HF_TOKEN`, and `TMPDIR` into `RUNTIME_ENV_JSON`, and makes `CODEBASE_NO_OFFLOAD` overridable in `train_4b_rime_absgain.sh`.

### 1.3 Install ProgramLab Task Definitions & Hidden Tests

`programbench.eval.eval.Evaluator` requires the ProgramLab task definitions (`tasks.tar.gz`) unpacked into `programbench.constants.TASKS_DIR`, and downloads hidden test blobs from `Program-Lab/ProgramLab-Tests` via `huggingface_hub`.

> **Important:** Running upstream `ProgramLab/setup.sh` with no arguments pulls **all 1,261 Docker images** (~3 TB). To install only the task definitions and `instances.jsonl` (fast, <100 MB) and let Docker pull images on demand (or pre-pull only what you want):

```bash
# Choose any directory with space for ProgramLab metadata
export PROGRAMLAB_DIR="<PROGRAMLAB_DIR>"

huggingface-cli download Program-Lab/ProgramLab tasks.tar.gz instances.jsonl \
  --repo-type dataset --local-dir "$PROGRAMLAB_DIR"

TASKS_DIR="$(python3 -c 'import programbench.constants as c; print(c.TASKS_DIR)')"
mkdir -p "$TASKS_DIR"
tar -xzf "$PROGRAMLAB_DIR/tasks.tar.gz" -C "$TASKS_DIR"
```

*(Alternatively, `git clone https://github.com/programlab-agent/ProgramLab && bash ProgramLab/setup.sh '<REGEX>'` installs tasks and pre-pulls matching images.)*

**Verify task definitions are visible to `programbench`:**
```bash
python3 -c '
import programbench.constants as c
from programbench.utils.load_data import load_all_instances
print("TASKS_DIR:", c.TASKS_DIR, "| loaded tasks:", len(load_all_instances()))
'
```
Expected: `loaded tasks: >= 1261`.

### 1.4 Training & Test Stream JSONL (Pre-generated & Checked In)

Both datasets are **already generated and checked into `examples/programbench/data/`**:

- **Train set**: [`examples/programbench/data/train_streams.jsonl`](data/train_streams.jsonl) — **1,093 ProgramLab easy + medium tasks** (205 `easy` + 888 `medium`, 168 `hard` excluded; `dataset="programlab"`, `turns=8`, zero repo overlap with ProgramBench).
- **Test / Eval set**: [`examples/programbench/data/heldout_streams.jsonl`](data/heldout_streams.jsonl) — **fixed 50 ProgramBench tasks** (`dataset="programbench"`, `turns=8`, committed directly to git so every evaluation runs the exact same 50 tasks in deterministic order). Evaluated every **10 training steps** (`CODEBASE_EVAL_INTERVAL=10`, `CODEBASE_N_EVAL_SAMPLES=1` = all 50 fixed test tasks per eval, plus step-0 baseline with `CODEBASE_EVAL_BEFORE_TRAIN=1`).

You do **not** need to regenerate these files unless you want a custom subset. If you do want to regenerate or filter them:

```bash
# Regenerate full ProgramLab training streams
python3 examples/programbench/make_train_data.py \
  --instances "$PROGRAMLAB_DIR/instances.jsonl" \
  --dataset programlab \
  --turns 8 \
  --out examples/programbench/data/train_streams.jsonl

# Build a custom ProgramBench eval file from an ID list (one instance_id per line)
python3 examples/programbench/make_train_data.py \
  --id-list <path/to/heldout_ids.txt> \
  --dataset programbench \
  --split eval \
  --turns 8 \
  --out examples/programbench/data/heldout_streams.jsonl
```

Optional pre-pull of the 50 eval images (and/or training images) so there are no cold-pull delays during rollout:
```bash
# Pre-pull the 50 ProgramBench eval images (Docker Hub)
python3 -c '
import json
from examples.programbench.pb_env import TaskSpec
with open("examples/programbench/data/heldout_streams.jsonl") as f:
    imgs = sorted({TaskSpec.from_dict(json.loads(l)["metadata"]["task"]).image for l in f if l.strip()})
print("\n".join(imgs))
' | xargs -P 4 -I{} docker pull {}
```

### 1.5 Model Checkpoints (HF + Megatron `torch_dist`)

Megatron requires both the HuggingFace model directory (`CODEBASE_HF_CKPT`) and a converted Megatron `torch_dist` directory (`CODEBASE_TORCH_DIST`) for the KL reference model. Both env vars are **required** by `run_programbench_qwen3.5_4B.sh`.

```bash
export CODEBASE_HF_CKPT="<MODEL_DIR>/Qwen3.5-4B"
export CODEBASE_TORCH_DIST="<MODEL_DIR>/Qwen3.5-4B_torch_dist"

huggingface-cli download Qwen/Qwen3.5-4B --local-dir "$CODEBASE_HF_CKPT"

source scripts/models/qwen3.5-4B.sh
PYTHONPATH=/root/Megatron-LM python3 tools/convert_hf_to_torch_dist.py \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "$CODEBASE_HF_CKPT" \
  --save "$CODEBASE_TORCH_DIST"
```

**Verify checkpoints:**
```bash
test -f "$CODEBASE_HF_CKPT/config.json" && test -f "$CODEBASE_TORCH_DIST/latest_checkpointed_iteration.txt" && echo "CKPT OK"
```

### 1.6 API Keys

- **Exploration Judge** (required only when `CODEBASE_ACT_EXPLORE_BETA > 0`):
  Set `PB_JUDGE_API_KEY` (or `OPENAI_API_KEY`). Default model is `gpt-5.1` with `PB_JUDGE_REASONING_EFFORT=none` (`PB_JUDGE_API_BASE` defaults to `https://api.openai.com/v1`).
- **W&B** (optional):
  Set `CODEBASE_USE_WANDB=1`, `WANDB_API_KEY`, and optionally `WANDB_PROJECT` / `WANDB_GROUP`.
- `train_4b_rime_absgain.sh` automatically sources `<miles_repo>/.env` if present.

---

## 2. Launching & Smoke Test

All runs use the single entry point [`examples/programbench/train_4b_rime_absgain.sh`](train_4b_rime_absgain.sh), which invokes [`examples/programbench/run_programbench_qwen3.5_4B.sh`](run_programbench_qwen3.5_4B.sh).

### 2.1 End-to-End Smoke Test (Run This First)

`SMOKE=1` runs 2 rollouts with `PB_TURNS=2`, `PB_MAX_STEPS=10`, batch size 1×4, no W&B, and no checkpoint saves to verify SGLang, Docker, Evaluator, WRITE, Judge, and Megatron end-to-end:

```bash
SMOKE=1 \
CODEBASE_HF_CKPT="<MODEL_DIR>/Qwen3.5-4B" \
CODEBASE_TORCH_DIST="<MODEL_DIR>/Qwen3.5-4B_torch_dist" \
CODEBASE_PROMPT_DATA="examples/programbench/data/train_streams.jsonl" \
PB_JUDGE_API_KEY="<OPENAI_API_KEY>" \
bash examples/programbench/train_4b_rime_absgain.sh
```

*(To smoke-test without a judge API key, add `CODEBASE_ACT_EXPLORE_BETA=0`.)*

Verify in stdout:
- Startup banner: `=== PROGRAMBENCH RIME RUN=... act_only=... beta=... mode=abs_gain ... docker=... ===`
- Per-turn progress: `[pb_progress] ... compile=0/1 pass=X/Y best=...`
- Advantage & filter logs: `[programbench_advantage] ...` and `[pb_filter] ...`
- Trajectories written under `${CODEBASE_TRAJ_DIR}/rollout_<id>/`.

### 2.2 Checkpoints & Resuming

- Checkpoints save to `CODEBASE_SAVE_DIR` (default: `examples/programbench/runs/${CODEBASE_RUN_ID}/ckpt`) every `CODEBASE_SAVE_INTERVAL` rollouts (default `4`), with HF exports under `.../hf/iter_{rollout_id}`.
- Online evaluation runs on the 50 ProgramBench tasks (`heldout_streams.jsonl`) every **10 training steps** (`CODEBASE_EVAL_INTERVAL=10`, `CODEBASE_N_EVAL_SAMPLES=1`, step-0 baseline enabled via `CODEBASE_EVAL_BEFORE_TRAIN=1`).
- To resume an interrupted run, re-run with the **exact same `CODEBASE_RUN_ID` and `CODEBASE_SAVE_DIR`**. Miles auto-resumes from the latest saved iteration (do not pass `--start-rollout-id` manually).

---

## 3. Four Training Experiments

All four experiments run the **identical rollout loop** (WRITE still executes after every attempt so the carry-forward memory is updated and injected into subsequent attempts). Both **Co-Train** and **Act Only** have the exploration reward enabled by default (`CODEBASE_ACT_EXPLORE_BETA=0.3`); set `CODEBASE_ACT_EXPLORE_BETA=0` for the "without Exploration Reward" ablations.

| Experiment | `PB_TRAIN_ACT_ONLY` | `CODEBASE_ACT_EXPLORE_BETA` | ACT Task Grad (`abs_gain`) | ACT Explore Shaping (`beta * judge`) | WRITE Grad (`gated_windowed` GRPO) | Judge API Key Needed? |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **1. Co-Train** | `0` (default) | `0.3` (default) | Yes | Yes | Yes | Yes |
| **2. Act Only** | `1` | `0.3` (default) | Yes | Yes | No | Yes |
| **3. Act Only without Exploration Reward** | `1` | `0` | Yes | No | No | No |
| **4. Co-Train without Exploration Reward** | `0` (default) | `0` | Yes | No | Yes | No |

*(`CODEBASE_TRAIN_ACT_ONLY=1` is accepted as an alias for `PB_TRAIN_ACT_ONLY=1`. All four commands train on `examples/programbench/data/train_streams.jsonl` (1,093 ProgramLab easy+medium tasks) and evaluate every 10 steps on `examples/programbench/data/heldout_streams.jsonl` (50 ProgramBench tasks, 1 sample/task, including a step-0 baseline).)*

### 3.1 Co-Train (Default: with Exploration Reward)

Trains both ACT (`abs_gain` + exploration reward shaping) and WRITE (`gated_windowed` improvement reward over `level_seq`):

```bash
CODEBASE_RUN_ID="pb-4b-cotrain" \
PB_TRAIN_ACT_ONLY=0 \
CODEBASE_ACT_EXPLORE_BETA=0.3 \
PB_JUDGE_API_KEY="<OPENAI_API_KEY>" \
CODEBASE_HF_CKPT="<MODEL_DIR>/Qwen3.5-4B" \
CODEBASE_TORCH_DIST="<MODEL_DIR>/Qwen3.5-4B_torch_dist" \
CODEBASE_SAVE_DIR="<RUN_DIR>/pb-4b-cotrain/ckpt" \
CODEBASE_TRAJ_DIR="<RUN_DIR>/pb-4b-cotrain/traj" \
CODEBASE_PROMPT_DATA="examples/programbench/data/train_streams.jsonl" \
CODEBASE_EVAL_PROMPT_DATA="examples/programbench/data/heldout_streams.jsonl" \
CODEBASE_EVAL_INTERVAL=10 \
CODEBASE_N_EVAL_SAMPLES=1 \
CODEBASE_EVAL_BEFORE_TRAIN=1 \
CODEBASE_USE_WANDB=1 \
bash examples/programbench/train_4b_rime_absgain.sh
```

### 3.2 Act Only (Default: with Exploration Reward)

WRITE still runs during rollout to produce updated memories $M_k$, and the LLM judge scores each delta $M_{k-1} \to M_k$ to add `+ beta * norm(explore_score)` to ACT advantages, **while WRITE samples themselves are excluded from the training batch**:

```bash
CODEBASE_RUN_ID="pb-4b-actonly" \
PB_TRAIN_ACT_ONLY=1 \
CODEBASE_ACT_EXPLORE_BETA=0.3 \
PB_JUDGE_API_KEY="<OPENAI_API_KEY>" \
CODEBASE_HF_CKPT="<MODEL_DIR>/Qwen3.5-4B" \
CODEBASE_TORCH_DIST="<MODEL_DIR>/Qwen3.5-4B_torch_dist" \
CODEBASE_SAVE_DIR="<RUN_DIR>/pb-4b-actonly/ckpt" \
CODEBASE_TRAJ_DIR="<RUN_DIR>/pb-4b-actonly/traj" \
CODEBASE_PROMPT_DATA="examples/programbench/data/train_streams.jsonl" \
CODEBASE_EVAL_PROMPT_DATA="examples/programbench/data/heldout_streams.jsonl" \
CODEBASE_EVAL_INTERVAL=10 \
CODEBASE_N_EVAL_SAMPLES=1 \
CODEBASE_EVAL_BEFORE_TRAIN=1 \
CODEBASE_USE_WANDB=1 \
bash examples/programbench/train_4b_rime_absgain.sh
```

### 3.3 Act Only without Exploration Reward

WRITE still generates memory during rollout so ACT sees the same memory-augmented context, **but WRITE samples are excluded from training** and the exploration judge is disabled (only ACT `abs_gain` task gradients):

```bash
CODEBASE_RUN_ID="pb-4b-actonly-noexplore" \
PB_TRAIN_ACT_ONLY=1 \
CODEBASE_ACT_EXPLORE_BETA=0 \
CODEBASE_HF_CKPT="<MODEL_DIR>/Qwen3.5-4B" \
CODEBASE_TORCH_DIST="<MODEL_DIR>/Qwen3.5-4B_torch_dist" \
CODEBASE_SAVE_DIR="<RUN_DIR>/pb-4b-actonly-noexplore/ckpt" \
CODEBASE_TRAJ_DIR="<RUN_DIR>/pb-4b-actonly-noexplore/traj" \
CODEBASE_PROMPT_DATA="examples/programbench/data/train_streams.jsonl" \
CODEBASE_EVAL_PROMPT_DATA="examples/programbench/data/heldout_streams.jsonl" \
CODEBASE_EVAL_INTERVAL=10 \
CODEBASE_N_EVAL_SAMPLES=1 \
CODEBASE_EVAL_BEFORE_TRAIN=1 \
CODEBASE_USE_WANDB=1 \
bash examples/programbench/train_4b_rime_absgain.sh
```

### 3.4 Co-Train without Exploration Reward

Trains both ACT (pure `abs_gain`, no exploration judge) and WRITE (`gated_windowed` improvement reward over `level_seq`):

```bash
CODEBASE_RUN_ID="pb-4b-cotrain-noexplore" \
PB_TRAIN_ACT_ONLY=0 \
CODEBASE_ACT_EXPLORE_BETA=0 \
CODEBASE_HF_CKPT="<MODEL_DIR>/Qwen3.5-4B" \
CODEBASE_TORCH_DIST="<MODEL_DIR>/Qwen3.5-4B_torch_dist" \
CODEBASE_SAVE_DIR="<RUN_DIR>/pb-4b-cotrain-noexplore/ckpt" \
CODEBASE_TRAJ_DIR="<RUN_DIR>/pb-4b-cotrain-noexplore/traj" \
CODEBASE_PROMPT_DATA="examples/programbench/data/train_streams.jsonl" \
CODEBASE_EVAL_PROMPT_DATA="examples/programbench/data/heldout_streams.jsonl" \
CODEBASE_EVAL_INTERVAL=10 \
CODEBASE_N_EVAL_SAMPLES=1 \
CODEBASE_EVAL_BEFORE_TRAIN=1 \
CODEBASE_USE_WANDB=1 \
bash examples/programbench/train_4b_rime_absgain.sh
```

---

## 4. Algorithm & Code Map

### Protocol B + `abs_gain` Summary

Each training prompt row is a stream of up to `PB_TURNS` (default `8`) attempts on one task:

1. **Workspace Carry**: Attempt $k$ starts in a fresh offline container with the highest-scoring previous `submission.tar.gz` restored into `/workspace` (excluding `./executable`, so the reference binary stays intact), plus the carry-forward memory and the previous attempt's scalar outcome (`compile_ok`, `passed/total`, kept vs. reverted).
2. **Monotonic Progress**:
   - `level_k = max_{j <= k} (passed_j / total_j) in [0, 1]` (only updated when `compile_ok` and `score_k > best_level`)
   - `gain_k = level_k - level_{k-1} >= 0`
   - Streams reaching `level_k >= 1.0` stop early; remaining slots pad `1.0` in WRITE's `level_seq`.
3. **ACT Advantage (`PB_ACT_ADV_MODE=abs_gain`, default)**:
   - `gain_k > 0` -> `+PB_ACT_GAIN_SCALE * gain_k` (default `3.0`)
   - `gain_k == 0` and `compile_ok` -> `PB_ACT_VALID_NO_IMPROVE` (default `0.0`)
   - `gain_k == 0` and not `compile_ok` -> `PB_ACT_INVALID_PENALTY` (default `-0.3`)
   - Plus `+ CODEBASE_ACT_EXPLORE_BETA * norm(explore_score)` when `beta > 0`.
4. **WRITE Reward & Advantage** (when `PB_TRAIN_ACT_ONLY=0`):
   - `gated_windowed_rewards(level_seq, format_ok, window=3, bonus=0.1)` with standard sibling GRPO normalization.
   - `memory_format_ok` enforces exact two-section format (`### Specification & Behavior`, `### Attempts & Lessons`, >= 2 bullets each, no prompt echo, non-verbatim).

### File Map (`examples/programbench/`)

| File | Responsibility |
|---|---|
| `train_4b_rime_absgain.sh` | Top-level entry point configuring all defaults and launching `run_programbench_qwen3.5_4B.sh` |
| `run_programbench_qwen3.5_4B.sh` | Starts Ray and submits `train.py` with Megatron + SGLang + ProgramBench hooks |
| `programbench_rollout.py` | Async Protocol B ACT–WRITE rollout (`generate` / `run_stream`), TITO token context, `PB_TRAIN_ACT_ONLY`, trajectory logging |
| `pb_env.py` | Container lifecycle (`ProgramBenchWorkspace`), XML/JSON/fenced bash action parser, `TaskSpec`, `evaluate_submission` bridging `programbench.eval.eval.Evaluator` (with `programbench==1.2.4` compat & `pytest-rerunfailures` guard) |
| `pbdocker` | Rootless Apptainer-backed Docker CLI shim for HPC nodes without Docker (e.g., Babel) |
| `pbdocker_proxy_server.py` / `pbdocker_proxy_client.py` | Host-side UNIX socket proxy & drop-in CLI client so containerized Miles (`miles_dev.sif`) can invoke host `pbdocker` without Apptainer nesting |
| `prompts.py` | Cleanroom ACT prompt, Protocol B scalar summary, two-section WRITE prompt, `memory_format_ok` |
| `programbench_judge.py` | Async 4-dimension LLM exploration judge (`explore_score = sum / 8.0`; graceful `None` fallback on transient API errors) |
| `programbench_advantage.py` | `abs_gain` (default) and `grpo` ACT advantage post-processing; preserves exploration shaping & WRITE GRPO |
| `programbench_rollout_filter.py` | `abs_gain`-aware zero-signal group filter (keeps all-invalid / all-positive ACT groups) |
| `programbench_metrics.py` | Rollout/eval W&B metrics (`final_level`, `resolved_frac`, `near_resolved_frac`, `compile_ok_frac`, `level_by_episode/*`) |
| `make_train_data.py` | Converts ProgramLab `instances.jsonl` or ProgramBench ID lists into Miles stream JSONLs |
| `tests/` | Unit tests (`test_programbench_advantage.py`, `test_programbench_filter.py`, `test_programbench_rollout.py`) |

---

## 5. Key Environment Variables Reference

| Variable | Default | Description |
|---|---|---|
| `CODEBASE_HF_CKPT` | *(required)* | Local HuggingFace model directory |
| `CODEBASE_TORCH_DIST` | *(required)* | Local Megatron `torch_dist` reference checkpoint directory |
| `CODEBASE_PROMPT_DATA` | `examples/programbench/data/train_streams.jsonl` | Training stream JSONL (1,093 ProgramLab easy+medium tasks; hard excluded) |
| `CODEBASE_EVAL_PROMPT_DATA` | `examples/programbench/data/heldout_streams.jsonl` | Test/eval stream JSONL (50 ProgramBench tasks) |
| `CODEBASE_EVAL_INTERVAL` / `CODEBASE_N_EVAL_SAMPLES` | `10` / `1` | Evaluate on 50 ProgramBench streams every 10 training steps (`CODEBASE_EVAL_BEFORE_TRAIN=1` runs step-0 baseline) |
| `CODEBASE_SAVE_DIR` | `examples/programbench/runs/$RUN_ID/ckpt` | Megatron checkpoint output directory |
| `CODEBASE_TRAJ_DIR` | `examples/programbench/runs/$RUN_ID/traj` | Rollout trajectory JSON + `.act_full.json.gz` directory |
| `PB_TRAIN_ACT_ONLY` | `0` | `1` = exclude WRITE samples from training (rollout still runs WRITE) |
| `CODEBASE_ACT_EXPLORE_BETA` | `0.3` | Exploration reward shaping coefficient (`0` disables judge) |
| `PB_JUDGE_API_KEY` | `$OPENAI_API_KEY` | API key for the exploration judge |
| `PB_JUDGE_MODEL` | `gpt-5.1` | Judge model (`PB_JUDGE_REASONING_EFFORT=none` for reasoning models) |
| `PB_ACT_ADV_MODE` | `abs_gain` | `abs_gain` or `grpo` |
| `PB_ACT_GAIN_SCALE` / `PB_ACT_INVALID_PENALTY` | `3.0` / `-0.3` | `abs_gain` positive scale and invalid-submit penalty |
| `PB_TURNS` / `PB_MAX_STEPS` / `PB_BUDGET` | `8` / `0` / `32768` | Attempts per stream, max bash calls per attempt (`0` = unlimited, budget/submit only), context token budget (set `65536` with `CODEBASE_CP=4 CODEBASE_MAX_TOK_PER_GPU=16384` for 64K ACT) |
| `PB_WRITE_MAX_TOKENS` | `25600` | Max tokens for WRITE memory update |
| `PB_REASONING_EFFORT` | *(empty = model default)* | Optional `reasoning_effort` passed to chat templates that support it; **set `medium` for formal Qwen3.8-27B training** |
| `CODEBASE_TOP_P` / `CODEBASE_TOP_K` | `0.95` / `20` | Rollout sampling `--rollout-top-p` and `--rollout-top-k` (can also be passed via `CODEBASE_TRAIN_EXTRA_ARGS="--rollout-top-p 0.95 --rollout-top-k 20"`) |
| `CODEBASE_TRAIN_EXTRA_ARGS` | *(empty)* | Extra CLI flags forwarded to `train.py` (e.g., `--rollout-top-p 0.95 --rollout-top-k 20`, multi-node `--actor-num-nodes`) |
| `PB_DISABLE_RERUNFAILURES` | `1` | Disables `pytest-rerunfailures` `--reruns` during evaluation (`1` avoids `pytest-rerunfailures>=16.7` JUnit `<rerun>` mis-scoring in `programbench==1.2.4` and speeds up eval ~3×; JUnit entries are also deduplicated by test name) |
| `PB_CONTAINER_CPUS` / `PB_EVAL_CPUS` | `8` / `8` | CPU limit per ACT / Evaluator container (lower if CPU cores < 128) |
| `CODEBASE_NGPU` / `CODEBASE_TP` / `CODEBASE_CP` | `8` / `2` / `1` | GPU count, tensor parallel size, and context parallel size — **adjust TP/CP (and `CODEBASE_MAX_TOK_PER_GPU`) based on model size & node count** so `(total_GPUs) % (TP * CP) == 0` and `max_tokens_per_gpu * CP >= PB_BUDGET` (e.g., 4B 1×8×80GB: `TP=2, CP=4, max_tok=16384`; 27B multi-node: `TP=4/8, CP=2/4`) |
| `CODEBASE_ROLLOUT_BATCH_SIZE` / `CODEBASE_N_SAMPLES` | `2` / `8` | Prompts per rollout × sibling streams per prompt (16 concurrent streams) |
| `PROGRAMBENCH_DOCKER_EXECUTABLE` | auto (`docker` / `pbdocker`) | Container CLI binary (point to `pbdocker` on host or `pbdocker_proxy_client.py` inside `miles_dev.sif`) |
| `PBDOCKER_PROXY_SOCK` | *(unset)* | UNIX socket path for host `pbdocker_proxy_server.py` when running Miles inside Apptainer |
| `PBDOCKER_ROOT` | `/scratch/$USER/pbdocker` | Cache/overlay root directory used by `pbdocker` |
| `PB_WORK_TMPDIR` | `$TMPDIR` / OS default | Scratch directory for transient per-turn `submission.tar.gz` archives |
