# ProgramBench / ProgramLab Recursive RIME (`examples/programbench`)

Recursive RIME (ACT–WRITE memory continual learning) + `abs_gain` RL training on **ProgramLab** (1,261 training tasks) and **ProgramBench** (200 held-out tasks) under **Protocol B** (per-attempt scalar hidden-test pass rate + `carry best_workspace`).

This README is a complete operator handoff guide covering:
1. [Environment Setup & Docker / Rootless Deployment](#1-environment-setup--docker-deployment)
2. [Preparing Data & Checkpoints](#2-preparing-data--checkpoints)
3. [How to Launch & Smoke-Test](#3-how-to-launch--smoke-test)
4. [Training Modes: Co-train vs. ACT-only vs. ACT-only + Exploration Reward](#4-training-modes-co-train-vs-act-only-vs-act-only--exploration-reward)
5. [Protocol B & `abs_gain` Reward Design](#5-protocol-b--abs_gain-reward-design)
6. [Configuration Reference & Troubleshooting](#6-configuration-reference--troubleshooting)

---

## 1. Environment Setup & Docker Deployment

### 1.1 Hardware & Base Software

- **GPU node**: 8× H100 / A100 80 GB (single-node colocated SGLang rollout + Megatron training; 4× 80 GB also works with `CODEBASE_NGPU=4 CODEBASE_TP=2`).
- **Disk**: Fast storage volume with **at least 300–600 GB free** for task container images (~2.5 GB per image), model checkpoints, and rollout trajectories (avoid storing large images/checkpoints on a small-quota home directory).
- **Miles environment**: Run inside the standard Miles Megatron + SGLang environment (Docker image or Apptainer `.sif`), then install `programbench==1.2.4` inside that Python environment:

```bash
git clone -b programbench-rime https://github.com/QixinXu/miles.git
cd miles

# Inside the Miles Python environment:
pip install programbench==1.2.4
```

Verify the unit tests pass (no GPU or Docker needed):

```bash
pytest examples/programbench/tests -q
```

### 1.2 Docker Deployment

Every ACT attempt runs inside an isolated offline cleanroom container (`--network none`) containing the execute-only reference binary (`/workspace/executable`) and bundled docs. At the end of each attempt, the official `programbench` `Evaluator` spins up a fresh evaluation container to rebuild `./compile.sh` offline and run the hidden behavioral `pytest` suite.

Choose **Option A** (standard Docker) if you have root/docker-group access on a GPU server, or **Option B** (rootless `enroot` shim) on an HPC / Slurm cluster without Docker daemon access.

#### Option A: Standard Docker Engine (Recommended on Cloud / Bare-Metal GPU Servers)

1. **Install Docker Engine** (Ubuntu/Debian example):
   ```bash
   curl -fsSL https://get.docker.com | sudo sh
   sudo usermod -aG docker "$USER"
   newgrp docker
   ```
2. **Point Docker storage to a large fast disk** (optional, recommended if `/` has limited space):
   ```bash
   sudo mkdir -p /etc/docker /path/to/docker-data
   sudo tee /etc/docker/daemon.json >/dev/null <<'EOF'
   {
     "data-root": "/path/to/docker-data",
     "storage-driver": "overlay2"
   }
   EOF
   sudo systemctl restart docker
   ```
3. **Verify Docker works without `sudo` and supports `--network none`**:
   ```bash
   docker info >/dev/null && echo "Docker OK"
   docker run --rm --network none alpine:latest true
   ```
4. **If running Miles itself inside a container (Docker-in-Docker / sibling containers)**:
   Mount the host Docker socket into the Miles container:
   `-v /var/run/docker.sock:/var/run/docker.sock` (and make sure the `docker` CLI binary is available inside the Miles container).
5. **Pre-pull ProgramLab task images** (hosted on GHCR, no Docker Hub 100-pull/6h anonymous throttle):
   Each image is ~2.5 GB. Pre-pulling the subset you actually train on (e.g., 50–205 `easy` tasks = ~125–510 GB) avoids cold-pull stalls during the first rollout. Note that `ProgramLab/setup.sh` also pulls/tags selected images for `programbench`'s evaluator; to pre-pull every image referenced in your generated `train_streams.jsonl`:
   ```bash
   python3 -c '
   import json
   from examples.programbench.pb_env import TaskSpec
   with open("examples/programbench/data/train_streams.jsonl") as f:
       imgs = sorted({TaskSpec.from_dict(json.loads(l)["metadata"]["task"]).image for l in f if l.strip()})
   print("\n".join(imgs))
   ' | xargs -P 6 -I{} docker pull {}
   ```

#### Option B: Rootless HPC / Slurm Cluster (`enroot` + `pbdocker` Shim)

When `docker.sock` is root-only and rootless `dockerd` cannot run (no `subuid` range):

1. Ensure `enroot` is installed on compute nodes and put the `pbdocker` CLI shim on `PATH`:
   ```bash
   export PATH="/path/to/pbench_eval:$PATH"
   export PROGRAMBENCH_DOCKER_EXECUTABLE=pbdocker
   ```
2. Point `enroot` caches to a fast storage directory on your cluster:
   ```bash
   export ENROOT_CACHE_PATH="/path/to/enroot/cache"
   export ENROOT_DATA_PATH="/path/to/enroot/data"
   export ENROOT_RUNTIME_PATH="/path/to/enroot/runtime"
   mkdir -p "$ENROOT_CACHE_PATH" "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH"
   ```
3. Pre-import `.sqsh` images into your enroot image directory with `pbdocker pull <image>` (parallel `xargs -P 6`). Once cached locally, `pbdocker exec` overhead is ~0.2 s per command.
4. `train_4b_rime_absgain.sh` automatically selects `docker` if `docker info` succeeds, and falls back to `pbdocker` if `pbdocker` is on `PATH`. You can always override explicitly with `PROGRAMBENCH_DOCKER_EXECUTABLE=docker` or `pbdocker`.

---

## 2. Preparing Data & Checkpoints

### 2.1 Install ProgramLab Task Definitions & Hidden Tests

ProgramLab provides 1,261 training tasks (205 `easy`, 888 `medium`, 168 `hard`) in native ProgramBench format:

```bash
# Optional: set HF_HOME if your cluster stores HuggingFace caches in a custom directory
# export HF_HOME="/path/to/hf_cache"

git clone https://github.com/programlab-agent/ProgramLab /path/to/ProgramLab
bash /path/to/ProgramLab/setup.sh
```

`setup.sh` unpacks `tasks.tar.gz` into `programbench.constants.TASKS_DIR` and configures access to `Program-Lab/ProgramLab-Tests`.

### 2.2 Build Miles Stream JSONL Files

Use `make_train_data.py` to create training and held-out stream JSONLs. Pass `--exclude-ids` with the ProgramBench held-out ID list (e.g., `subset50.txt` or all 200 ProgramBench IDs) to guarantee **zero repo-level contamination**:

```bash
mkdir -p examples/programbench/data

# Training streams: ProgramLab easy tier (205 tasks, repo-decontaminated against ProgramBench)
python3 examples/programbench/make_train_data.py \
  --instances /path/to/ProgramLab/instances.jsonl \
  --dataset programlab \
  --difficulty easy \
  --exclude-ids /path/to/programbench_ids.txt \
  --turns 6 \
  --out examples/programbench/data/train_streams.jsonl

# Optional held-out eval streams (e.g. a ProgramBench subset)
python3 examples/programbench/make_train_data.py \
  --ids-file /path/to/heldout_ids.txt \
  --dataset programbench \
  --split eval \
  --turns 6 \
  --out examples/programbench/data/heldout_streams.jsonl
```

Useful filters on `make_train_data.py`: `--language go,rs,cpp`, `--max-loc 3000`, `--min-tests 20`, `--max-tasks 100`, `--seed 42`.

### 2.3 Model Checkpoints (HF + Megatron `torch_dist`)

Megatron requires both the HuggingFace checkpoint (`CODEBASE_HF_CKPT`) and a Megatron `torch_dist` reference copy (`CODEBASE_TORCH_DIST`) for KL regularization (both env vars are required by the launcher):

```bash
export CODEBASE_HF_CKPT="/path/to/models/Qwen3.5-4B"
export CODEBASE_TORCH_DIST="/path/to/models/Qwen3.5-4B_torch_dist"

# 1. Download HF weights (if not already present)
huggingface-cli download Qwen/Qwen3.5-4B --local-dir "$CODEBASE_HF_CKPT"

# 2. Convert HF -> Megatron torch_dist once (~10-15 min on 1 GPU)
source scripts/models/qwen3.5-4B.sh
PYTHONPATH=/root/Megatron-LM python3 tools/convert_hf_to_torch_dist.py \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "$CODEBASE_HF_CKPT" \
  --save "$CODEBASE_TORCH_DIST"
```

### 2.4 API Keys (Judge & W&B)

Put API keys in `miles/.env` (automatically sourced by `train_4b_rime_absgain.sh`) or export them in your shell:

```bash
# Required ONLY when CODEBASE_ACT_EXPLORE_BETA > 0 (Co-train with explore, or ACT-only + explore)
export PB_JUDGE_API_KEY="sk-..."        # falls back to OPENAI_API_KEY
export PB_JUDGE_MODEL="gpt-5.1"         # default; uses reasoning_effort=none

# Optional W&B logging
export CODEBASE_USE_WANDB=1
export WANDB_API_KEY="..."
export WANDB_PROJECT="miles-programbench"
```

---

## 3. How to Launch & Smoke-Test

The single entry point for all modes is [`train_4b_rime_absgain.sh`](train_4b_rime_absgain.sh), which configures environment defaults and calls [`run_programbench_qwen3.5_4B.sh`](run_programbench_qwen3.5_4B.sh).

### Step 1: Run a Fast Smoke Test First

Always verify the full loop (SGLang generation -> container execution -> `./compile.sh` + hidden `pytest` evaluation -> WRITE step -> judge -> Megatron update) with `SMOKE=1` (2 turns, 10 max steps, 2 rollouts, no W&B/ckpt save):

```bash
SMOKE=1 \
CODEBASE_HF_CKPT="/path/to/models/Qwen3.5-4B" \
CODEBASE_TORCH_DIST="/path/to/models/Qwen3.5-4B_torch_dist" \
CODEBASE_PROMPT_DATA="examples/programbench/data/train_streams.jsonl" \
bash examples/programbench/train_4b_rime_absgain.sh
```

Check the stdout banner and `[pb_progress]` / `[programbench_advantage]` / `[pb_filter]` lines:
- Banner confirms active mode: `act_only=... beta=... mode=abs_gain docker=...`
- Trajectories are saved under `${CODEBASE_TRAJ_DIR:-examples/programbench/runs/${CODEBASE_RUN_ID}/traj}/rollout_<id>/`.

### Step 2: Checkpoints & Resuming

- Checkpoints save to `CODEBASE_SAVE_DIR` (default `examples/programbench/runs/${CODEBASE_RUN_ID}/ckpt`, override to any storage path on your cluster) every `CODEBASE_SAVE_INTERVAL` rollouts (default `4`), plus HF exports under `.../hf/iter_{rollout_id}`.
- To resume an interrupted run, simply re-run the **exact same command with the same `CODEBASE_RUN_ID` / `CODEBASE_SAVE_DIR`** (Miles auto-detects the latest checkpoint; do **not** pass `--start-rollout-id` manually).

---

## 4. Training Modes: Co-train vs. ACT-only vs. ACT-only + Exploration Reward

All three experimental arms share the **exact same rollout scaffold** (every attempt still executes WRITE so the carry-forward memory is generated and injected into subsequent attempts for an apples-to-apples comparison). Only two environment variables control which gradients and rewards are active:

| Mode | `PB_TRAIN_ACT_ONLY` | `CODEBASE_ACT_EXPLORE_BETA` | ACT Task Grad (`abs_gain`) | ACT Explore Shaping (`beta * judge`) | WRITE Grad (`gated_windowed` GRPO) | Judge API Key Needed? |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **1. Co-train (Full RIME)** | `0` (default) | `0.3` (default) | Yes | Yes | Yes | Yes |
| **1b. Co-train (No Explore)** | `0` | `0` | Yes | No | Yes | No |
| **2. ACT-only** | `1` | `0` | Yes | No | No | No |
| **3. ACT-only + Explore** | `1` | `0.3` | Yes | Yes | No | Yes |

*(Note: `CODEBASE_TRAIN_ACT_ONLY=1` is also accepted as an alias for `PB_TRAIN_ACT_ONLY=1`.)*

### Mode 1: Co-train (Full RIME: ACT + WRITE + Exploration Reward)

Trains both ACT (with `abs_gain` + LLM exploration reward shaping) and WRITE (with format-gated windowed improvement reward over `level_seq`):

```bash
CODEBASE_RUN_ID="pb-4b-cotrain-explore" \
PB_TRAIN_ACT_ONLY=0 \
CODEBASE_ACT_EXPLORE_BETA=0.3 \
PB_JUDGE_API_KEY="$OPENAI_API_KEY" \
CODEBASE_HF_CKPT="/path/to/models/Qwen3.5-4B" \
CODEBASE_TORCH_DIST="/path/to/models/Qwen3.5-4B_torch_dist" \
CODEBASE_SAVE_DIR="/path/to/runs/pb-4b-cotrain-explore/ckpt" \
CODEBASE_TRAJ_DIR="/path/to/runs/pb-4b-cotrain-explore/traj" \
CODEBASE_PROMPT_DATA="examples/programbench/data/train_streams.jsonl" \
CODEBASE_EVAL_PROMPT_DATA="examples/programbench/data/heldout_streams.jsonl" \
CODEBASE_USE_WANDB=1 \
bash examples/programbench/train_4b_rime_absgain.sh
```

*(To run **Co-train without exploration reward**, keep `PB_TRAIN_ACT_ONLY=0` and set `CODEBASE_ACT_EXPLORE_BETA=0`.)*

### Mode 2: ACT-only (No Exploration Reward)

WRITE still runs after every attempt so memory is carried across turns identically to Co-train, **but WRITE samples are excluded from the training batch** and the LLM judge is disabled. Only ACT receives pure `abs_gain` task gradients:

```bash
CODEBASE_RUN_ID="pb-4b-actonly" \
PB_TRAIN_ACT_ONLY=1 \
CODEBASE_ACT_EXPLORE_BETA=0 \
CODEBASE_HF_CKPT="/path/to/models/Qwen3.5-4B" \
CODEBASE_TORCH_DIST="/path/to/models/Qwen3.5-4B_torch_dist" \
CODEBASE_SAVE_DIR="/path/to/runs/pb-4b-actonly/ckpt" \
CODEBASE_TRAJ_DIR="/path/to/runs/pb-4b-actonly/traj" \
CODEBASE_PROMPT_DATA="examples/programbench/data/train_streams.jsonl" \
CODEBASE_EVAL_PROMPT_DATA="examples/programbench/data/heldout_streams.jsonl" \
CODEBASE_USE_WANDB=1 \
bash examples/programbench/train_4b_rime_absgain.sh
```

### Mode 3: ACT-only + Exploration Reward

WRITE still runs after every attempt and produces updated memories $M_k$, the LLM judge scores every memory delta $M_{k-1} \to M_k$ to add exploration shaping (`+ beta * norm(explore_score)`) to ACT advantages, **while WRITE samples themselves are excluded from the training batch**:

```bash
CODEBASE_RUN_ID="pb-4b-actonly-explore" \
PB_TRAIN_ACT_ONLY=1 \
CODEBASE_ACT_EXPLORE_BETA=0.3 \
PB_JUDGE_API_KEY="$OPENAI_API_KEY" \
CODEBASE_HF_CKPT="/path/to/models/Qwen3.5-4B" \
CODEBASE_TORCH_DIST="/path/to/models/Qwen3.5-4B_torch_dist" \
CODEBASE_SAVE_DIR="/path/to/runs/pb-4b-actonly-explore/ckpt" \
CODEBASE_TRAJ_DIR="/path/to/runs/pb-4b-actonly-explore/traj" \
CODEBASE_PROMPT_DATA="examples/programbench/data/train_streams.jsonl" \
CODEBASE_EVAL_PROMPT_DATA="examples/programbench/data/heldout_streams.jsonl" \
CODEBASE_USE_WANDB=1 \
bash examples/programbench/train_4b_rime_absgain.sh
```

---

## 5. Protocol B & `abs_gain` Reward Design

Each stream runs up to $T$ attempts (`PB_TURNS`, default `6`) on one target program:

- **Carry**: Each attempt starts in a fresh offline cleanroom container with the highest-scoring previous `submission.tar.gz` restored into `/workspace` (preserving the execute-only reference `./executable`), plus the carry-forward memory and the previous attempt's scalar summary (compile status + `passed/total` pass rate; no hidden test code or failure traces).
- **Progress**:
  - `level_k = max_{j <= k} (passed_j / total_j) in [0, 1]`
  - `gain_k = level_k - level_{k-1} >= 0`
  - Streams reaching `level_k >= 1.0` stop early; remaining slots pad `1.0` in WRITE's `level_seq`.
- **ACT task advantage (`PB_ACT_ADV_MODE=abs_gain`, default)**:
  - `gain_k > 0` -> `+PB_ACT_GAIN_SCALE * gain_k` (default `3.0`)
  - `gain_k == 0` and `valid_submit` (`compile_ok == True`) -> `PB_ACT_VALID_NO_IMPROVE` (default `0.0`)
  - `gain_k == 0` and not `valid_submit` (no submit / compile fail) -> `PB_ACT_INVALID_PENALTY` (default `-0.3`)
- **ACT exploration shaping**: `+ CODEBASE_ACT_EXPLORE_BETA * norm(explore_score)` (4 equal-weighted judge dimensions in `0..2`, normalized by `/ 8.0`).
- **WRITE reward & advantage** (when `PB_TRAIN_ACT_ONLY=0`): `gated_windowed_rewards(level_seq, format_ok, window=3, bonus=0.1)` with standard per-position sibling GRPO normalization.
- **Prompts**:
  - Two-section WRITE memory format in [`prompts.py`](prompts.py): `### Specification & Behavior` and `### Attempts & Lessons` (strictly checked by `memory_format_ok`).
  - 4-dimension exploration judge rubric in [`programbench_judge.py`](programbench_judge.py).

---

## 6. Configuration Reference & Troubleshooting

### Key Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `PB_TRAIN_ACT_ONLY` | `0` | `1` = run WRITE in rollout for memory/judge, but do not train WRITE |
| `CODEBASE_ACT_EXPLORE_BETA` | `0.3` | Weight on standardized judge `explore_score`; set `0` to disable judge |
| `PB_ACT_ADV_MODE` | `abs_gain` | `abs_gain` (recommended) or `grpo` |
| `PB_ACT_GAIN_SCALE` | `3.0` | Multiplier for positive `gain_k` in `abs_gain` mode |
| `PB_ACT_INVALID_PENALTY` | `-0.3` | Penalty when an attempt fails to submit or compile |
| `PB_TURNS` | `6` | Max recursive attempts per task stream |
| `PB_BUDGET` | `32768` | Max context tokens per ACT attempt (also sets `CODEBASE_SEQ_LEN`) |
| `PB_MAX_STEPS` | `60` | Max bash tool calls per ACT attempt |
| `PB_CONTAINER_CPUS` / `PB_EVAL_CPUS` | `8` / `8` | CPU quota per ACT / Evaluator container |
| `CODEBASE_NGPU` / `CODEBASE_TP` | `8` / `2` | GPU count and Megatron tensor parallel size |
| `CODEBASE_ROLLOUT_BATCH_SIZE` / `CODEBASE_N_SAMPLES` | `2` / `8` | Prompts per rollout × sibling streams per prompt (= 16 concurrent streams) |
| `CODEBASE_EVAL_INTERVAL` | `8` | Held-out eval cadence (`0` disables periodic eval) |
| `PROGRAMBENCH_DOCKER_EXECUTABLE` | auto (`docker` / `pbdocker`) | Container CLI binary |
| `CODEBASE_HF_CKPT` / `CODEBASE_TORCH_DIST` | *(required)* | Local HF model directory and Megatron `torch_dist` directory |
| `CODEBASE_SAVE_DIR` / `CODEBASE_TRAJ_DIR` | `examples/programbench/runs/$RUN_ID/{ckpt,traj}` | Output paths for checkpoints and rollout trajectories |
| `PB_WORK_TMPDIR` | `$TMPDIR` / OS default | Scratch directory for transient per-turn submission tarballs |

### Repository Layout

| File | Role |
|---|---|
| `prompts.py` | Official ProgramBench ACT cleanroom prompt, Protocol B scalar summary, two-section WRITE prompt, `memory_format_ok` |
| `pb_env.py` | Cleanroom container lifecycle (`docker` or `pbdocker`/enroot), safe `restore_workspace` / `pack_submission`, bash action parser, official `Evaluator` bridge |
| `programbench_rollout.py` | Recursive $T$-attempt ACT–WRITE rollout (`generate` / `run_stream`), TITO thinking token context, Protocol B carry-best-workspace, `PB_TRAIN_ACT_ONLY` |
| `programbench_advantage.py` | `abs_gain` (default) and `grpo` ACT advantage post-processing (preserves ACT exploration shaping & WRITE GRPO) |
| `programbench_rollout_filter.py` | `abs_gain`-aware zero-gradient group filter |
| `programbench_judge.py` | Async LLM exploration judge (`gpt-5.1` default, `reasoning_effort=none`) |
| `programbench_metrics.py` | Stream metrics (`final_level`, `resolved_frac`, `near_resolved_frac`, `compile_ok_frac`, `level_by_episode/*`) |
| `make_train_data.py` | Build Miles train/held-out JSONL streams from ProgramLab `instances.jsonl` or ProgramBench ID lists |
| `run_programbench_qwen3.5_4B.sh` | Core Miles Megatron + SGLang launcher |
| `train_4b_rime_absgain.sh` | Top-level wrapper for Co-train / ACT-only / ACT-only + Explore |
| `tests/` | Unit tests for advantage, filter, and end-to-end mocked Protocol B rollout |

### Common Troubleshooting

- **CPU oversubscription / command timeouts**: With `CODEBASE_ROLLOUT_BATCH_SIZE=2` and `CODEBASE_N_SAMPLES=8`, up to 16 containers run concurrently. Lower `PB_CONTAINER_CPUS` / `PB_EVAL_CPUS` (e.g., to `4`) on nodes with fewer than 128 CPU cores.
- **Disk fills up during long runs**: Container layers, transient submission tarballs (`PB_WORK_TMPDIR`), and checkpoints grow over time. Run `docker system prune -f` between runs (keeping pre-pulled images) and set `CODEBASE_SAVE_DIR`, `CODEBASE_TRAJ_DIR`, and `PB_WORK_TMPDIR` to a storage volume with plenty of free space.
- **Judge API warnings (`judge coverage X/Y`)**: The judge is non-fatal by design—transient HTTP/timeout failures degrade gracefully without crashing training. Verify `PB_JUDGE_API_KEY` and `PB_JUDGE_MODEL` (for OpenAI `gpt-5.1`, keep `PB_JUDGE_REASONING_EFFORT=none`).
- **Stale containers after a crash**: On standard Docker, stop leftover containers with `docker ps -q --filter ancestor=... | xargs -r docker rm -f`; on `pbdocker`/enroot, run `pbdocker sweep`.
