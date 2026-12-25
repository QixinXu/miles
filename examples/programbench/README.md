# ProgramBench / ProgramLab Recursive RIME (`examples/programbench`)

Recursive RIME training and evaluation on **ProgramLab** (1,261 training environments) and
**ProgramBench** (200 held-out tasks), using Protocol B (per-attempt scalar hidden-test
feedback + `carry best_workspace`) and `abs_gain` ACT advantage estimation adapted from
`examples/gridpath`.

## Prompt Placeholders (Fill In Before Training)

Two prompt definitions are intentionally left empty for manual authoring:

1. **Memory WRITE prompt & section schema** — [`prompts.py`](prompts.py):
   - `WRITE_SYSTEM`
   - `WRITE_TRANSCRIPT_PREAMBLE`
   - `WRITE_INSTRUCTION_HEAD`
   - `WRITE_INSTRUCTION_BODY`
   - `WRITE_SECTION_PATTERNS` (regex tuple for `memory_format_ok`)
2. **Exploration judge rubric** — [`programbench_judge.py`](programbench_judge.py):
   - `SYSTEM_PROMPT` (4 equal-weighted dimensions `0..2`, `/ 8.0`)

Both raise `NotImplementedError` at runtime if left empty so runs cannot silently train on
unconfigured prompts.

## Repository Layout

| File | Role |
|---|---|
| `prompts.py` | Official ProgramBench ACT cleanroom prompt, Protocol B scalar summary, WRITE prompt placeholders, `memory_format_ok` |
| `pb_env.py` | Cleanroom container lifecycle (`docker` or `pbdocker`/enroot), safe `restore_workspace` / `pack_submission`, bash action parser, official `Evaluator` bridge |
| `programbench_rollout.py` | Recursive $T$-attempt ACT–WRITE rollout (`generate` / `run_stream`), TITO thinking token context, Protocol B carry-best-workspace |
| `programbench_advantage.py` | `abs_gain` (default) and `grpo` ACT advantage post-processing (preserves ACT exploration shaping & WRITE GRPO) |
| `programbench_rollout_filter.py` | `abs_gain`-aware zero-gradient group filter (keeps all-invalid / all-positive ACT groups; drops zero-signal ACT & zero-std WRITE groups) |
| `programbench_judge.py` | Async LLM exploration judge (`gpt-5.1` default, `reasoning_effort=none`) |
| `programbench_metrics.py` | Stream metrics (`final_level`, `resolved_frac`, `near_resolved_frac`, `compile_ok_frac`, `level_by_episode/*`) |
| `make_train_data.py` | Build Miles train/held-out JSONL streams from ProgramLab `instances.jsonl` or ProgramBench ID lists |
| `run_programbench_qwen3.5_4B.sh` | Core Miles Megatron + SGLang launcher |
| `train_4b_rime_absgain.sh` | Training wrapper pre-configured for `PB_ACT_ADV_MODE=abs_gain` |
| `tests/` | Unit tests for advantage, filter, and end-to-end mocked Protocol B rollout |

## Protocol B & `abs_gain` Reward Design

Each stream runs up to $T$ attempts (`PB_TURNS`, default 6) on a single task:

- **Carry**: Each attempt starts in a fresh offline cleanroom container with the highest-scoring
  previous `submission.tar.gz` restored into `/workspace` (preserving the execute-only reference
  `./executable`), plus the carry-forward memory and the previous attempt's scalar summary
  (compile status + `passed/total` pass rate; no hidden test code or failure traces).
- **Progress**:
  - `level_k = max_{j <= k} (passed_j / total_j) in [0, 1]`
  - `gain_k = level_k - level_{k-1} >= 0`
  - Streams reaching `level_k >= 1.0` stop early; remaining slots fill `1.0` in WRITE's `level_seq`.
- **ACT task advantage (`PB_ACT_ADV_MODE=abs_gain`)**:
  - `gain_k > 0` -> `+PB_ACT_GAIN_SCALE * gain_k` (default `3.0`)
  - `gain_k == 0` and `valid_submit` (`compile_ok == True`) -> `PB_ACT_VALID_NO_IMPROVE` (default `0.0`)
  - `gain_k == 0` and not `valid_submit` (no submit / compile fail) -> `PB_ACT_INVALID_PENALTY` (default `-0.3`)
- **ACT exploration shaping**: `+ beta * norm(explore_score)` (`CODEBASE_ACT_EXPLORE_BETA=0.3`).
- **WRITE reward & advantage**: `gated_windowed_rewards(level_seq, format_ok, window=3, bonus=0.1)`
  with standard per-position sibling GRPO normalization.

## Quickstart

```bash
# 1. Run unit tests (no Docker or GPU required)
pytest examples/programbench/tests -q

# 2. Install ProgramLab tasks into ProgramBench
pip install programbench==1.2.4
git clone https://github.com/programlab-agent/ProgramLab
bash ProgramLab/setup.sh

# 3. Build training streams (e.g. ProgramLab easy tier, strictly excluding ProgramBench repos)
python examples/programbench/make_train_data.py \
  --instances ~/.cache/programlab/instances.jsonl \
  --dataset programlab \
  --difficulty easy \
  --exclude-ids /path/to/programbench_ids.txt \
  --turns 6 \
  --out examples/programbench/data/train_streams.jsonl
```
