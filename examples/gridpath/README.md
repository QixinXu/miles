# Grid Longest-Path (`gridpath`)

Repeated attempts on **one hard combinatorial task**: an $N\times N$ grid (`6x6`, `8x8`, or `10x10`) with walls `#`, start `S` (bottom-left), and goal `G` (top-right).
Each turn the agent edits a valid `S`→`G` path with tools (`toggle`, `getCell`, `getNeighbours`, `printGrid`, `getPath`, `submit`) to make it strictly longer under the snake rule (every `*` has exactly two marked neighbours; `S` and `G` each have exactly one). A stream runs $T$ turns on the same grid, carrying forward the longest valid path so far and (in `memory` mode) a text memory updated by the WRITE phase.

The environment text (prompt, tool results, submit feedback, nudges) reproduces the reference traces byte for byte (`tests/test_replay_traces.py` replays 237 prompts and 25,257 tool calls with zero mismatches).

## Repository Layout

| File | Role |
|---|---|
| `grid_env.py` | Environment, path validator, prompts, tool schemas, Qwen3.5 tool-call parser (zero external deps) |
| `grid_solver.py` | CP-SAT longest-path solver, `keep*`, `escape`, start-path sampling (`ortools`; offline data gen only) |
| `gen_grids.py` | Dataset builder (`gen` for synthetic `6x6`/`8x8`/`10x10` layouts, `import-reference`) |
| `make_train_data.py` | Convert grid `.jsonl` files to miles prompt streams (`train_streams*.jsonl`, `heldout_streams*.jsonl`) |
| `prompts.py` | RIME memory ACT header + WRITE prompt (both ACT and WRITE think; WRITE sees no ACT thinking) |
| `gridpath_rollout.py` | RIME rollout (`generate`): $T$-episode stream per grid (ACT = `offline_eval.run_turn`, WRITE = `offline_eval.write_memory`) |
| `gridpath_advantage.py` | Advantage post-processing wrapper supporting standard `grpo` (default) and opt-in `abs_gain` (`GRIDPATH_ACT_ADV_MODE=abs_gain`) |
| `gridpath_judge.py` | ACT exploration LLM judge (4-dimension memory-delta rubric tailored to gridpath) |
| `gridpath_metrics.py` | Training metrics (`codebase_metrics` + stream levels) and held-out eval metrics |
| `offline_eval.py` | Standalone multi-turn eval against SGLang `/generate` (`independent`, `carry`, `memory`) + `report` |
| `launch_offline_eval.sh` | Launch SGLang DP replicas + `offline_eval.py` on a GPU node |
| `run_gridpath_qwen3.5_4B.sh` | Core Megatron + SGLang RIME launch script (supports `32K`/`48K`, CP, `abs_gain` env switches) |
| `train_4b_rime.sh`, `train_4b_rime_48k.sh` | Training wrappers (`32K` / `48K`, `SMOKE=1` for 2-step smoke tests) |
| `supervise_rime*.sh`, `restore_from_hf_48k.sh` | Auto-restart supervisors (`supervise_rime_6x6_32k.sh`, `supervise_rime_48k*.sh`) and HF restore helper |
| `tests/` | Unit & replay tests (`test_grid_env.py`, `test_gridpath_advantage.py`, `test_replay_traces.py`, `dryrun_rollout.py`) |
| `notes/` | Experiment analyses (`HELDOUT_6X6_32K_CASE_STUDY.md`, `RIME_R2_ANALYSIS_1203.md`, `BENCHMARK_SURVEY_1203*.md`) & plotting/viewer builders |

> Logs (`logs/`), plots (`notes/figs/`), and standalone HTML viewers (`notes/*.html`) are git-ignored; synthetic `6x6`/`8x8`/`10x10` datasets and train/held-out streams are checked in under `data/`.

## RIME Training & Advantage Modes

By default (`GRIDPATH_ACT_ADV_MODE=grpo`), RIME reuses `examples/codebase_adaption`:
- `codebase_advantage.reward_post_process` (per-phase & per-position GRPO + exploration shaping)
- `codebase_advantage.gated_windowed_rewards` (WRITE improvement reward)
- `codebase_rollout_filter.generate_rollout` (zero-std group filtering)

Setting `GRIDPATH_ACT_ADV_MODE=abs_gain` enables opt-in direct ACT advantage estimation in `gridpath_advantage.py` (while keeping WRITE GRPO and ACT exploration shaping unchanged):
- `reward > 0`: `advantage = GRIDPATH_ACT_ABS_SCALE * reward` (default `scale=3.0`)
- `reward == 0` with ≥1 valid submit: `GRIDPATH_ACT_VALID_NO_IMPROVE_ADV` (default `0.0`)
- `reward == 0` with `submits == 0` or invalid/truncated: `GRIDPATH_ACT_INVALID_PENALTY` (default `-0.3`)

## Start Kinds

- `constructive`: starts near an optimal path (`escape = 1`).
- `adversarial`: same start length, but at least `escape >= 3` start cells must be dropped before any longer path exists.

## Quick Commands

```bash
# Run unit tests (test_replay_traces.py requires GRIDPATH_TRACE_DIR)
pytest examples/gridpath/tests/test_grid_env.py examples/gridpath/tests/test_gridpath_advantage.py -q

# Generate synthetic 6x6 grids & streams (8x8/10x10 analogously via --size)
python examples/gridpath/gen_grids.py gen --size 6 --count 400 --seed 300 --out examples/gridpath/data/syn6_s300_400.jsonl
python examples/gridpath/make_train_data.py --help

# Offline evaluation against SGLang
srun --overlap --jobid=<JOB> -n1 --gres=gpu:8 --cpus-per-task=128 --mem=0 \
  bash examples/gridpath/launch_offline_eval.sh
python examples/gridpath/offline_eval.py report /data/user_data/qixinx/gridpath_runs/<RUN>

# 6x6 + 32K RIME training with abs_gain supervisor
bash examples/gridpath/supervise_rime_6x6_32k.sh
```
