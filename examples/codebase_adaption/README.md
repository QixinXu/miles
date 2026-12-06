# Codebase Adaptation: memory co-training on Miles

Trains Qwen3.5-4B to solve a sequence of repository issues while writing and
reading its own memory. Each experiment of the blog has one entry script in
`scripts/arms/`; the shared co-train recipe is in `scripts/arms/common.sh`.

## Experiments

| # | Experiment | Command |
|---|---|---|
| 1 | co-train | `bash scripts/arms/cotrain.sh` |
| 2 | co-train without exploration | `bash scripts/arms/cotrain_noexplore.sh` |
| 3 | act-only | `bash scripts/arms/actonly.sh` |
| 4 | act-only without exploration | `bash scripts/arms/actonly_noexplore.sh` |
| 5 | format-only | `bash scripts/arms/fmtonly.sh` |
| 6 | single-instance | `bash scripts/arms/single_instance.sh` |
| 7 | in-context learning + RL | `bash scripts/arms/icl_rl.sh` |
| 8a | data ablation: curriculum | `bash scripts/arms/data_curriculum.sh` |
| 8b | data ablation: sequence length | `bash scripts/arms/data_seqlen.sh` |
| 9a | baseline: CoD | `bash scripts/arms/cod.sh` |
| 9b | baseline: SkillRise | `bash scripts/arms/skillrise.sh` |

Each entry script lists, at its top, the switches that differ from co-train.

## How to run

You need:
- one node with 8 GPUs (A100 80GB or RTX PRO 6000);
- a checkout of Continual Learning Bench (`CLBENCH_ROOT`, default `/home/qixinx/continual-learning-bench`);
- the Miles SIF, the Qwen3.5-4B weights and the SWE-smith issue SIFs at the paths in `scripts/cluster_babel_env.sh` (babel) or `scripts/cluster_orchard_env.sh` (orchard);
- a W&B key (`WANDB_API_KEY` or `~/.wandb.env`) and, for entries with the exploration judge, an OpenAI key (`OPENAI_API_KEY`).

Then, on the node:

```bash
cd examples/codebase_adaption
nohup bash scripts/arms/cotrain.sh > cotrain.console.log 2>&1 &
```

Useful options (set before the command):
- `CODEBASE_RUN_ID=<name>`: run name.
- `SMOKE_ROLLOUTS=2`: a 2-rollout smoke test.
- `CODEBASE_DRY_RUN=1`: print the configuration and exit.

Checkpoints and trajectories go to `<runs root>/<RUN_ID>/{ckpt,traj}`; logs go to W&B project `miles-codebase-adaption`.
