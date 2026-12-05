#!/usr/bin/env bash
# 9a. baseline CoD (arXiv 2606.20002): K=3 window returns for ACT and WRITE, REC one-sided loss, no exploration, no KL.
# Reproduces scripts/train_4b_v3nocurr_cod_k3.sh (switches only; cluster paths come from common.sh).
# Usage: bash scripts/arms/cod.sh            (see examples/codebase_adaption/README.md)
ARM=cod
export CODEBASE_WRITE_REWARD_MODE=cod CODEBASE_WRITE_WINDOW=3 CODEBASE_COD_FORMAT_PENALTY=0.1
export CODEBASE_ACT_EXPLORE_BETA=0 CODEBASE_KL=0
export CODEBASE_TRAIN_EXTRA_ARGS="${CODEBASE_TRAIN_EXTRA_ARGS:+${CODEBASE_TRAIN_EXTRA_ARGS} }--loss-type custom_loss --custom-loss-function-path examples.codebase_adaption.cod_rec_loss.rec_onesided_noIS_policy_loss --eps-clip 0.2 --eps-clip-high 0.2"
export CODEBASE_NUM_ROLLOUT="${CODEBASE_NUM_ROLLOUT:-350}"
# Switches this arm leaves unset (common.sh would otherwise fill the co-train default):
ARM_UNSET="CODEBASE_WRITE_FORMAT_BONUS"
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
