#!/usr/bin/env bash
# 5. format-only: WRITE reward = strict format gate only (no downstream term). Exploration on.
# Reproduces scripts/train_4b_v3nocurr_explore_fmtonly_think.sh (switches only; cluster paths come from common.sh).
# Usage: bash scripts/arms/fmtonly.sh            (see examples/codebase_adaption/README.md)
ARM=fmtonly
export CODEBASE_WRITE_REWARD_MODE=format_only
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
