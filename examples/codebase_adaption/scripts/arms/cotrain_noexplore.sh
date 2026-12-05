#!/usr/bin/env bash
# 2. co-train without exploration: identical to co-train with beta=0 (no judge calls, no shaping).
# Reproduces scripts/train_4b_v3nocurr_gwin_think_noexplore_babel.sh (switches only; cluster paths come from common.sh).
# Usage: bash scripts/arms/cotrain_noexplore.sh            (see examples/codebase_adaption/README.md)
ARM=cotrain_noexplore
export CODEBASE_ACT_EXPLORE_BETA=0
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
