#!/usr/bin/env bash
# 1. co-train: WRITE improvement reward (gated_windowed, K=3) + ACT exploration reward (beta=0.3).
# Reproduces scripts/train_4b_v3nocurr_explore_gwin_think.sh (switches only; cluster paths come from common.sh).
# Usage: bash scripts/arms/cotrain.sh            (see examples/codebase_adaption/README.md)
ARM=cotrain
# Everything is the co-train default in common.sh.
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
