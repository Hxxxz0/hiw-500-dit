#!/usr/bin/env bash
# Phase 2 (MAIN model): Oracle persistent-conditioned.
# Text = "Task: {global_task}. Current step: {active_subtask}." with ~10% sub-task dropout.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source env.sh
# shellcheck disable=SC1091
source scripts/_train_common.sh
run_full_training persistent persistent dit_persistent
