#!/usr/bin/env bash
# Phase 1: Global-task baseline. Text = "Task: {global_task}." (stock multi_task_dit).
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source env.sh
# shellcheck disable=SC1091
source scripts/_train_common.sh
run_full_training global global dit_global
