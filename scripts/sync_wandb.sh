#!/bin/bash -l

cd ~/envs
source ~/tools/ezpz/src/ezpz/bin/utils.sh
ezpz_setup_env

cd ~/baselines/mmm

# wandb sync wandb/
wandb sync --sync-all wandb/
# wandb sync wandb/offline-run-*