#!/bin/bash -l

cd ~/envs
source ~/tools/ezpz/src/ezpz/bin/utils.sh
ezpz_setup_env
export WANDB_DISABLED=true
# export WANDB_MODE=offline

cd ~/baselines/mmm
export CCL_LOG_LEVEL=INFO
export NUMEXPR_MAX_THREADS=256
export CCL_REDUCE_SCATTER=ring
ezpz_launch python3 -Wignore -m mmm.examples.vit --wandb_name "node_64_ring_epoch"
# launch python3 -m mmm.examples.fsdp_tp --tp 4 --epochs 5 --batch-size 4 --dim=4096

# wandb sync wandb/
# wandb sync --sync-all wandb/