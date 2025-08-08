#!/bin/bash -l

cd ~/envs
source ~/tools/ezpz/src/ezpz/bin/utils.sh
ezpz_setup_env
# export WANDB_DISABLED=true
export WANDB_MODE=offline

cd ~/baselines/mmm
export CCL_LOG_LEVEL=INFO
export NUMEXPR_MAX_THREADS=256
export CCL_REDUCE_SCATTER=ring

ezpz_launch python3 -m mmm.examples.fsdp_tp --tp 4 --epochs 2 --batch-size 4 --dim=4096 --wandb_name "llama2_fsdptp_node_64_fixed_dataloading"