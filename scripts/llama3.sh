#!/bin/bash -l

cd ~/envs
source ~/tools/ezpz/src/ezpz/bin/utils.sh
ezpz_setup_env
export WANDB_DISABLED=true
export WANDB_MODE=offline

cd ~/baselines/mmm
export CCL_LOG_LEVEL=INFO
export NUMEXPR_MAX_THREADS=256
export CCL_REDUCE_SCATTER=ring

# interactive job
# ezpz_launch python3 -m mmm.examples.llama3_fsdp_tp \
#  --tp 4 --epochs 5 --batch-size 4 --dim=4096 --wandb_name "llama3_fsdptp_node_2_align" \
#  --n-kv-heads 8

# gradient accumulation
# ezpz_launch python3 -m mmm.examples.llama3_fsdp_tp_grad_acc \
#  --tp 8 --epochs 5 --batch-size 4 --dim=4096 --wandb_name "llama3_fsdptp_node_2_align" \
#  --n-kv-heads 8 --accum-steps 4

# c4 dataset
ezpz_launch python3 -m mmm.examples.llama3_fsdp_tp_c4_tidy \
 --tp 4 --epochs 5 --batch-size 2 --dim=4096 \
 --n-kv-heads 8 --accum-steps 8 | grep -vE "CCL"

# FSDP2
ezpz_launch python3 -m mmm.examples.llama3_fsdp2 \
 --tp 4 --epochs 5 --batch-size 2 --dim=4096 \
 --n-kv-heads 8 --accum-steps 8 | grep -vE "CCL"

# submit job ----------------
wandb_name="llama3_fsdptp_node_${NODES}_bf16"
# wandb_name="fsdp_node_2_TP_${TP}"

# ezpz_launch python3 -m mmm.examples.llama3_fsdp_tp \
#     --tp 4 --epochs 5 --batch-size 4 --dim 4096 \
#     --wandb_name "${wandb_name}"
 
# ezpz_launch python3 -m mmm.examples.llama3_fsdp_tp_grad_acc \
#  --tp 4 --epochs 5 --batch-size 2 --dim=4096 --wandb_name "${wandb_name}" \
#  --n-kv-heads 8 --accum-steps 8 # --dataset-size 9216

# ezpz_launch python3 -m mmm.examples.llama3_fsdp_tp_c4_tidy \
#  --tp 4 --epochs 5 --batch-size 2 --dim=4096 --wandb_name "${wandb_name}"\
#  --n-kv-heads 8 --accum-steps 8

# TP dive
# ezpz_launch python3 -m mmm.examples.llama3_fsdp_tp_c4_tidy \
#  --tp "${TP}" --epochs 5 --batch-size 2 --dim=1024 --wandb_name "${wandb_name}"\
#  --n-kv-heads 8 --accum-steps 8