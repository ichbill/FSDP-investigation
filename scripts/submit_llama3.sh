#!/usr/bin/env bash
# submit_llama_batch.sh
# 批量提交 Llama-2 FSDP-TP 训练作业（节点数 2/4/8/16/32/64）

# ----------------- 可自行修改的公共参数 -----------------
WALLTIME="59:00"                 # hh:mm 形式
FILESYS="flare"                  # 项目需要挂载的文件系统
ACCOUNT="datascience_collab"     # 项目/账户
QUEUE="prod"                     # 队列
JOBSCRIPT="llama3.sh"  # 你的 PBS job 文件
# -------------------------------------------------------

# 需要提交的节点列表
NODE_LIST=(2 4 8 16 32 64)

for NODES in "${NODE_LIST[@]}"; do
    # 为每个节点数单独起一个易读的作业名
    JOBNAME="llama3_bf16_${NODES}"

    echo "Submitting job: ${JOBNAME}  (nodes=${NODES})"

    qsub \
        -N "${JOBNAME}" \
        -l select=${NODES} \
        -l walltime=${WALLTIME} \
        -l filesystems=${FILESYS} \
        -A ${ACCOUNT} \
        -q ${QUEUE} \
        -v NODES=${NODES} \
        "${JOBSCRIPT}"
done