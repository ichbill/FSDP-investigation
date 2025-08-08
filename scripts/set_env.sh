#! /bin/bash -x 

export HTTP_PROXY=http://proxy.alcf.anl.gov:3128
export HTTPS_PROXY=http://proxy.alcf.anl.gov:3128
export http_proxy=http://proxy.alcf.anl.gov:3128

module restore
module unload oneapi mpich
module use /soft/compilers/oneapi/2025.1.3/modulefiles
module use /soft/compilers/oneapi/nope/modulefiles
module add mpich/nope/develop-git.6037a7a
export A21_SDK_PTIROOT_OVERRIDE=/home/cchannui/debug5/pti-gpu-test/tools/pti-gpu/d5c2e2e
module add oneapi/public/2025.1.3

module load cmake
unset CMAKE_ROOT

echo $LD_LIBRARY_PATH | tr ':' '\n' | grep -i pti

source /opt/aurora/24.347.0/spack/unified/0.9.2/install/linux-sles15-x86_64/gcc-13.3.0/miniforge3-24.3.0-0-gfganax/bin/activate
conda activate /lus/flare/projects/datasets/softwares/envs/torchtitan_pytorch_2p8_oneapi_2025p1p3_pti_0p10p3_python3p10p14_artifact_3392400708

export PYTHONUNBUFFERED=1
export CCL_PROCESS_LAUNCHER=pmix
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export FI_MR_CACHE_MONITOR=kdreg2

WORK_DIR=/home/zhenghao_zhao/baselines/mmm
TITAN_REPO=${WORK_DIR}/torch_titan_06.30.2025/torchtitan
trainpy=${WORK_DIR}/src/mmm/examples/llama3_fsdp2.py

export CCL_AFFINITY=1,9,17,25,33,41,53,61,69,77,85,93
export CPU_BIND="verbose,list:2-8:10-16:18-24:26-32:34-40:42-48:54-60:62-68:70-76:78-84:86-92:94-100"
export NUMEXPR_MAX_THREADS=7
export OMP_NUM_THREADS=7
export CCL_SCHED_DISABLE=1

DATE_TAG=$(date "+%Y%m%d_%H%M%S")

DTAG=$(date "+%Y%m%d_%H%M%S") N=2 PPN=12; \
    MASTER_ADDR=$(ip -4 a show hsn0 | awk '/inet /{print $2}' | cut -d/ -f1)
    MASTER_PORT=29535
    WORLD_SIZE=$(( N*PPN ))
    TORCH_CPP_LOG_LEVEL1=INFO TORCH_LOGS1=+all \
    MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT \
    CCL_LOG_LEVEL=ERROR CCL_WORKER_AFFINITY=${CCL_AFFINITY}  \
    WORLD_SIZE=$WORLD_SIZE PYTHONPATH=${TITAN_REPO}:$PYTHONPATH \
    /usr/bin/timeout 100m mpiexec --no-vni -n $(( N*PPN )) -ppn $PPN --cpu-bind ${CPU_BIND} \
    bash -c "RANK=\$PALS_RANKID LOCAL_RANK=\$PALS_LOCAL_RANKID python ${trainpy} --tp 4 --epochs 5 --batch-size 2 --dim=4096 --n-kv-heads 8 --accum-steps 8" 2>&1 


mpiexec --verbose --envall -n 24 -ppn 12 \
        --hostfile /var/spool/pbs/aux/6895877.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov \
        --cpu-bind depth -d 8 --no-vni \
        python3 -m mmm.examples.llama3_fsdp_tp_c4_tidy \
        --tp 4 --epochs 5 --batch-size 2 --dim=4096 --n-kv-heads 8 --accum-steps 8