import os
import argparse
import logging
from pathlib import Path
from time import perf_counter
from dataclasses import asdict

import ezpz  # thin wrapper utilities used by original script

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision, ShardingStrategy
)
from torch.distributed._tensor import Shard, Replicate
from torch.distributed.tensor.parallel import (
    parallelize_module,
    ColwiseParallel,
    RowwiseParallel,
    PrepareModuleInput,
    SequenceParallel,
)

from mmm.models import summarize_model
from mmm.models.llama3 import Transformer, ModelArgs  # ▶ NEW ◀
from mmm.data.text import get_random_dataset, get_hf_data

# from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
# from torch.distributed.fsdp.sharded_optimizer import ShardedAdamW
from contextlib import nullcontext

from mmm.data import build_hf_data_loader, build_tokenizer
from mmm.data.hf_datasets_torchtitan import build_hf_dataloader
from mmm.models import model_name_to_tokenizer

from mmm.data.llama_scratch import get_c4_dataset, build_streaming_c4_loader, build_dataloader

logging.getLogger("datasets").setLevel(logging.ERROR)
logger = ezpz.get_logger(__name__)


# -----------------------------------------------------------------------------
# Argument parsing
# -----------------------------------------------------------------------------
def check_nans(model, stage="forward"):
    for name, p in model.named_parameters():
        if torch.isnan(p).any():
            logger.error(f"[{stage}] NaN in param {name}")
            return True
        if p.grad is not None and torch.isnan(p.grad).any():
            logger.error(f"[{stage}] NaN in grad {name}")
            return True
    return False

def parse_args():
    parser = argparse.ArgumentParser(description="2-D Parallel Training (Llama 3)")

    # Model hyper-parameters (largely compatible with Llama 3-7B & Llama 3-8B)
    parser.add_argument("--dim", type=int, default=4096)  # hidden size
    parser.add_argument("--n-layers", type=int, default=32)
    parser.add_argument("--n-heads", type=int, default=32)
    parser.add_argument("--n-kv-heads", type=int, default=4)
    parser.add_argument("--multiple-of", type=int, default=256)
    parser.add_argument("--ffn-dim-multiplier", type=float, default=None)
    parser.add_argument("--norm-eps", type=float, default=1e-5)
    parser.add_argument("--rope-scaling", type=float, default=None, help="NTK RoPE scaling factor (optional, Llama 3)")

    # Data + training
    parser.add_argument("--vocab-size", type=int, default=32_000)  # Llama 3 BPE vocab
    parser.add_argument("--seq-length", type=int, default=4_096)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--dataset-size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dataset", type=str, default="c4", help="HF dataset name or 'random'")

    # Parallelism
    parser.add_argument("--tp", type=int, default=2, help="Tensor parallel degree per host")
    parser.add_argument("--seed", type=int, default=None)

    parser.add_argument('--wandb_name', type=str, default="mmm-llama3", help='WandB run name')
    parser.add_argument("--accum-steps", type=int, default=16, help="Gradient accumulation steps")

    return parser.parse_args()


# -----------------------------------------------------------------------------
# Tensor-Parallel recipe (unchanged)
# -----------------------------------------------------------------------------

def parallelize(model: nn.Module, device_mesh: DeviceMesh) -> nn.Module:
    tp_mesh = device_mesh["tp"]
    dp_mesh = device_mesh["dp"]

    model.init_weights()

    # Embed / norm / output mapping
    model = parallelize_module(
        model,
        tp_mesh,
        {
            "tok_embeddings": RowwiseParallel(input_layouts=Replicate(), output_layouts=Shard(1)),
            "norm": SequenceParallel(),
            "output": ColwiseParallel(input_layouts=Shard(1), output_layouts=Replicate()),
        },
    )

    # Per-layer TP layout
    for _, block in enumerate(model.layers.values()):
        layer_tp_plan = {
            "attention_norm": SequenceParallel(),
            "attention": PrepareModuleInput(input_layouts=(Shard(1), None), desired_input_layouts=(Replicate(), None)),
            "attention.wq": ColwiseParallel(),
            "attention.wk": ColwiseParallel(),
            "attention.wv": ColwiseParallel(),
            "attention.wo": RowwiseParallel(output_layouts=Shard(1)),
            "ffn_norm": SequenceParallel(),
            "feed_forward": PrepareModuleInput(input_layouts=(Shard(1),), desired_input_layouts=(Replicate(),)),
            "feed_forward.w1": ColwiseParallel(),
            "feed_forward.w2": RowwiseParallel(output_layouts=Shard(1)),
            "feed_forward.w3": ColwiseParallel(),
        }

        # GQA head partitioning
        attn = block.attention
        attn.n_heads //= tp_mesh.size()
        attn.n_kv_heads //= tp_mesh.size()

        parallelize_module(block, tp_mesh, layer_tp_plan)

    sharded_model = FSDP(
        model,
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            cast_forward_inputs=True,
            reduce_dtype=torch.float32,
        ),
        device_mesh=dp_mesh,
        # auto_wrap_policy=auto_wrap,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        # limit_all_gathers=True,
        # forward_prefetch=False,
    )

    logger.info("Model after parallelization:\n%s", sharded_model)
    return sharded_model


# -----------------------------------------------------------------------------
# Training loop
# -----------------------------------------------------------------------------

def train(args: argparse.Namespace):
    _ = ezpz.setup_torch("DDP", tensor_parallel_size=args.tp, seed=args.seed)
    world_size = ezpz.get_world_size()
    assert world_size % args.tp == 0, "WORLD_SIZE must be divisible by TP"

    if args.tp == 1:
        device_mesh = DeviceMesh(str(ezpz.get_torch_device()),
                                list(range(world_size)),
                                mesh_dim_names=("dp",))  # single axis
    else:
        dpsize = world_size // args.tp
        device_mesh = init_device_mesh(
            str(ezpz.get_torch_device()),
            (dpsize, args.tp),
            mesh_dim_names=("dp", "tp"),
        )
    logger.info("Device mesh created: %s", device_mesh)

    # -------------------- Model config --------------------
    allowed = set(ModelArgs.__annotations__.keys())
    config = {
        "dim": args.dim,
        "n_layers": args.n_layers,
        "n_heads": args.n_heads,
        "n_kv_heads": args.n_kv_heads,
        "vocab_size": args.vocab_size,
        "multiple_of": args.multiple_of,
        "ffn_dim_multiplier": args.ffn_dim_multiplier,
        "norm_eps": args.norm_eps,
        # "rope_theta": args.rope_theta,
        "max_seq_len": args.seq_length,
        "max_batch_size": args.batch_size,
        "depth_init": True,
    }
    config = {k: v for k, v in config.items() if k in allowed and v is not None}

    config = ModelArgs(**config)
    logger.info("ModelArgs: %s", config)

    # -------------------- Logging (wandb) --------------------
    if ezpz.get_rank() == 0 and not os.environ.get("WANDB_DISABLED", False):
        import wandb

        run = ezpz.setup_wandb(project_name="mmm.examples.vit")
        assert run is wandb.run
        run.name = args.wandb_name
        wandb.run.config.update(asdict(config))
        wandb.run.config.update({**vars(args)}, allow_val_change=True)  # type:ignore
        wandb.run.config.update(vars(args), allow_val_change=True)

    # -------------------- Build model --------------------
    device_id = f"{ezpz.get_torch_device(as_torch_device=False)}:{ezpz.get_local_rank()}"
    model = Transformer.from_model_args(config)
    logger.info("Model summary (depth=2):\n%s", summarize_model(model, depth=2))

    model.to(device_id)
    if args.tp == 1:
        model = FSDP(
            model,
            mixed_precision=MixedPrecision(
                param_dtype=torch.bfloat16,
                cast_forward_inputs=True,
                reduce_dtype=torch.float32,
            ),
            device_mesh=device_mesh,   # a 1-D mesh with all ranks
        )
    else:
        model = parallelize(model, device_mesh)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, foreach=True)

    # -------------------- Data --------------------
    if args.dataset == "random":
        data = get_random_dataset(batch_size=args.batch_size, vocab_size=args.vocab_size, seq_length=args.seq_length, size=args.dataset_size, tp_size=args.tp)
        dataloader = data["dataloader"]
    else:
        # data = get_hf_data()
        # dataloader = data.get_data_loader()
        if world_size > 1:  # use DistributedSampler when > 1 device
            tp_size = args.tp
            tp_rank = ezpz.get_rank() % tp_size
            dp_ranks = [r for r in range(world_size) if r % tp_size == tp_rank]
            dp_group = torch.distributed.new_group(dp_ranks)
            dp_rank  = torch.distributed.get_rank(group=dp_group)
            dp_size  = torch.distributed.get_world_size(group=dp_group)

        # build tokenizer
        tokenizer_type = model_name_to_tokenizer["llama3"]
        tokenizer = build_tokenizer(
            tokenizer_type, "/lus/flare/projects/datasets/softwares/envs/torch_titan_06.30.2025/tokenizer/test_tiktoken.model"
        )
        # build data loader
        logger.info(f"device mesh size: {device_mesh['dp'].size()}, local rank: {device_mesh['dp'].get_local_rank()}")
        logger.info(f"world size: {world_size}, rank: {ezpz.get_rank()}")

        dataloader = build_hf_data_loader(
            dataset_name = "c4",
            dataset_path = "/home/zhenghao_zhao/datasets/c4", # job_config.training.dataset_path,
            batch_size = args.batch_size,
            seq_len = args.seq_length,
            rank = device_mesh["dp"].get_local_rank(),  # dp rank
            world_size = device_mesh["dp"].size(),  # dp size      
            tokenizer = tokenizer,      
        )
        
        # dataloader = get_c4_dataset(seq_len=args.seq_length,
        #                       batch_size=args.batch_size,
        #                       num_workers=2,)
        # dataloader = build_streaming_c4_loader(
        #     batch_size=args.batch_size,
        #     seq_len=args.seq_length,
        #     tp_size=args.tp,
        #     # buffer_size=2048,
        #     # seed=args.seed,
        # )

    # -------------------- Train --------------------
    model.train()
    history = ezpz.History()
    device = ezpz.get_torch_device(as_torch_device=False)    

    iter_idx = 0                     # 全局 optimiser step 计数
    accum_steps = args.accum_steps   # 梯度累积步数

    logger.info("Starting training …")

    device_type = str(ezpz.get_torch_device(as_torch_device=False))

    # for epoch in range(args.epochs):
    #     # data["dataloader"].sampler.set_epoch(epoch)
    #     logger.info("Epoch %d – %d batches (micro), %d iters (macro)",
    #                 epoch, len(dataloader), len(dataloader)//accum_steps)
    #     t_epoch = perf_counter()

    #     for step, batch in enumerate(dataloader):
    #         is_first_micro = (step %  accum_steps == 0)
    #         is_last_micro  = ((step + 1) % accum_steps == 0)

    #         if is_first_micro:                 # begin timing the new iteration
    #             t_iter_start = perf_counter()

    #         # -------------------------------------------------- forward & backward
    #         ctx = model.no_sync() if not is_last_micro else nullcontext()
    #         with ctx:
    #             if args.dataset == "random":
    #                 ids = (batch["input_ids"] if isinstance(batch, dict) else batch
    #                     ).to(device, dtype=torch.long)

    #                 logits = model(ids[:, :-1])
    #                 loss   = F.cross_entropy(
    #                             logits.reshape(-1, logits.size(-1)),
    #                             ids[:, 1:].reshape(-1)
    #                         ) / accum_steps
    #             else:
    #                 input_ids, labels = batch["input_ids"], batch["labels"]
                   
    #                 input_ids = input_ids.to(device_type)
    #                 labels = labels.to(device_type)
    #                 logger.info(f"Batch {step}: input_ids shape {input_ids.shape}, labels shape {labels.shape}")

    #                 logits = model(input_ids)
    #                 loss   = F.cross_entropy(
    #                             logits.reshape(-1, logits.size(-1)),
    #                             labels.reshape(-1)
    #                         ) / accum_steps
    #             loss.backward()

    #         # -------------------------------------------------- step on last micro
    #         if is_last_micro:
    #             optimizer.step()
    #             optimizer.zero_grad(set_to_none=True)
    #             iter_idx += 1

    #             t_iter_end = perf_counter()
    #             metrics = history.update({
    #                 "train/epoch": epoch,
    #                 "train/iter" : iter_idx,                         # optimiser step
    #                 "train/loss" : loss.item() * accum_steps,        # real loss
    #                 "train/dt"   : t_iter_end - t_iter_start,        # full window
    #             })
    #             logger.info(metrics.replace("train/", ""))

    #     logger.info(
    #         history.update(
    #             {
    #                 'train/epoch': epoch + 1,
    #                 'train/epoch_time': perf_counter() - t_epoch,
    #             }
    #         ).replace('train/', '')
    #     )
    for epoch in range(args.epochs):

        # dataloader.sampler.set_epoch(epoch)  # 若使用 DistributedSampler，可解注
        t_epoch = perf_counter()

        data_iter = iter(dataloader)          # ←—— ① 显式获取迭代器
        step = 0                              # micro-batch 计数（替代 enumerate）

        while True:                           # ←—— ② 手动 next()
            try:
                batch = next(data_iter)
                if args.dataset == "random":
                    ids = (batch["input_ids"] if isinstance(batch, dict) else batch).to(device, dtype=torch.long)
                    input_ids = ids[:, :-1]
                    labels = ids[:, 1:]
                
                else:
                    input_ids, labels = batch
                    # input_ids, labels = batch["input_ids"], batch["labels"]
                    # 仅在调试时用，千万别开在正式训练循环里
                    # with torch.no_grad():
                    #     tmin = input_ids.min().item()
                    #     tmax = input_ids.max().item()

                    # tp_size     = device_mesh["tp"].size() if args.tp > 1 else 1
                    # tp_rank     = device_mesh["tp"].get_local_rank() if args.tp > 1 else 0
                    # local_start = args.vocab_size // tp_size * tp_rank
                    # local_end   = local_start + vocab // tp_size

                    # assert local_start <= tmin and tmax < local_end, \
                    #     f"rank{tp_rank}: token id {tmax} out of [{local_start}, {local_end})"
                    # logger.info(f"Batch {step}: input_ids type {type(input_ids)}, labels type {type(labels)}")
                    # continue
                    input_ids = input_ids.to(device_type)
                    labels = labels.to(device_type)
                    logger.info(f"Batch {step}: input_ids shape {input_ids.shape}, labels shape {labels.shape}")
            except StopIteration:
                break                         # 一个 epoch 结束

            is_first_micro = (step % accum_steps == 0)
            is_last_micro  = ((step + 1) % accum_steps == 0)

            if is_first_micro:
                t_iter_start = perf_counter()

            # -------------------------- forward & backward ------------------------
            ctx = model.no_sync() if not is_last_micro else nullcontext()
            with ctx:
                # ids = (batch["input_ids"] if isinstance(batch, dict) else batch
                #     ).to(device, dtype=torch.long)

                logits = model(input_ids)
                loss   = F.cross_entropy(
                            logits.reshape(-1, logits.size(-1)),
                            labels.reshape(-1)
                        ) / accum_steps
                loss.backward()

            # -------------------------- optimiser step ----------------------------
            if is_last_micro:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                iter_idx += 1

                t_iter_end = perf_counter()
                metrics = history.update({
                    "train/epoch": epoch,
                    "train/iter" : iter_idx,
                    "train/loss" : loss.item() * accum_steps,
                    "train/dt"   : t_iter_end - t_iter_start,
                })
                logger.info(metrics.replace("train/", ""))

            step += 1                          # micro-batch 递增

        # ------------------------------ epoch summary -----------------------------
        logger.info(
            history.update({
                "train/epoch": epoch + 1,
                "train/epoch_time": perf_counter() - t_epoch,
            }).replace("train/", "")
        )

    if ezpz.get_rank() == 0:
        history.finalize(run_name="llama3_tp_fsdp", dataset_fname="train", warmup=0.05, plot=False)
        logger.info("Training complete – history saved.")


# -----------------------------------------------------------------------------
# Main entry point
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    train(parse_args())
