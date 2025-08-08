# dataset_c4_stream.py
import torch, itertools, random
from datasets import load_dataset
from torch.utils.data import IterableDataset, DataLoader
from transformers import AutoTokenizer

import ezpz
RANK = ezpz.get_rank()
WORLD_SIZE = ezpz.get_world_size()

class StreamingC4Iterable(IterableDataset):
    """
    把 C4 文本流式转换成定长 token block。
    每个样本格式:
        dict(input_ids=LongTensor[L], labels=LongTensor[L])
    """
    def __init__(
        self,
        tokenizer: AutoTokenizer,
        split: str = "train",
        subset: str = "en",
        seq_len: int = 4096,
        buffer_size: int = 2048,
        seed: int = 42,
    ):
        self.tokenizer, self.seq_len = tokenizer, seq_len
        # ---- 1. 载入 & 随机打乱 --------------------------------------------------
        ds = load_dataset(
            "/home/zhenghao_zhao/datasets/c4", name="default", split="train", streaming=True,# trust_remote_code=True
        )  #  [oai_citation:0‡Hugging Face](https://huggingface.co/docs/datasets/en/stream?utm_source=chatgpt.com)
        ds = ds.shuffle(seed=seed, buffer_size=100_000)

        # ---- 2. 分布式切分：每个 rank 读不同 shard ---------------------------------
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world, rank = torch.distributed.get_world_size(), torch.distributed.get_rank()
            ds = ds.shard(num_shards=world, index=rank)
        self.ds_iterable = ds
        self.buffer_size = buffer_size

    def _token_stream(self):
        """把文本按行转成 token 并持续输出"""
        for ex in self.ds_iterable:
            # AllenAI/C4 的主要字段名就是 'text'
            for t in self.tokenizer.encode(
                ex["text"], add_special_tokens=False
            ):
                yield t
            # 在句子末尾补一个 eos；也可以用 bos+eos
            yield self.tokenizer.eos_token_id

    def __iter__(self):
        # 一个生成器线程安全；多 worker 下每个 worker 都会各自迭代
        token_iter = self._token_stream()
        buffer = []
        for tok in token_iter:
            buffer.append(tok)
            if len(buffer) >= self.seq_len + 1:
                # 拆块：input = x[0:-1]，label = x[1:]
                chunk = buffer[: self.seq_len + 1]
                buffer = buffer[self.seq_len + 1 :]
                yield {
                    "input_ids": torch.tensor(chunk[:-1], dtype=torch.long),
                    "labels": torch.tensor(chunk[1:], dtype=torch.long),
                }

def collate_batch(batch, pad_id):
    # batch 内部长度相同，这里只做 stack；若动态长度可改成 pad_sequence
    return {
        k: torch.stack([example[k] for example in batch], dim=0).pin_memory()
        for k in batch[0]
    }

def get_c4_dataset(
    model_name="meta-llama/Meta-Llama-3-8B",
    batch_size=4,
    seq_len=4096,
    num_workers=4,
):
    # tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir="/home/zhenghao_zhao/tools/llama3_tokenizer",  # ← 指定下载目录
        use_fast=True,
        local_files_only=True
    )
    # tokenizer.save_pretrained("/home/zhenghao_zhao/tools/llama3_tokenizer")
    tokenizer.pad_token = tokenizer.eos_token  # Llama 没有显式 pad，可用 eos 占位

    dataset = StreamingC4Iterable(tokenizer, seq_len=seq_len)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=lambda x: collate_batch(x, tokenizer.pad_token_id),
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    return loader

from datasets import load_dataset
import torch

def build_streaming_c4_loader(
    batch_size: int,
    seq_len: int,
    tp_size: int = 1,
    buffer_size: int = 2048,
    seed: int = 42,
    subset: str = "en",
):

    # ---- 0. 读取分布式环境信息 ----------------------------------------------
    tp_rank  = RANK % tp_size            # ← 你的张量并行维度
    dp_ranks = [r for r in range(WORLD_SIZE) if r % tp_size == tp_rank]

    dp_group  = torch.distributed.new_group(dp_ranks)
    dp_rank   = torch.distributed.get_rank(group=dp_group)
    dp_size   = torch.distributed.get_world_size(group=dp_group)

    # ---- 1. 流式加载 C4 -------------------------------------------------------
    ds = load_dataset(
        "/home/zhenghao_zhao/datasets/c4",
        name="default",
        split="train",
        streaming=True,
        # trust_remote_code=True,
    )
    # 先打乱（基于缓冲池）；然后再切 shard，保证各 DP rank 不重复
    ds = ds.shuffle(seed=seed, buffer_size=100_000)
    ds = ds.shard(num_shards=dp_size, index=dp_rank)   # ⭐ 关键一步  [oai_citation:0‡Hugging Face](https://huggingface.co/docs/datasets/stream?utm_source=chatgpt.com)

    # ---- 2. 构造 token-stream → 固定长度块 ------------------------------------
    from transformers import AutoTokenizer
    # tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")
    tokenizer = AutoTokenizer.from_pretrained(
        "meta-llama/Meta-Llama-3-8B",
        cache_dir="/home/zhenghao_zhao/tools/llama3_tokenizer",  # ← 指定下载目录
        use_fast=True,
        local_files_only=True
    )
    tokenizer.pad_token = tokenizer.eos_token

    def token_block_iter():
        buf = []
        for ex in ds:                                # ds 已经是本 rank 独享的数据流
            buf.extend(tokenizer.encode(ex["text"], add_special_tokens=False))
            buf.append(tokenizer.eos_token_id)
            while len(buf) >= seq_len + 1:
                chunk = buf[: seq_len + 1]
                buf = buf[seq_len + 1 :]
                yield {
                    "input_ids": torch.tensor(chunk[:-1], dtype=torch.long),
                    "labels": torch.tensor(chunk[1:], dtype=torch.long),
                }

    # ---- 3. 包装成 IterableDataset & DataLoader ------------------------------
    class C4Iterable(torch.utils.data.IterableDataset):
        def __iter__(self): return token_block_iter()

    loader = torch.utils.data.DataLoader(
        C4Iterable(),
        batch_size=batch_size,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )
    return loader

import torch
from torch.utils.data import DistributedSampler, DataLoader
from datasets import load_dataset

def build_dataloader(batch_size, seq_len, tp_size=1, seed=42):
    # ---- 1. 数据 --------------------------------------------------------------
    # dset = load_dataset("allenai/c4", "en", split="train", streaming=False)
    dset = load_dataset(
        "/home/zhenghao_zhao/datasets/c4",
        name="default",
        split="train",
        streaming=False,
    )
    dset = dset.shuffle(seed=seed)                     # Map style → 支持 shuffle

    # ---- 2. 并行维度划分 -------------------------------------------------------
    # world_size  = torch.distributed.get_world_size()
    # global_rank = torch.distributed.get_rank()

    tp_rank  = RANK % tp_size
    dp_ranks = [r for r in range(WORLD_SIZE) if r % tp_size == tp_rank]

    dp_group  = torch.distributed.new_group(dp_ranks)
    dp_rank   = torch.distributed.get_rank(group=dp_group)
    dp_size   = torch.distributed.get_world_size(group=dp_group)

    # ---- 3. Sampler 只按 DP 维度切 --------------------------------------------
    sampler = DistributedSampler(
        dset,
        num_replicas=dp_size,
        rank=dp_rank,
        shuffle=True,
        seed=seed,
        drop_last=True,                # 保证每 rank 样本数一致
    )

    # ---- 4. DataLoader --------------------------------------------------------
    loader = DataLoader(
        dset, batch_size=batch_size, sampler=sampler,
        num_workers=4, pin_memory=True, persistent_workers=True
    )
    return loader

# quick sanity-check
if __name__ == "__main__":
    dl = get_c4_dataset(batch_size=2, seq_len=128, num_workers=2)
    for step, batch in enumerate(dl):
        print({k: v.shape for k, v in batch.items()})
        if step == 1:
            break