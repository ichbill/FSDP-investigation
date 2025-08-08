"""
mmm/data/text.py
"""

from itertools import chain
import torch

from torch.utils.data import DataLoader, Dataset, IterableDataset

import ezpz
RANK = ezpz.get_rank()
WORLD_SIZE = ezpz.get_world_size()

from torch.utils.data.distributed import DistributedSampler

# class RandomTokenDataset(Dataset):
#     def __init__(self, vocab_size: int, seq_length: int):
#         self.vocab_size = vocab_size
#         self.seq_length = seq_length
#         self.tokens = torch.randint(
#             self.vocab_size,
#             size=(len(self), self.seq_length + 1),
#             # Set a seed to make this toy dataset the same on each rank
#             # Fabric will add a `DistributedSampler` to shard the data
#             # correctly
#             generator=torch.Generator().manual_seed(42),
#         )

#     def __len__(self) -> int:
#         # return 128
#         return 2048

#     def __getitem__(self, item: int):
#         return self.tokens[item]

class RandomTokenDataset(Dataset):
    def __init__(self, vocab_size: int, seq_length: int, size: int = 2048):
        g = torch.Generator().manual_seed(42)             # 所有 rank 保证一样
        self.tokens = torch.randint(vocab_size,
                                    (size, seq_length + 1),
                                    generator=g)

    def __len__(self):  return self.tokens.size(0)
    def __getitem__(self, idx):  return self.tokens[idx]


# def shift_collate(batch):
#     # batch: List[tensor(seq_len+1)]
#     batch = torch.stack(batch)            # [B, L+1]
#     return {
#         "input_ids": batch[:, :-1],       # [B, L]
#         "labels":    batch[:, 1:]         # [B, L]
#     }


class ConstantLengthDataset(IterableDataset):
    def __init__(
        self,
        tokenizer,
        dataset,
        seq_length=1024,
        num_of_sequences=1024,
        chars_per_token=3.6,
    ):
        self.tokenizer = tokenizer
        self.concat_token_id = tokenizer.eos_token_id
        self.dataset = dataset
        self.seq_length = seq_length
        self.input_characters = seq_length * chars_per_token * num_of_sequences

    def __iter__(self):
        iterator = iter(self.dataset)
        more_examples = True
        while more_examples:
            buffer, buffer_len = [], 0
            while True:
                if buffer_len >= self.input_characters:
                    m = f'Buffer full: {buffer_len}>={self.input_characters:.0f}'
                    print(m)
                    break
                try:
                    m = f'Fill buffer: {buffer_len}<{self.input_characters:.0f}'
                    print(m)
                    buffer.append(next(iterator)['text'])
                    buffer_len += len(buffer[-1])
                except StopIteration:
                    iterator = iter(self.dataset)

            all_token_ids = []
            tokenized_inputs = self.tokenizer(buffer, truncation=False)
            for tokenized_input in tokenized_inputs['input_ids']:
                all_token_ids.extend(tokenized_input + [self.concat_token_id])

            for i in range(0, len(all_token_ids), self.seq_length):
                input_ids = all_token_ids[i : i + self.seq_length]
                if len(input_ids) == self.seq_length:
                    yield torch.tensor(input_ids)


def get_hf_dataset():
    def tokenize_function(examples):
        return tokenizer(
            examples['text'], padding='max_length', truncation=True
        )

    from transformers import AutoTokenizer
    from datasets import load_dataset

    tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-2-7B-hf')
    dataset = load_dataset(
        'eliplutchok/fineweb-small-sample'
    )  # , streaming=True)
    dataset = dataset.with_format('torch')

    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    return tokenized_datasets


# def get_dataloader(batch_size):
#     # tokenized_datasets = get_dataset()
#     train_dataset = tokenized_datasets['train']
#
#     def collate_tokenize(data):
#         text_batch = [element['text'] for element in data]
#         tokenized = tokenizer(
#             text_batch, padding='longest', truncation=True, return_tensors='pt'
#         )
#         return tokenized
#
#     dataloader = DataLoader(
#         train_dataset, batch_size=batch_size, collate_fn=collate_tokenize
#     )
#
#     return dataloader


def get_random_dataset(
    batch_size: int, vocab_size: int, seq_length: int, size: int, tp_size: int = 1
) -> dict:
    from mmm.data.text import RandomTokenDataset

    dset = RandomTokenDataset(vocab_size=vocab_size, seq_length=seq_length, size=size)

    if WORLD_SIZE > 1:  # use DistributedSampler when > 1 device
        tp_size = tp_size
        tp_rank = RANK % tp_size
        dp_ranks = [r for r in range(WORLD_SIZE) if r % tp_size == tp_rank]
        dp_group = torch.distributed.new_group(dp_ranks)
        dp_rank  = torch.distributed.get_rank(group=dp_group)
        dp_size  = torch.distributed.get_world_size(group=dp_group)

        sampler = DistributedSampler(
            dset,
            num_replicas=dp_size,
            rank=dp_rank,
            shuffle=True
        )
    else:
        sampler = None
    train_loader = DataLoader(  # type:ignore
        dset, batch_size=batch_size, sampler=sampler, shuffle=False, pin_memory=True
    )

    return {
        'dataset': dset,
        'dataloader': train_loader,
    }


def get_hf_data(dataset_repo: str = '/home/zhenghao_zhao/datasets/c4'):
    from mmm.data.llama import LlamaDataLoader

    llama_data_loader = LlamaDataLoader(dataset_repo=dataset_repo)
    return llama_data_loader


# Main data processing function that will concatenate all texts from our dataset and generate chunks of
# max_seq_length.
def group_texts(examples, max_seq_length):
    # Concatenate all texts.
    concatenated_examples = {
        k: list(chain(*examples[k])) for k in examples.keys()
    }
    total_length = len(concatenated_examples[list(examples.keys())[0]])
    # We drop the small remainder, and if the total_length < max_seq_length  we exclude this batch and return an empty dict.
    # We could add padding if the model supported it instead of this drop, you can customize this part to your needs.
    total_length = (total_length // max_seq_length) * max_seq_length
    # Split by chunks of max_len.
    result = {
        k: [
            t[i : i + max_seq_length]
            for i in range(0, total_length, max_seq_length)
        ]
        for k, t in concatenated_examples.items()
    }
    return result
