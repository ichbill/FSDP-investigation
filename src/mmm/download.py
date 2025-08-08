from datasets import Dataset, load_dataset
from datasets.distributed import split_dataset_by_node
from typing import Any, Callable, Dict, List, Optional
from dataclasses import dataclass
# logger = ezpz.get_logger(__name__)


from datasets import load_dataset

# Load a small subset to save
dataset = load_dataset("allenai/c4", name="en", split="train", cache_dir="/home/zhenghao_zhao/datasets/c4")

# Save it to local disk
# dataset.save_to_disk("~/baselines/mmm/data/c4downloaded")

# def _load_c4_dataset(dataset_path: str):
#     """Load C4 dataset from local or remote path."""
#     return load_dataset(dataset_path, name='en', split='train', cache_dir="data/c4")


# def _process_c4_text(sample: Dict[str, Any]) -> str:
#     """Process C4 dataset sample text."""
#     return sample['text']


# @dataclass
# class DatasetConfig:
#     path: str
#     loader: Callable
#     text_processor: Callable


# # Add your dataset here here - more information at docs/datasets.md
# DATASETS = {
#     'c4': DatasetConfig(
#         path='allenai/c4',
#         loader=_load_c4_dataset,
#         text_processor=_process_c4_text,
#     ),
#     'c4_test': DatasetConfig(
#         path='tests/assets/c4_test',
#         loader=lambda path: load_dataset(path, split='train'),
#         text_processor=_process_c4_text,
#     ),
# }
