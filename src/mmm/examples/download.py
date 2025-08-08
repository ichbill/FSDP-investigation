# Based on: https://github.com/pytorch/examples/blob/master/mnist/main.py
import argparse
# import os
# from pathlib import Path
# import time

# import ezpz
# from ezpz.history import WANDB_DISABLED
import torch
# import torch.distributed as dist
# from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
# from torch.distributed.fsdp import MixedPrecision
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.optim as optim
# from torch.optim.lr_scheduler import StepLR

from mmm import PROJECT_ROOT
# from mmm.models import summarize_model

from typing import Optional
from pathlib import Path
from torchvision import datasets, transforms
import torch

def get_mnist(
    train_batch_size: int = 128,
    test_batch_size: int = 128,
    outdir: Optional[str | Path] = None,
    num_workers: int = 1,
    download: bool = True,
    shuffle: bool = False,
    pin_memory: bool = True,
) -> dict:
    outdir = Path(outdir) if outdir is not None else Path("outputs")
    datadir = outdir.joinpath('data', 'mnist')
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Always allow download on single-rank
    dataset1 = datasets.MNIST(
        datadir.as_posix(),
        train=True,
        download=download,
        transform=transform,
    )
    dataset2 = datasets.MNIST(
        datadir.as_posix(),
        train=False,
        download=False,
        transform=transform,
    )

    common_kwargs = {
        'pin_memory': pin_memory,
        'shuffle': shuffle,
        'num_workers': num_workers,
    }

    train_loader = torch.utils.data.DataLoader(
        dataset1, batch_size=train_batch_size, **common_kwargs
    )
    test_loader = torch.utils.data.DataLoader(
        dataset2, batch_size=test_batch_size, **common_kwargs
    )

    return {
        'train': {
            'data': dataset1,
            'loader': train_loader,
            'sampler': None,
        },
        'test': {
            'data': dataset2,
            'loader': test_loader,
            'sampler': None,
        },
    }



def fsdp_main(args: argparse.Namespace) -> None:
    # rank = ezpz.setup_torch(
    #     backend=os.environ.get('BACKEND', 'DDP'),
    # )
    # # DEVICE = ezpz.get_torch_device()
    # if ezpz.get_rank() == 0 and not os.environ.get('WANDB_DISABLED', False):
    #     try:
    #         import wandb
    #     except Exception as e:
    #         logger.exception('Failed to import wandb')
    #         raise e
    #     run = ezpz.setup_wandb(project_name='mmm')
    #     assert run is not None and run is wandb.run
    #     wandb.run.config.update({**vars(args)})

    # data = prepare_data()
    # from mmm.data.vision import get_mnist

    data = get_mnist(
        outdir=PROJECT_ROOT.joinpath('data', 'MNIST'),
        train_batch_size=args.batch_size,
        test_batch_size=args.test_batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=1,
    )
    train_loader = data['train']['loader']
    test_loader = data['test']['loader']

    tmp = prepare_model_optimizer_and_scheduler(args)
    model = tmp['model']
    optimizer = tmp['optimizer']
    scheduler = tmp['scheduler']

    history = ezpz.History()
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_metrics = train(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            epoch=epoch,
            sampler=data['train']['sampler'],
        )
        test_metrics = test(model, test_loader)
        scheduler.step()
        logger.info(history.update({**train_metrics, **test_metrics}))

    logger.info(
        ' '.join(
            [
                f'{args.epochs + 1} epochs took',
                f'{time.perf_counter() - start:.1f}s',
            ]
        )
    )
    dist.barrier()

    if args.save_model:
        dist.barrier()  # wait for slowpokes
        states = model.state_dict()
        if rank == 0:
            torch.save(states, 'mnist_cnn.pt')

    if rank == 0:
        dataset = history.finalize(run_name='mmm-fsdp', dataset_fname='train')
        logger.info(f'{dataset=}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='PyTorch MNIST Example using FSDP'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=64,
        metavar='N',
        help='input batch size for training (default: 64)',
    )
    parser.add_argument(
        '--dtype',
        type=str,
        default='bf16',
        metavar='D',
        help='Datatype for training (default=bf16).',
    )
    parser.add_argument(
        '--test-batch-size',
        type=int,
        default=1000,
        metavar='N',
        help='input batch size for testing (default: 1000)',
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=10,
        metavar='N',
        help='number of epochs to train (default: 10)',
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=1e-3,
        metavar='LR',
        help='learning rate (default: 1e-3)',
    )
    parser.add_argument(
        '--gamma',
        type=float,
        default=0.7,
        metavar='M',
        help='Learning rate step gamma (default: 0.7)',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=1,
        metavar='S',
        help='random seed (default: 1)',
    )
    parser.add_argument(
        '--save-model',
        action='store_true',
        default=False,
        help='For Saving the current Model',
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    torch.manual_seed(args.seed)
    fsdp_main(args=args)
