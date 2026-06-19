#!/usr/bin/env python3
import argparse
from training.train import train
from utils.config import Config


def main():
    parser = argparse.ArgumentParser(description='NBGo: 9x9 Go AI with MCTS+NN')
    parser.add_argument('--epochs', type=int, default=None, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--simulations', type=int, default=None, help='MCTS模拟次数')
    parser.add_argument('--workers', type=int, default=None, help='并行对弈进程数')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID (-1 for CPU)')
    parser.add_argument('--resume', type=str, default=None, help='从检查点恢复训练')

    args = parser.parse_args()

    config = Config()

    if args.epochs is not None:
        config.epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.lr is not None:
        config.lr = args.lr
    if args.simulations is not None:
        config.n_simulations = args.simulations
    if args.workers is not None:
        config.n_workers = args.workers

    print("=" * 50)
    print("NBGo - 9x9 Go AI")
    print("=" * 50)
    print(f"Board: {config.board_size}x{config.board_size}")
    print(f"Network: ResNet-{config.num_res_blocks}, {config.num_channels} channels")
    print(f"MCTS simulations: {config.n_simulations}")
    print(f"Workers: {config.n_workers}")
    print(f"Epochs: {config.epochs}")
    print(f"Batch size: {config.batch_size}")
    print(f"Learning rate: {config.lr}")
    print("=" * 50)

    train(config)


if __name__ == '__main__':
    main()
