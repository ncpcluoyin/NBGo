#!/usr/bin/env python3
import glob
import os
import re
import time
import signal
import argparse
import numpy as np
import torch

import multiprocessing as mp

from model.network import AlphaGoZeroResNet
from training.replay_buffer import ReplayBuffer
from training.self_play import worker_fn
from training.train import compute_loss, evaluate
from utils.config import Config


def find_latest_checkpoint(checkpoint_dir: str) -> str | None:
    """自动查找最新检查点: interrupt.pth > epoch_N.pth > None"""
    interrupt = os.path.join(checkpoint_dir, "interrupt.pth")
    if os.path.exists(interrupt):
        return interrupt

    epoch_files = glob.glob(os.path.join(checkpoint_dir, "epoch_*.pth"))
    if not epoch_files:
        return None

    def extract_epoch(path: str) -> int:
        m = re.search(r'epoch_(\d+)\.pth', path)
        return int(m.group(1)) if m else 0

    return max(epoch_files, key=extract_epoch)


def save_buffer(buffer: ReplayBuffer, path: str):
    torch.save(list(buffer.buffer), path)


def load_buffer(path: str, capacity: int) -> ReplayBuffer:
    buffer = ReplayBuffer(capacity=capacity)
    data = torch.load(path, weights_only=False)
    buffer.extend(data)
    return buffer


def main():
    parser = argparse.ArgumentParser(description='NBGo: 无限训练脚本 (Ctrl+C 保存退出)')
    parser.add_argument('--simulations', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--games-per-worker', type=int, default=5)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--resume', type=str, default=None,
                        help='手动指定检查点路径 (留空则自动查找最新)')
    parser.add_argument('--eval-freq', type=int, default=20)
    parser.add_argument('--no-resume', action='store_true',
                        help='从头训练，忽略已有检查点')
    parser.add_argument('--print-board', action='store_true',
                        help='由 worker 0 打印每局棋盘 (每10步)')
    args = parser.parse_args()

    config = Config()
    config.n_simulations = args.simulations
    config.batch_size = args.batch_size
    config.n_workers = args.workers
    config.lr = args.lr
    config.eval_freq = args.eval_freq
    config.games_per_worker = args.games_per_worker

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)

    model = AlphaGoZeroResNet(
        board_size=config.board_size,
        num_res_blocks=config.num_res_blocks,
        in_channels=config.num_input_channels,
        channels=config.num_channels,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.l2_reg)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=list(config.lr_milestones), gamma=config.lr_decay
    )

    buffer = ReplayBuffer(capacity=config.buffer_capacity)
    start_epoch = 1

    if args.no_resume:
        resume_path = None
    elif args.resume:
        resume_path = args.resume
    else:
        resume_path = find_latest_checkpoint(config.checkpoint_dir)

    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        print(f"自动恢复: {resume_path} (epoch {ckpt['epoch']})")

        buf_path = resume_path.replace('.pth', '_buffer.pth')
        if os.path.exists(buf_path):
            buffer = load_buffer(buf_path, config.buffer_capacity)
            print(f"加载缓冲: {buf_path} ({len(buffer)} 条)")

    def save_model(path: str, ep: int):
        """保存完整检查点 (模型+优化器+调度器+缓冲)"""
        torch.save({
            'epoch': ep,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
        }, path)

    def save_clean(path: str, ep: int):
        """保存完整检查点 + 缓冲"""
        save_model(path, ep)
        buf_path = path.replace('.pth', '_buffer.pth')
        save_buffer(buffer, buf_path)

    interrupted = [False]

    def on_signal(sig, frame):
        if not interrupted[0]:
            print("\n收到中断信号，放弃当前epoch...")
        interrupted[0] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    print(f"设备: {device}")
    print(f"参数: {sum(p.numel() for p in model.parameters()):,}")
    print(f"MCTS模拟: {config.n_simulations}, Workers: {config.n_workers}")
    print(f"每worker对局: {config.games_per_worker}, 每epoch总对局: {config.n_workers * config.games_per_worker}")
    if start_epoch > 1:
        print(f"从 epoch {start_epoch} 继续")
    print("Ctrl+C 保存并退出\n")

    snapshot_path = os.path.join(config.checkpoint_dir, ".snapshot.pth")

    def launch_workers(print_board: bool):
        """启动所有自对弈工作进程，返回 (processes, queue, total_games)"""
        model_state = {k: v.cpu() for k, v in model.state_dict().items()}
        device_str = str(device)
        queue = mp.Queue()
        total = config.n_workers * config.games_per_worker
        procs = []
        for i in range(config.n_workers):
            pb = print_board and (i == 0)
            p = mp.Process(target=worker_fn,
                           args=(model_state, config, device_str, queue, i,
                                 config.games_per_worker, pb))
            p.start()
            procs.append(p)
        return procs, queue, total

    epoch = start_epoch
    try:
        while not interrupted[0]:
            print(f"--- Epoch {epoch} ---")

            save_model(snapshot_path, epoch - 1)

            t0 = time.time()
            procs, queue, total_games = launch_workers(args.print_board)
            game_count = 0
            step_count = 0

            for _ in range(total_games):
                if interrupted[0]:
                    break
                wid, gid, data = queue.get()
                game_count += 1
                step_count += len(data)
                buffer.extend(data)
                if not args.print_board and game_count % max(1, total_games // 5) == 0:
                    print(f"  对局 {game_count}/{total_games}, "
                          f"累计{step_count}步, 缓冲={len(buffer)}, "
                          f"{time.time()-t0:.0f}s")

            for p in procs:
                p.terminate()
                p.join()

            if interrupted[0]:
                print("  自对弈中断，丢弃本epoch")
                break

            print(f"  自对弈: {total_games}局 {step_count}步, "
                  f"缓冲={len(buffer)}, {time.time()-t0:.0f}s")

            t0 = time.time()
            total_loss = 0.0
            trained_steps = 0
            for step in range(config.steps_per_epoch):
                if interrupted[0]:
                    break
                states, pis, zs = buffer.sample(config.batch_size)
                states_t = torch.from_numpy(states).to(device)
                pis_t = torch.from_numpy(pis).to(device)
                zs_t = torch.from_numpy(zs).to(device)
                log_p, v = model(states_t)
                loss, _, _ = compute_loss(log_p, v, pis_t, zs_t, model, config.l2_reg)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                trained_steps += 1

            if interrupted[0]:
                print("  训练中断，丢弃本epoch")
                break

            scheduler.step()

            avg_loss = total_loss / trained_steps if trained_steps else 0
            print(f"  训练: loss={avg_loss:.4f}, lr={optimizer.param_groups[0]['lr']:.6f}, "
                  f"{time.time()-t0:.0f}s")

            if epoch % config.eval_freq == 0:
                checkpoint_path = os.path.join(config.checkpoint_dir, "best.pth")
                if os.path.exists(checkpoint_path):
                    prev_model = AlphaGoZeroResNet(
                        board_size=config.board_size,
                        num_res_blocks=config.num_res_blocks,
                        in_channels=config.num_input_channels,
                        channels=config.num_channels,
                    ).to(device)
                    prev_model.load_state_dict(torch.load(checkpoint_path, map_location=device))
                    wr = evaluate(model, prev_model, config, device)
                    if wr >= config.eval_threshold:
                        torch.save(model.state_dict(), checkpoint_path)
                        print(f"  *** 新最佳模型! win_rate={wr:.3f} ***")
                else:
                    torch.save(model.state_dict(), checkpoint_path)
                    print("  初始最佳模型已保存")

            save_clean(f"epoch_{epoch}", epoch)
            epoch += 1

    except KeyboardInterrupt:
        pass

    # 回滚到上一epoch的干净状态
    if epoch > start_epoch and os.path.exists(snapshot_path):
        ckpt = torch.load(snapshot_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        epoch = ckpt['epoch']

    save_clean("interrupt", epoch)

    # 清理快照文件
    if os.path.exists(snapshot_path):
        os.remove(snapshot_path)

    best = os.path.join(config.checkpoint_dir, "best.pth")
    print(f"训练结束，保留 epoch {epoch}")
    if os.path.exists(best):
        print(f"最佳模型: {best}")


if __name__ == '__main__':
    main()
