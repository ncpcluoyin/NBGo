import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from typing import Tuple

from model.network import AlphaGoZeroResNet
from mcts.mcts import MCTS
from game.board import Board, BLACK
from training.replay_buffer import ReplayBuffer
from training.self_play import parallel_self_play
from utils.config import Config


def compute_loss(log_policy: torch.Tensor, value: torch.Tensor,
                 target_pi: torch.Tensor, target_z: torch.Tensor,
                 model: nn.Module, l2_reg: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    policy_loss = -torch.mean(torch.sum(target_pi * log_policy, dim=1))
    value_loss = F.mse_loss(value.squeeze(), target_z.squeeze())

    l2_loss = 0.0
    for param in model.parameters():
        l2_loss += torch.sum(param ** 2)
    l2_loss = l2_reg * l2_loss

    total_loss = policy_loss + value_loss + l2_loss
    return total_loss, policy_loss, value_loss


def evaluate(model: nn.Module, prev_model: nn.Module, config: Config,
             device: torch.device) -> float:

    model.eval()
    prev_model.eval()

    mcts_new = MCTS(model, config, device)
    mcts_old = MCTS(prev_model, config, device)

    wins = 0
    for g in range(config.eval_games):
        board = Board(config.board_size, config.komi)
        if g % 2 == 0:
            black_mcts, white_mcts = mcts_new, mcts_old
        else:
            black_mcts, white_mcts = mcts_old, mcts_new

        move_count = 0
        black_is_new = (g % 2 == 0)
        while not board.is_terminal():
            mcts = black_mcts if board.current_player == BLACK else white_mcts
            temp = 0.0
            pi = mcts.search(board, temperature=temp, add_noise=False)
            action = np.argmax(pi)
            board.play(action)
            move_count += 1

        score = board.score()
        if score > 0:
            winner = BLACK
        else:
            winner = 2 if 2 != BLACK else 1
        winner = BLACK if score > 0 else (3 - BLACK)

        if (winner == BLACK and black_is_new) or (winner != BLACK and not black_is_new):
            wins += 1

        if g % 10 == 0:
            print(f"  eval game {g}/{config.eval_games}, current wins={wins}")

    win_rate = wins / config.eval_games
    print(f"Eval win rate: {win_rate:.3f} ({wins}/{config.eval_games})")
    model.train()
    return win_rate


def train(config: Config = None):
    if config is None:
        config = Config()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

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
    writer = SummaryWriter(log_dir=config.log_dir)

    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(1, config.epochs + 1):
        print(f"\n=== Epoch {epoch}/{config.epochs} ===")

        print("Self-play...")
        t0 = time.time()
        data = parallel_self_play(model, config, device)
        buffer.extend(data)
        print(f"  Generated {len(data)} positions, buffer size={len(buffer)}, "
              f"time={time.time()-t0:.1f}s")

        print("Training...")
        t0 = time.time()
        total_loss_val = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0

        for step in range(config.steps_per_epoch):
            states, pis, zs = buffer.sample(config.batch_size)

            states_t = torch.from_numpy(states).to(device)
            pis_t = torch.from_numpy(pis).to(device)
            zs_t = torch.from_numpy(zs).to(device)

            log_policy, value = model(states_t)
            loss, p_loss, v_loss = compute_loss(
                log_policy, value, pis_t, zs_t, model, config.l2_reg
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss_val += loss.item()
            total_policy_loss += p_loss.item()
            total_value_loss += v_loss.item()

            if step % 100 == 0:
                avg_loss = total_loss_val / (step + 1)
                print(f"  step {step:4d}/{config.steps_per_epoch}, "
                      f"loss={avg_loss:.4f}")

        scheduler.step()

        avg_loss = total_loss_val / config.steps_per_epoch
        avg_p_loss = total_policy_loss / config.steps_per_epoch
        avg_v_loss = total_value_loss / config.steps_per_epoch

        current_lr = optimizer.param_groups[0]['lr']
        print(f"  avg loss={avg_loss:.4f}, p_loss={avg_p_loss:.4f}, "
              f"v_loss={avg_v_loss:.4f}, lr={current_lr:.6f}")

        writer.add_scalar('train/loss', avg_loss, epoch)
        writer.add_scalar('train/policy_loss', avg_p_loss, epoch)
        writer.add_scalar('train/value_loss', avg_v_loss, epoch)
        writer.add_scalar('train/lr', current_lr, epoch)
        writer.add_scalar('train/buffer_size', len(buffer), epoch)

        if epoch % config.eval_freq == 0:
            print("Evaluating...")
            prev_model = AlphaGoZeroResNet(
                board_size=config.board_size,
                num_res_blocks=config.num_res_blocks,
                in_channels=config.num_input_channels,
                channels=config.num_channels,
            ).to(device)
            checkpoint_path = os.path.join(config.checkpoint_dir, "best.pth")
            if os.path.exists(checkpoint_path):
                prev_model.load_state_dict(torch.load(checkpoint_path, map_location=device))
            else:
                prev_model = model

            win_rate = evaluate(model, prev_model, config, device)
            writer.add_scalar('eval/win_rate', win_rate, epoch)

            if win_rate >= config.eval_threshold:
                print(f"*** New best model! win_rate={win_rate:.3f} >= {config.eval_threshold} ***")
                torch.save(model.state_dict(), checkpoint_path)

        if epoch % config.save_freq == 0:
            save_path = os.path.join(config.checkpoint_dir, f"epoch_{epoch}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, save_path)
            print(f"Saved checkpoint: {save_path}")

    writer.close()
    print("\nTraining complete!")
