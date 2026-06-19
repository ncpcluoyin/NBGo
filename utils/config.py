from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class Config:
    # --- 棋盘 ---
    board_size: int = 9
    komi: float = 7.5

    # --- 网络 ---
    num_input_channels: int = 3
    num_res_blocks: int = 6
    num_channels: int = 256

    # --- MCTS ---
    n_simulations: int = 400
    c_puct: float = 1.4
    dirichlet_alpha: float = 0.03
    dirichlet_epsilon: float = 0.25
    temperature_first_moves: int = 15
    temperature: float = 1.0

    # --- 训练 ---
    lr: float = 0.001
    lr_decay: float = 0.5
    lr_milestones: Tuple[int, ...] = (200, 400, 600)
    batch_size: int = 256
    buffer_capacity: int = 100_000
    epochs: int = 1000
    steps_per_epoch: int = 500
    l2_reg: float = 1e-4

    # --- 自对弈 ---
    n_workers: int = 4
    games_per_worker: int = 50

    # --- 评估 ---
    eval_games: int = 100
    eval_threshold: float = 0.55

    # --- 保存 ---
    save_freq: int = 10
    eval_freq: int = 10
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"

    @property
    def action_size(self) -> int:
        return self.board_size * self.board_size + 1  # +1 for pass

    @property
    def board_area(self) -> int:
        return self.board_size * self.board_size
