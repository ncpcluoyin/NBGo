import multiprocessing as mp
import signal
import time
from typing import List, Tuple, Iterator
import numpy as np
import torch

from game.board import Board, BLACK, WHITE
from mcts.mcts import MCTS
from utils.config import Config


def self_play_game(model: torch.nn.Module, config: Config,
                   device: torch.device, worker_id: int = 0,
                   print_board: bool = False,
                   print_interval: int = 10) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:

    mcts = MCTS(model, config, device)
    board = Board(config.board_size, config.komi)
    trajectory: List[Tuple[np.ndarray, np.ndarray, float]] = []

    move_count = 0
    t0 = time.time()
    while not board.is_terminal():
        temp = 1.0 if move_count < config.temperature_first_moves else 0.0
        add_noise = move_count < config.temperature_first_moves
        pi = mcts.search(board, temperature=temp, add_noise=add_noise)

        state = board.get_state()
        trajectory.append((state, pi, board.current_player))

        action = np.random.choice(len(pi), p=pi)
        board.play(action)

        if print_board and move_count % print_interval == 0:
            player_str = '●' if board.current_player == WHITE else '○'
            print(f"[W{worker_id}] 第{move_count}步 (刚下完{player_str}):")
            print(board)

        move_count += 1

    score = board.score()
    elapsed = time.time() - t0

    data = []
    for state, pi, player in trajectory:
        if player == BLACK:
            z = np.array([1.0], dtype=np.float32) if score > 0 else np.array([-1.0], dtype=np.float32)
        else:
            z = np.array([1.0], dtype=np.float32) if score < 0 else np.array([-1.0], dtype=np.float32)
        data.append((state, pi, z))

    if print_board:
        winner = '黑胜' if score > 0 else '白胜'
        print(f"[W{worker_id}] 终局: {move_count}步, {winner}, 用时{elapsed:.1f}s")

    return data


def worker_fn(model_state_dict, config: Config, device_str: str,
              out_queue: mp.Queue, worker_id: int, num_games: int,
              print_board: bool = False):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    device = torch.device(device_str)
    model = _build_model(config, device)
    model.load_state_dict(model_state_dict)
    model.eval()

    for g in range(num_games):
        data = self_play_game(model, config, device,
                              worker_id=worker_id, print_board=print_board)
        out_queue.put((worker_id, g, data))
        if not print_board:
            print(f"[W{worker_id}] game {g+1}/{num_games}: {len(data)}步")


def _build_model(config: Config, device: torch.device) -> torch.nn.Module:
    from model.network import AlphaGoZeroResNet
    model = AlphaGoZeroResNet(
        board_size=config.board_size,
        num_res_blocks=config.num_res_blocks,
        in_channels=config.num_input_channels,
        channels=config.num_channels,
    )
    model.to(device)
    return model


def parallel_self_play(model: torch.nn.Module, config: Config,
                       device: torch.device) -> List[Tuple]:
    return list(stream_self_play(model, config, device))


def stream_self_play(model: torch.nn.Module, config: Config,
                     device: torch.device,
                     print_board: bool = False) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:

    model_state = {k: v.cpu() for k, v in model.state_dict().items()}
    device_str = str(device)
    out_queue = mp.Queue()

    processes = []
    games_per_worker = config.games_per_worker
    total_games = config.n_workers * games_per_worker

    for i in range(config.n_workers):
        p = mp.Process(target=worker_fn,
                       args=(model_state, config, device_str, out_queue, i,
                             games_per_worker, False))
        p.start()
        processes.append(p)

    received = 0
    for _ in range(total_games):
        wid, gid, data = out_queue.get()
        for item in data:
            yield item

    for p in processes:
        p.join()
