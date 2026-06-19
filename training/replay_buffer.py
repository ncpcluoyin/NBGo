import numpy as np
from collections import deque
from typing import List, Tuple
import random


class ReplayBuffer:
    def __init__(self, capacity: int = 100_000):
        self.capacity = capacity
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, state: np.ndarray, pi: np.ndarray, z: np.ndarray):
        self.buffer.append((state, pi, z))

    def extend(self, data: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]):
        for item in data:
            self.buffer.append(item)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states = np.stack([augment_state(item[0]) for item in batch])
        pis = np.stack([augment_pi(item[1]) for item in batch])
        zs = np.stack([item[2] for item in batch])
        return states, pis, zs

    def __len__(self) -> int:
        return len(self.buffer)


def augment_state(state: np.ndarray) -> np.ndarray:
    rand = np.random.randint(8)
    s = state.copy()
    if rand & 1:
        s = np.flip(s, axis=1).copy()
    if rand & 2:
        s = np.flip(s, axis=2).copy()
    if rand & 4:
        s = np.rot90(s, k=1, axes=(1, 2)).copy()
    return s


def augment_pi(pi: np.ndarray) -> np.ndarray:
    board_area = int(np.sqrt(len(pi) - 1))
    rand = np.random.randint(8)
    p = pi[:-1].reshape(board_area, board_area).copy()
    if rand & 1:
        p = np.flip(p, axis=0).copy()
    if rand & 2:
        p = np.flip(p, axis=1).copy()
    if rand & 4:
        p = np.rot90(p, k=1).copy()
    return np.concatenate([p.ravel(), pi[-1:]])
