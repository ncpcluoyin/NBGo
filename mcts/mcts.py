import math
import numpy as np
from typing import Dict, Tuple, Optional

import torch

from game.board import Board, PASS, EMPTY


class MCTSNode:
    __slots__ = ('P', 'N', 'W', 'Q', 'children', 'parent', 'board', 'action')

    def __init__(self, prior: float, board: Board, action: int = -1,
                 parent: Optional['MCTSNode'] = None):
        self.P = prior
        self.N = 0
        self.W = 0.0
        self.Q = 0.0
        self.children: Dict[int, MCTSNode] = {}
        self.parent = parent
        self.board = board
        self.action = action

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def is_root(self) -> bool:
        return self.parent is None


class MCTS:
    def __init__(self, model: torch.nn.Module, config, device: torch.device = None):
        self.model = model
        self.config = config
        self.device = device or torch.device('cpu')
        self.n_simulations = config.n_simulations
        self.c_puct = config.c_puct
        self.dirichlet_alpha = config.dirichlet_alpha
        self.dirichlet_epsilon = config.dirichlet_epsilon

    @torch.no_grad()
    def search(self, board: Board, temperature: float = 1.0,
               top_n: int = 0, add_noise: bool = True) -> np.ndarray:

        root = MCTSNode(prior=1.0, board=board.copy())

        legal = board.legal_moves()

        if add_noise:
            noise = np.random.dirichlet(
                [self.dirichlet_alpha] * self.config.action_size
            )

        for sim in range(self.n_simulations):
            node = root
            sim_board = board.copy()

            while not node.is_leaf:
                best_score = -float('inf')
                best_action = None
                best_child = None
                sqrt_N_parent = math.sqrt(node.N + 1)

                for action, child in node.children.items():
                    u = self.c_puct * child.P * sqrt_N_parent / (1 + child.N)
                    score = child.Q + u
                    if score > best_score:
                        best_score = score
                        best_action = action
                        best_child = child

                sim_board.play(best_action)
                node = best_child

            if not sim_board.is_terminal():
                state = torch.from_numpy(sim_board.get_state()).unsqueeze(0).to(self.device)
                log_policy, value = self.model(state)
                policy = torch.exp(log_policy).squeeze(0).cpu().numpy()
                v = value.item()
            else:
                score = sim_board.score()
                v = 1.0 if score > 0 else (-1.0 if score < 0 else 0.0)
                if sim_board.current_player != board.current_player:
                    v = -v
                policy = np.zeros(self.config.action_size, dtype=np.float32)

            if node.is_leaf:
                sim_legal = sim_board.legal_moves()
                for i in range(self.config.action_size):
                    if i < self.config.board_area:
                        if sim_legal[i]:
                            pass_prob = policy[i]
                        else:
                            pass_prob = 0.0
                    else:
                        pass_prob = policy[i]

                    if add_noise and node.is_root:
                        pass_prob = (1 - self.dirichlet_epsilon) * pass_prob + \
                                    self.dirichlet_epsilon * noise[i]

                    if pass_prob > 1e-8:
                        child_board = sim_board.copy()
                        child_board.play(i)
                        child = MCTSNode(
                            prior=pass_prob,
                            board=child_board,
                            action=i,
                            parent=node,
                        )
                        node.children[i] = child

            while node is not None:
                node.N += 1
                node.W += v
                node.Q = node.W / node.N
                v = -v
                node = node.parent

        counts = np.zeros(self.config.action_size, dtype=np.float32)
        for action, child in root.children.items():
            counts[action] = child.N

        if top_n == 0:
            if temperature < 1e-8:
                best = np.argmax(counts)
                probs = np.zeros_like(counts)
                probs[best] = 1.0
            else:
                counts = counts ** (1.0 / temperature)
                probs = counts / np.sum(counts)
        else:
            sorted_idx = np.argsort(counts)[::-1][:top_n]
            probs = np.zeros_like(counts)
            top_counts = counts[sorted_idx]
            if temperature < 1e-8:
                probs[sorted_idx[0]] = 1.0
            else:
                top_counts = top_counts ** (1.0 / temperature)
                probs[sorted_idx] = top_counts / np.sum(top_counts)

        return probs
