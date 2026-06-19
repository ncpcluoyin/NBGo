import numpy as np
from typing import List, Tuple, Optional, Set

EMPTY = 0
BLACK = 1
WHITE = 2

PASS = -1


def opponent(player: int) -> int:
    return BLACK if player == WHITE else WHITE


class Board:
    def __init__(self, size: int = 9, komi: float = 7.5):
        self.size = size
        self.komi = komi
        self.board = np.zeros((size, size), dtype=np.int8)
        self.current_player = BLACK
        self.ko_point: Optional[Tuple[int, int]] = None
        self.consecutive_passes = 0
        self.move_history: List[Tuple[int, int, int]] = []
        self._board_hashes: Set[int] = set()
        self._board_hashes.add(self._hash())

    def _hash(self) -> int:
        return hash((self.board.tobytes(), self.current_player))

    def _in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.size and 0 <= y < self.size

    def _neighbors(self, x: int, y: int) -> List[Tuple[int, int]]:
        return [(nx, ny) for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]
                if self._in_bounds(nx := x + dx, ny := y + dy)]

    def _group(self, x: int, y: int) -> Set[Tuple[int, int]]:
        color = self.board[x, y]
        if color == EMPTY:
            return set()
        group = set()
        stack = [(x, y)]
        while stack:
            cx, cy = stack.pop()
            if (cx, cy) in group:
                continue
            group.add((cx, cy))
            for nx, ny in self._neighbors(cx, cy):
                if self.board[nx, ny] == color and (nx, ny) not in group:
                    stack.append((nx, ny))
        return group

    def _liberties(self, group: Set[Tuple[int, int]]) -> int:
        liberties = set()
        for x, y in group:
            for nx, ny in self._neighbors(x, y):
                if self.board[nx, ny] == EMPTY:
                    liberties.add((nx, ny))
        return len(liberties)

    def _would_capture(self, x: int, y: int, player: int) -> bool:
        self.board[x, y] = player
        for nx, ny in self._neighbors(x, y):
            if self.board[nx, ny] == opponent(player):
                group = self._group(nx, ny)
                if self._liberties(group) == 0:
                    self.board[x, y] = EMPTY
                    return True
        self.board[x, y] = EMPTY
        return False

    def _is_suicide(self, x: int, y: int, player: int) -> bool:
        self.board[x, y] = player
        group = self._group(x, y)
        libs = self._liberties(group)
        is_capture = False
        for nx, ny in self._neighbors(x, y):
            if self.board[nx, ny] == opponent(player):
                opp_group = self._group(nx, ny)
                if self._liberties(opp_group) == 0:
                    is_capture = True
        self.board[x, y] = EMPTY
        return libs == 0 and not is_capture

    @property
    def board_area(self) -> int:
        return self.size * self.size

    def is_legal(self, x: int, y: int) -> bool:
        if not self._in_bounds(x, y):
            return False
        if self.board[x, y] != EMPTY:
            return False
        if self.ko_point is not None and (x, y) == self.ko_point:
            return False
        if self._is_suicide(x, y, self.current_player):
            return False

        self.board[x, y] = self.current_player
        captured = []
        for nx, ny in self._neighbors(x, y):
            if self.board[nx, ny] == opponent(self.current_player):
                opp_group = self._group(nx, ny)
                if self._liberties(opp_group) == 0:
                    for ox, oy in opp_group:
                        captured.append((ox, oy))
                        self.board[ox, oy] = EMPTY

        new_player = opponent(self.current_player)
        board_bytes = self.board.tobytes()
        new_hash = hash((board_bytes, new_player))

        self.board[x, y] = EMPTY
        for ox, oy in captured:
            self.board[ox, oy] = opponent(self.current_player)

        if new_hash in self._board_hashes:
            return False
        return True

    def legal_moves(self) -> np.ndarray:
        moves = np.zeros(self.size * self.size, dtype=np.float32)
        for y in range(self.size):
            for x in range(self.size):
                if self.is_legal(x, y):
                    moves[y * self.size + x] = 1
        return moves

    def play(self, move_index: int) -> bool:
        if move_index == PASS or move_index >= self.board_area:
            self.consecutive_passes += 1
            self.ko_point = None
            self.current_player = opponent(self.current_player)
            self.move_history.append((-1, -1, EMPTY))
            self._board_hashes.add(self._hash())
            return True

        x = move_index % self.size
        y = move_index // self.size

        if not self.is_legal(x, y):
            return False

        self.board[x, y] = self.current_player
        captured = 0
        single_capture = None

        for nx, ny in self._neighbors(x, y):
            if self.board[nx, ny] == opponent(self.current_player):
                opp_group = self._group(nx, ny)
                if self._liberties(opp_group) == 0:
                    captured += len(opp_group)
                    if len(opp_group) == 1:
                        single_capture = list(opp_group)[0]
                    for ox, oy in opp_group:
                        self.board[ox, oy] = EMPTY

        if captured == 1 and single_capture is not None:
            self.ko_point = single_capture
        else:
            self.ko_point = None

        self.consecutive_passes = 0
        self.current_player = opponent(self.current_player)
        self.move_history.append((x, y, self.current_player))
        self._board_hashes.add(self._hash())
        return True

    def is_terminal(self) -> bool:
        if self.consecutive_passes >= 2:
            return True
        return not self.legal_moves().any() and self.consecutive_passes >= 1

    def _flood_fill(self, visited: np.ndarray, x: int, y: int, color: int,
                    board: np.ndarray) -> Tuple[Set, int]:
        region = set()
        stack = [(x, y)]
        touches_black = False
        touches_white = False
        while stack:
            cx, cy = stack.pop()
            if (cx, cy) in region:
                continue
            region.add((cx, cy))
            for nx, ny in self._neighbors(cx, cy):
                if board[nx, ny] == EMPTY and (nx, ny) not in region:
                    stack.append((nx, ny))
                elif board[nx, ny] == BLACK:
                    touches_black = True
                elif board[nx, ny] == WHITE:
                    touches_white = True
        return region, (touches_black, touches_white)

    def score(self) -> float:
        board = self.board.copy()

        territory = np.zeros((self.size, self.size), dtype=np.int8)
        visited = np.zeros((self.size, self.size), dtype=bool)

        for y in range(self.size):
            for x in range(self.size):
                if board[x, y] == EMPTY and not visited[x, y]:
                    region, (tb, tw) = self._flood_fill(visited, x, y, EMPTY, board)
                    for rx, ry in region:
                        visited[rx, ry] = True
                    if tb and not tw:
                        for rx, ry in region:
                            territory[rx, ry] = BLACK
                    elif tw and not tb:
                        for rx, ry in region:
                            territory[rx, ry] = WHITE

        black_stones = np.sum(board == BLACK)
        black_territory = np.sum(territory == BLACK)
        white_stones = np.sum(board == WHITE)
        white_territory = np.sum(territory == WHITE)

        black_score = black_stones + black_territory
        white_score = white_stones + white_territory

        return black_score - white_score - self.komi

    def get_state(self) -> np.ndarray:
        state = np.zeros((3, self.size, self.size), dtype=np.float32)
        state[0] = (self.board == self.current_player).astype(np.float32)
        state[1] = (self.board == opponent(self.current_player)).astype(np.float32)
        if self.current_player == BLACK:
            state[2] = 1.0
        return state

    def get_result_vec(self, win_player: int) -> np.ndarray:
        result = self.score()
        if win_player == BLACK:
            return np.array([1.0 if result > 0 else -1.0], dtype=np.float32)
        else:
            return np.array([1.0 if result < 0 else -1.0], dtype=np.float32)

    def copy(self) -> 'Board':
        b = Board(self.size, self.komi)
        b.board = self.board.copy()
        b.current_player = self.current_player
        b.ko_point = self.ko_point
        b.consecutive_passes = self.consecutive_passes
        b.move_history = self.move_history.copy()
        b._board_hashes = self._board_hashes.copy()
        return b

    def __str__(self) -> str:
        cols = '   ' + ' '.join(chr(ord('A') + x) for x in range(self.size))
        rows = [cols]
        for y in range(self.size - 1, -1, -1):
            row = [str(y + 1)]
            for x in range(self.size):
                v = self.board[x, y]
                if v == BLACK:
                    row.append('●')
                elif v == WHITE:
                    row.append('○')
                else:
                    row.append('.')
            rows.append(' '.join(row))
        rows.append(cols)
        marker = '●' if self.current_player == BLACK else '○'
        rows.append(f"next: {marker}")
        return '\n'.join(rows)
