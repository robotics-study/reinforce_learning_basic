"""Two-player games won by completing a line: tic-tac-toe and small Connect Four.

A position is a flat list of cells holding 1 (first player), -1 (second player) or 0.
The player to move follows from the number of stones, so a position needs no other state.
"""

from __future__ import annotations

from collections.abc import Sequence

Cells = list[int]


class BoardGame:
    def __init__(self, rows: int, cols: int, need: int, gravity: bool) -> None:
        self.rows = rows
        self.cols = cols
        self.gravity = gravity  # a stone falls to the lowest free cell of its column
        self.n_cells = rows * cols
        self.n_actions = cols if gravity else rows * cols
        self.lines: list[list[int]] = []
        for r in range(rows):
            for c in range(cols):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    end_r, end_c = r + dr * (need - 1), c + dc * (need - 1)
                    if end_r < rows and 0 <= end_c < cols:
                        self.lines.append(
                            [(r + dr * k) * cols + c + dc * k for k in range(need)]
                        )

    def start(self) -> Cells:
        return [0] * self.n_cells

    def to_move(self, cells: Sequence[int]) -> int:
        return 1 if sum(cells) == 0 else -1

    def legal(self, cells: Sequence[int]) -> list[int]:
        """With gravity the top row tells whether a column still has room."""
        return [a for a in range(self.n_actions) if cells[a] == 0]

    def landing(self, cells: Sequence[int], action: int) -> int:
        """Cell that the move fills."""
        cell = action
        if self.gravity:
            while cell + self.cols < self.n_cells and cells[cell + self.cols] == 0:
                cell += self.cols
        return cell

    def play(self, cells: Sequence[int], action: int) -> Cells:
        after = list(cells)
        after[self.landing(cells, action)] = self.to_move(cells)
        return after

    def result(self, cells: Sequence[int]) -> int | None:
        """1 or -1 for the winner, 0 for a draw, None while the game goes on."""
        for line in self.lines:
            first = cells[line[0]]
            if first != 0 and all(cells[i] == first for i in line):
                return first
        return None if 0 in cells else 0


class Solver:
    """Exact game value by memoized negamax: 1 if the player to move wins, 0 draw, -1 loss."""

    def __init__(self, game: BoardGame) -> None:
        self.game = game
        self.values: dict[tuple[int, ...], int] = {}

    def value(self, cells: Cells) -> int:
        key = tuple(cells)
        if key not in self.values:
            result = self.game.result(cells)
            if result is not None:
                # Only the player who just moved can have completed a line.
                self.values[key] = -abs(result)
            else:
                self.values[key] = max(self.action_values(cells).values())
        return self.values[key]

    def action_values(self, cells: Cells) -> dict[int, int]:
        """Value of every legal move for the player who makes it."""
        return {a: -self.value(self.game.play(cells, a)) for a in self.game.legal(cells)}


GAMES = {
    "tictactoe": BoardGame(3, 3, 3, gravity=False),
    "connect4": BoardGame(4, 4, 4, gravity=True),
}
