from __future__ import annotations

from collections import deque

import pytest

from rl.core.rng import Rng
from rl.envs.changing_maze import ChangingMaze
from rl.envs.gridworld import GridWorld


def distance(world: GridWorld) -> int:
    queue, seen = deque([(world.start, 0)]), {world.start}
    while queue:
        s, d = queue.popleft()
        for a in range(4):
            out = world.outcomes(s, a)[0]
            if out.terminated:
                return d + 1
            if out.state not in seen:
                seen.add(out.state)
                queue.append((out.state, d + 1))
    raise AssertionError("the goal cannot be reached")


@pytest.mark.parametrize(("name", "before", "after"), [("blocked", 10, 16), ("shortcut", 16, 10)])
def test_walls_move_once_and_keep_the_agent_in_place(name: str, before: int, after: int) -> None:
    maze, rng = ChangingMaze(name), Rng(0)
    s = maze.reset()
    assert distance(maze.world) == before
    for _ in range(maze.change_at):
        assert maze.step(2, rng) == (s, 0.0, False)  # down, into the border
    assert distance(maze.world) == before
    assert maze.step(2, rng) == (s, 0.0, False)
    assert distance(maze.world) == after


def test_only_the_goal_pays() -> None:
    maze, rng = ChangingMaze("blocked"), Rng(0)
    maze.reset()
    rewards = [maze.step(a, rng)[1] for a in [1] * 5 + [0] * 5]
    assert rewards == [0.0] * 9 + [1.0]
