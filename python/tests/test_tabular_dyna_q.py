from __future__ import annotations

import pytest
from conftest import Train

from rl.core.frame import RunContext
from rl.core.params import load_config, resolve
from rl.core.rng import Rng
from rl.envs.gridworld import GridSpec, GridWorld
from rl.tabular.dyna_q import Dyna

CORRIDOR = GridSpec(("S...G",), step_reward=0.0)


def walk_right(kappa: float = 0.0, **overrides: object) -> Dyna:
    """One pass through a corridor of four moves."""
    params = resolve(load_config("tabular", "dyna_q"), {"gamma": 0.5, **overrides})
    world, rng = GridWorld(CORRIDOR), Rng(0)
    agent = Dyna(RunContext(params), world, rng, kappa)
    s = world.reset()
    for _ in range(4):
        s2, r, terminated = world.step(1, rng)
        agent.learn(s, 1, r, s2, terminated)
        s = s2
    return agent


def test_without_planning_only_the_last_state_learns() -> None:
    agent = walk_right(planning=0)
    assert [row[1] for row in agent.q[:4]] == [0.0, 0.0, 0.0, 1.0]
    assert agent.updates == 4


def test_planning_spreads_the_reward_to_the_start() -> None:
    agent = walk_right(planning=200)
    assert [row[1] for row in agent.q[:4]] == pytest.approx([0.125, 0.25, 0.5, 1.0])


def test_prioritized_sweeping_needs_one_update_per_state() -> None:
    agent = walk_right(planning=200, prioritized=True)
    assert [row[1] for row in agent.q[:4]] == pytest.approx([0.125, 0.25, 0.5, 1.0])
    assert agent.updates == 4


def test_model_forgets_the_old_outcome() -> None:
    agent = walk_right(planning=5, prioritized=True)
    agent.learn(2, 1, 0.0, 2, False)
    assert agent.model[2][1] == (0.0, 2, False)
    assert 2 * 4 + 1 not in agent.predecessors[3]
    assert 2 * 4 + 1 in agent.predecessors[2]


def test_bonus_values_untried_actions() -> None:
    plain, plus = walk_right(planning=100), walk_right(planning=100, kappa=0.01)
    assert plain.q[0][3] == 0.0
    assert plus.q[0][3] > 0.0


def test_planning_saves_real_steps(train: Train) -> None:
    def steps(**overrides: object) -> float:
        return sum(f.metrics["steps"] for f in train("dyna_q", episodes=15, **overrides))

    direct, planned = steps(planning=0), steps(planning=10)
    assert planned < 0.6 * direct


def test_prioritized_sweeping_solves_the_maze_with_fewer_updates(train: Train) -> None:
    random = train("dyna_q", episodes=20)[-1]
    swept = train("dyna_q", episodes=20, prioritized=True)[-1]
    assert len(random.arrays["path"]) == len(swept.arrays["path"]) == 18
    assert swept.metrics["updates"] < 0.5 * random.metrics["updates"]


def test_only_dyna_q_plus_takes_the_shortcut(train: Train) -> None:
    last = train("dyna_q", task="shortcut", planning=30, runs=1, steps=5000)[-1]
    assert len(last.arrays["path_dyna_q"]) == 17
    assert len(last.arrays["path_dyna_q_plus"]) == 11
    assert last.metrics["reward_dyna_q_plus"] > last.metrics["reward_dyna_q"]
    assert sum(last.arrays["walls"]) == 7
