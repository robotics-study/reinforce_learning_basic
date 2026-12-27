"""Scripted policies and the fixed datasets they generate, shared by the offline methods."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from rl.core.policy import argmax
from rl.core.replay import ReplayBuffer
from rl.core.rng import Rng
from rl.envs.control import PointNav
from rl.envs.gridworld import GridSpec, GridWorld

Point = tuple[float, float]


def stack(rows: Sequence[Sequence[float]]) -> np.ndarray:
    return np.array(rows, dtype=np.float64)


def pack(trails: Sequence[Sequence[float]]) -> tuple[list[float], list[float]]:
    """Trails of different lengths as one flat array plus the length of each."""
    return [float(v) for t in trails for v in t], [float(len(t)) for t in trails]


def decayed(lr: float, step: int, total: int) -> float:
    """Cosine decay to 5% of `lr`, so that the last iterate stops jumping around."""
    return lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / total)))


# --- PointNav floor -------------------------------------------------------------------

# Every test episode starts from the dock in the lower left corner.
DOCK: Point = (1.2, 1.2)

# Eight compass headings for the methods that need a finite action set.
HEADINGS: tuple[Point, ...] = tuple(
    (math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8)
)


def steer(x: float, y: float, target: Point, clearance: float = 0.25) -> Point:
    """Unit vector toward the target, bent along the tangent of the first obstacle in the way."""
    dx, dy = target[0] - x, target[1] - y
    dist = math.sqrt(dx * dx + dy * dy) + 1e-9
    ux, uy = dx / dist, dy / dist
    out, nearest = (ux, uy), dist
    for ox, oy, rad in PointNav.OBSTACLES:
        r = rad + PointNav.RADIUS + clearance
        cx, cy = ox - x, oy - y
        along = cx * ux + cy * uy
        left = ux * cy - uy * cx  # signed distance of the centre from the line
        if along <= 0.0 or along >= nearest or abs(left) >= r:
            continue
        nearest = along
        d = math.sqrt(cx * cx + cy * cy)
        s = min(1.0, r / d)
        c = math.sqrt(1.0 - s * s)
        turn = -s if left > 0.0 else s
        out = ((cx * c - cy * turn) / d, (cx * turn + cy * c) / d)
    return out


def nearest_heading(v: Point) -> int:
    return max(range(8), key=lambda k: HEADINGS[k][0] * v[0] + HEADINGS[k][1] * v[1])


@dataclass
class Episode:
    """One episode. `obs` and `points` hold one more position than there are actions."""

    obs: list[list[float]]
    points: list[float]
    act: list[list[float]] = field(default_factory=list)
    success: bool = False
    terminated: bool = False

    def __len__(self) -> int:
        return len(self.act)


def rollout(env: PointNav, start: Point, act: Callable[[list[float]], Sequence[float]]) -> Episode:
    """Act from `start` until the episode ends."""
    ep = Episode([env.reset_to(*start)], env.pose())
    while True:
        a = list(act(ep.obs[-1]))
        out = env.step(a)
        ep.act.append(a)
        ep.obs.append(out.obs)
        ep.points += env.pose()
        if out.over:
            ep.terminated = out.terminated
            # A collision also terminates, but only the goal pays a positive final reward.
            ep.success = out.terminated and out.reward > 0.0
            return ep


def draw_near(center: Point, rng: Rng, spread: float = 0.4) -> Point:
    """A point in the square of half width `spread` around `center`."""
    x = center[0] + rng.uniform(-spread, spread)
    return x, center[1] + rng.uniform(-spread, spread)


def behaviour_episode(env: PointNav, start: Point, spot: Point, noise: float, rng: Rng) -> Episode:
    """Visit `spot`, then head for the goal; with probability `noise` a heading is random.

    The logged action is the index of the heading.
    """
    log: list[list[float]] = []
    arrived = False

    def act(_: list[float]) -> Point:
        nonlocal arrived
        dx, dy = spot[0] - env.x, spot[1] - env.y
        arrived = arrived or dx * dx + dy * dy < 0.25
        if rng.uniform() < noise:
            k = rng.integer(8)
        else:
            k = nearest_heading(steer(env.x, env.y, env.GOAL if arrived else spot))
        log.append([float(k)])
        return HEADINGS[k]

    ep = rollout(env, start, act)
    ep.act = log
    return ep


def behaviour_episodes(rng: Rng, noise: float, episodes: int) -> list[Episode]:
    """Episodes of a suboptimal behaviour policy that visits a random spot first."""
    env, data = PointNav(), []
    for _ in range(episodes):
        start, spot = draw_near(DOCK, rng), draw_near((5.0, 5.0), rng, 4.0)
        data.append(behaviour_episode(env, start, spot, noise, rng))
    return data


def transitions(data: Sequence[Episode]) -> ReplayBuffer:
    """All steps of the dataset with a sparse reward: 1 for reaching the goal, otherwise 0."""
    buffer = ReplayBuffer(sum(len(ep) for ep in data), PointNav.obs_dim, 1)
    for ep in data:
        for k, a in enumerate(ep.act):
            last = k == len(ep) - 1
            reward = 1.0 if last and ep.success else 0.0
            buffer.add(ep.obs[k], a, reward, ep.obs[k + 1], last and ep.terminated)
    return buffer


def discounted_success(ep: Episode, gamma: float) -> float:
    """Return of an episode under the sparse reward of `transitions`."""
    return float(gamma ** (len(ep) - 1)) if ep.success else 0.0


# --- Crossing grid --------------------------------------------------------------------

# Two corridors meet at row 3, column 5. X is a dead end that finishes the episode.
CROSSING = GridSpec(
    rows=(
        "#####..G...",
        "#####.####.",
        "#####.####.",
        "........X#.",
        "#####.####.",
        "#####.####.",
        "S..........",
    ),
    step_reward=0.0, goal_reward=1.0, pit_reward=0.0,
)
JUNCTION = 38
Route = tuple[float, int, tuple[int, ...]]  # share of the logs, start, cells to visit
# No log goes from S through the middle to G, although the second and the third route
# together cover that way.
ROUTES: tuple[Route, ...] = (
    (0.25, 66, (76, 7)),  # the long way round: 19 moves
    (0.50, 66, (71, 41)),  # up to the crossing and into the dead end
    (0.25, 33, (JUNCTION, 7)),  # from the west, up at the crossing, to the goal
)
# The same with some logs of the short way, for methods that cannot stitch.
ROUTES_WITH_SHORTCUT: tuple[Route, ...] = (
    (0.25, 66, (76, 7)),
    (0.25, 66, (71, 41)),
    (0.25, 33, (JUNCTION, 7)),
    (0.25, 66, (71, 7)),  # the short way: 13 moves
)


@dataclass
class Walk:
    """One logged walk: `states` has one more entry than `actions`."""

    states: list[int]
    actions: list[int]
    success: bool


def next_moves(world: GridWorld, target: int) -> list[int]:
    """For every cell the first move of a shortest path to `target`."""
    dist = {target: 0}
    move = [0] * world.n_states
    queue = [target]
    for s in queue:
        for prev in range(world.n_states):
            if prev in dist or world.is_wall(prev) or (world.is_terminal(prev) and prev != target):
                continue
            for a in range(world.n_actions):
                if world.outcomes(prev, a)[0].state == s:
                    dist[prev], move[prev] = dist[s] + 1, a
                    queue.append(prev)
                    break
    return move


def crossing_walks(
    rng: Rng, noise: float, episodes: int, routes: Sequence[Route] = ROUTES
) -> list[Walk]:
    """Walks along the given routes; with probability `noise` a move is random."""
    world = GridWorld(CROSSING)
    guides = [[next_moves(world, target) for target in route] for _, _, route in routes]
    walks = []
    for _ in range(episodes):
        which = rng.categorical([share for share, _, _ in routes])
        _, start, route = routes[which]
        world.state, leg, terminated, reward = start, 0, False, 0.0
        walk = Walk([start], [], False)
        while not terminated:
            if world.state == route[leg]:
                leg += 1
            random_move = rng.uniform() < noise
            a = rng.integer(4) if random_move else guides[which][leg][world.state]
            s, reward, terminated = world.step(a, rng)
            walk.states.append(s)
            walk.actions.append(a)
        walk.success = reward > 0.0
        walks.append(walk)
    return walks


def one_hot(states: Sequence[int], size: int) -> np.ndarray:
    out: np.ndarray = np.eye(size)[list(states)]
    return out


def greedy_walk(world: GridWorld, scores: Sequence[Sequence[float]], limit: int = 40) -> list[int]:
    """Cells visited from the start when the highest score picks the move."""
    s = world.start
    path = [s]
    while len(path) <= limit and not world.is_terminal(s):
        s = world.outcomes(s, argmax(scores[s]))[0].state
        path.append(s)
    return path
