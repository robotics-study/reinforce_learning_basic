import json
import multiprocessing as mp
import threading
from pathlib import Path

import numpy as np
import pytest

from rl.envs.g1 import G1, N_LEG, OBS_DIM
from rl.robotics import g1_train
from rl.robotics.g1_train import (
    EPISODE,
    HORIZON,
    STATE_DIM,
    Learner,
    TrainingEnv,
    VectorEnv,
    main,
    mirror_action,
    mirror_state,
    serve,
)


def training_env(command: list[float], phase: float = 0.0) -> TrainingEnv:
    out = TrainingEnv(G1(), np.random.default_rng(0))
    out.robot.reset()
    out.robot.command = command
    out.robot.phase = phase
    out.feet = out.robot.data.site_xpos[out.sites].copy()
    return out


def test_mirroring_twice_changes_nothing() -> None:
    rng = np.random.default_rng(0)
    state, action = rng.normal(size=(5, STATE_DIM)), rng.normal(size=(5, N_LEG))
    assert mirror_state(mirror_state(state)) == pytest.approx(state)
    assert mirror_state(state)[:, :OBS_DIM] == pytest.approx(mirror_state(state[:, :OBS_DIM]))
    assert mirror_action(mirror_action(action)) == pytest.approx(action)


def test_simulator_is_symmetric() -> None:
    # A robot that receives mirrored commands and actions must move as the mirror image.
    left, right = training_env([0.5, 0.1, 0.2], 0.1), training_env([0.5, -0.1, -0.2], 0.6)
    rng = np.random.default_rng(1)
    for _ in range(5):
        action = 0.5 * rng.normal(size=(1, N_LEG))
        assert left.robot.step(action[0].tolist())[1] is False
        right.robot.step(mirror_action(action)[0].tolist())
    a, b = np.array([left.state()]), np.array([right.state()])
    assert mirror_state(a)[0, :OBS_DIM] == pytest.approx(b[0, :OBS_DIM], abs=0.02)


def test_reward_prefers_the_requested_speed() -> None:
    def reward(speed: float) -> float:
        t = training_env([0.6, 0.0, 0.0])
        t.robot.data.qvel[0] = speed
        return t.step(np.zeros(N_LEG))[0]

    assert reward(0.6) > reward(0.2) > reward(-0.2)


def test_commands_change_and_grow_with_the_level() -> None:
    t = training_env([0.0, 0.0, 0.0])
    t.level, t.age = 1.0, 249
    before = list(t.robot.command)
    t.step(np.zeros(N_LEG))
    assert t.robot.command != before
    t.level = 0.0
    for _ in range(50):
        t.new_command()
        assert 0.0 <= t.robot.command[0] <= 0.5 and t.robot.command[1] == 0.0


def test_time_limit_keeps_the_value_and_a_fall_does_not(monkeypatch: pytest.MonkeyPatch) -> None:
    learner = Learner(0)
    learner.critic.biases[-1].data[:] = 5.0  # a critic that expects a lot everywhere
    for w in learner.critic.weights:
        w.data[:] = 0.0

    def advantage(fell: bool) -> float:
        envs = VectorEnv(1, 0)
        envs.members[0].age = EPISODE - HORIZON
        def step(self: TrainingEnv, _: np.ndarray) -> tuple[float, bool]:
            self.age += 1
            return 0.0, fell and self.age >= EPISODE
        monkeypatch.setattr(TrainingEnv, "step", step)
        batch = envs.collect(learner.weights(0.0))
        assert batch.lengths == [EPISODE]
        return float(batch.advantage[-1, 0])

    assert advantage(fell=False) == pytest.approx(g1_train.GAMMA * 5 - 5)
    assert advantage(fell=True) == pytest.approx(-5)


def test_update_makes_good_actions_more_likely() -> None:
    learner, envs = Learner(0), VectorEnv(4, 0)
    batch = envs.collect(learner.weights(0.0))
    batch.advantage = batch.action[:, :1].copy()  # pretend a large first action is good
    batch.action[:, 6] = batch.action[:, 0]  # and agree with the mirror image
    before = learner.actor.predict(batch.state[:, :OBS_DIM])[:, 0].mean()
    kl = learner.update([batch])
    assert learner.actor.predict(batch.state[:, :OBS_DIM])[:, 0].mean() > before
    assert kl > 0


def test_step_size_follows_the_kl(monkeypatch: pytest.MonkeyPatch) -> None:
    learner = Learner(0)
    batch = VectorEnv(2, 0).collect(learner.weights(0.0))
    monkeypatch.setattr(g1_train, "TARGET_KL", 1e9)  # every change is too small
    learner.update([batch], epochs=1)
    assert learner.actor_opt.lr == pytest.approx(1.5e-3)
    monkeypatch.setattr(g1_train, "TARGET_KL", 1e-12)  # every change is too large
    learner.update([batch], epochs=1)
    assert learner.actor_opt.lr == pytest.approx(1e-3)


def test_serve_answers_until_told_to_stop() -> None:
    ours, theirs = mp.Pipe()
    server = threading.Thread(target=serve, args=(theirs, 2, 0), daemon=True)
    server.start()
    ours.send(Learner(0).weights(0.0))
    assert ours.recv().state.shape == (2 * HORIZON, STATE_DIM)
    ours.send(None)
    server.join(timeout=10)
    assert not server.is_alive()


def test_command_line_writes_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "policy.json"
    steps = 51 * HORIZON  # enough updates for one line of progress
    main(["--steps", str(steps), "--workers", "1", "--robots", "1", "--out", str(out),
          "--save-at", "48"])  # fmt: skip
    document = json.loads(out.read_text())
    assert [s["steps"] for s in document["snapshots"]] == [48, steps]
    assert document["sizes"] == [OBS_DIM, 128, 128, N_LEG]
    assert json.loads(capsys.readouterr().out)["steps"] == 50 * HORIZON
