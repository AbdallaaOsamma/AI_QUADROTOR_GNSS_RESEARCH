"""Evaluation must not count the automatic reset at the end of an episode as flight."""
import numpy as np
import pytest

from scripts.run_full_eval import run_episode
from src.evaluation.metrics import max_distance_from_start, net_displacement


class FakeVecEnv:
    """Flies 1 m per step along x, then resets itself like DummyVecEnv does."""

    def __init__(self, steps, collide):
        self.steps, self.collide, self.t = steps, collide, 0

    def reset(self):
        self.t = 0
        return {}

    def step(self, action):
        self.t += 1
        done = self.t == self.steps
        info = {"x_gt": float(self.t), "y_gt": 0.0, "z_gt": -3.0, "vx_body": 1.0,
                "has_collided": done and self.collide, "r_collision": 0.0}
        if done:
            self.reset()
        return {}, np.array([0.5]), np.array([done]), [info]


class FakeModel:
    def predict(self, obs, deterministic):
        return np.zeros((1, 3)), None


@pytest.mark.parametrize("collide", [True, False])
def test_reset_jump_is_not_distance(collide):
    traj, summary = run_episode(FakeModel(), FakeVecEnv(50, collide), dt=0.1, max_steps=100)
    assert len(traj) == 50
    assert traj[-1]["x"] == pytest.approx(50.0)
    assert summary["distance_before_collision_m"] == pytest.approx(49.0)
    # w_collision may be zero, so the flag decides and not the reward
    assert summary["collided"] is collide


def test_displacement_separates_circling_from_travelling():
    a = np.linspace(0, 2 * np.pi, 200)
    loop = [{"x": 10 * np.cos(t), "y": 10 * np.sin(t)} for t in a]
    line = [{"x": 62.8 * t / 200, "y": 0.0} for t in range(200)]
    assert net_displacement(loop) == pytest.approx(0.0, abs=1e-6)
    assert max_distance_from_start(loop) == pytest.approx(20.0, abs=0.01)
    assert net_displacement(line) == pytest.approx(max_distance_from_start(line))
