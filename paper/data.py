"""Load the logged data in ``results/`` that the paper's tables and figures use."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
DT = 0.1  # control period (s)
TIME_LIMIT = 1024  # steps per episode


def load_training(run: str) -> dict[str, np.ndarray]:
    """Return the training log of a run as one array per column (NaN if missing)."""
    with open(RESULTS / "training" / f"run_{run}.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r[k] else np.nan for r in rows]) for k in rows[0]}


def load_checkpoints(run: str = "G") -> list[dict]:
    """Return one entry per evaluated checkpoint: step, returns and lengths."""
    out: dict[int, dict] = {}
    with open(RESULTS / "checkpoints" / f"run_{run}.csv", newline="") as f:
        for r in csv.DictReader(f):
            c = out.setdefault(int(r["step"]), {"step": int(r["step"]), "returns": [], "lengths": []})
            c["returns"].append(float(r["return"]))
            c["lengths"].append(int(r["length"]))
    for c in out.values():
        c["collision_free"] = min(c["lengths"]) >= TIME_LIMIT
        c["median_return"] = float(np.median(c["returns"]))
    return [out[k] for k in sorted(out)]


def load_flight(run: str, episode: int) -> dict:
    """Return one evaluation flight.

    These flights were recorded before the logging fix in ``scripts/run_full_eval.py``:
    the last row holds the position after the automatic reset, not the end of the
    flight. That row still counts as a step and its reward is valid, but its position
    is dropped here.
    """
    with open(RESULTS / "flights" / f"run_{run}" / f"episode_{episode:02d}.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    reward = np.array([float(r["reward"]) for r in rows])
    xy = np.array([(float(r["x"]), float(r["y"])) for r in rows])[:-1]
    path = float(np.hypot(*np.diff(xy, axis=0).T).sum())
    return {
        "xy": xy,
        "steps": len(rows),
        "return": float(reward.sum()),
        "collided": bool(reward[-1] < -50),
        "distance": path,
        "speed": path / (len(xy) * DT),
        "displacement": float(np.hypot(*(xy[-1] - xy[0]))),
        "box": np.ptp(xy, axis=0),
    }


def load_flights(run: str) -> list[dict]:
    return [load_flight(run, i) for i in range(1, 21)]
