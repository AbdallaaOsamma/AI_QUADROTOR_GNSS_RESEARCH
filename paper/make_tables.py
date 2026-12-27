"""Print Tables I and II and the numbers quoted in the text, from ``results/``.

Usage:
    python paper/make_tables.py
"""
from __future__ import annotations

import numpy as np
from scipy.stats import beta, fisher_exact

from data import load_checkpoints, load_flights, load_training

RUNS = {
    "A": ("baseline", 4), "B": ("baseline", 4), "C": ("baseline", 4),
    "D": ("no smoothness", 4), "E": ("progress only", 4), "F": ("single frame", 1),
}


def interval(k: int, n: int) -> tuple[float, float]:
    """Exact (Clopper-Pearson) 95% interval on a proportion, in percent."""
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return 100 * lo, 100 * hi


def training_averages(run: str) -> dict:
    """Training averages over the final 100,000 steps of a fixed-budget run."""
    t = load_training(run)
    m = t["step"] > 200_000
    return {
        "return": t["episode_return"][m].mean(),
        "length": t["episode_length"][m].mean(),
        # r_collision is the mean per-step collision reward; one collision costs 100
        "collisions": -t["r_collision"][m].mean() * 10,
    }


def evaluation(run: str) -> dict:
    fl = load_flights(run)
    out = {"n": len(fl), "collisions": sum(f["collided"] for f in fl), "box": fl[0]["box"]}
    for k in ("distance", "return", "speed", "displacement"):
        v = np.array([f[k] for f in fl])
        out[k], out[k + "_sd"] = v.mean(), v.std(ddof=1)
    return out


def checkpoint_summary() -> dict:
    c = load_checkpoints("G")
    free = [i for i, x in enumerate(c) if x["collision_free"]]
    return {
        "n": len(c),
        "collision_free": [c[i]["step"] for i in free],
        "median_return": float(np.median([x["median_return"] for x in c])),
        "max_return": max(x["median_return"] for x in c),
        "next_median_returns": [c[i + 1]["median_return"] for i in free],
        "next_any_success": any(max(c[i + 1]["lengths"]) >= 1024 for i in free),
        "near_identical": sum(max(x["lengths"]) - min(x["lengths"]) <= 5 for x in c),
    }


def main() -> None:
    print("TABLE I. PPO runs at 301,056 steps\n")
    print("| Run | k | Train return | Ep. length | Coll. per 1,000 | Eval. coll. | Dist. (m) | Eval. return |")
    print("|---|---|---|---|---|---|---|---|")
    for run, (name, k) in RUNS.items():
        t, e = training_averages(run), evaluation(run)
        coll = "-" if run == "E" else f"{t['collisions']:.2f}"
        print(f"| {run}: {name} | {k} | {t['return']:.0f} | {t['length']:.0f} | {coll} | "
              f"{e['collisions']}/{e['n']} | {e['distance']:.1f} | {e['return']:.1f} |")

    print("\nTABLE II. Single-frame policies over 20 episodes\n")
    print("| Metric | PPO (run F) | SAC (run S) |\n|---|---|---|")
    f, s = evaluation("F"), evaluation("S")
    print(f"| Episodes with collision | {f['collisions']} of 20 | {s['collisions']} of 20 |")
    print("| 95% interval on rate (%) | {:.1f} to {:.1f} | {:.1f} to {:.1f} |".format(
        *interval(f["collisions"], 20), *interval(s["collisions"], 20)))
    for key, label, d in (("distance", "Distance (m)", 1), ("return", "Return", 1)):
        print(f"| {label} | {f[key]:.{d}f} ± {f[key + '_sd']:.{d}f} | {s[key]:.{d}f} ± {s[key + '_sd']:.{d}f} |")
    print(f"| Mean speed (m/s) | {f['speed']:.2f} | {s['speed']:.2f} |")
    print("| Area covered (m) | {:.0f} × {:.0f} | {:.0f} × {:.0f} |".format(*f["box"], *s["box"]))
    p = fisher_exact([[f["collisions"], 20 - f["collisions"]], [s["collisions"], 20 - s["collisions"]]])[1]
    print(f"\nFisher's exact test, F against S: p = {p:.2f}")

    c = checkpoint_summary()
    nxt = c["next_median_returns"]
    print(f"\nCheckpoints of run G: {len(c['collision_free'])} of {c['n']} collision-free "
          f"({100 * len(c['collision_free']) / c['n']:.1f}%), at steps {c['collision_free']}")
    print(f"Median return over checkpoints: {c['median_return']:.0f}; highest: {c['max_return']:.0f}")
    print(f"Median return at the next checkpoint: {min(nxt):.0f} to {max(nxt):.0f}")
    print(f"Checkpoints whose five episode lengths differ by at most 5 steps: {c['near_identical']}")

    print("\nFinal training return of the longer runs:")
    for run in ("G", "H", "I", "S", "C_randomised"):
        t = load_training(run)
        print(f"  {run}: {t['episode_return'][-1]:.0f} at step {t['step'][-1]:.0f}")


if __name__ == "__main__":
    main()
