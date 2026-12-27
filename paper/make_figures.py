"""Redraw Figs. 1 to 5 of the paper from ``results/``.

Usage:
    python paper/make_figures.py [--out paper/figures]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from data import load_checkpoints, load_flight, load_training

BLUE, GREEN, PURPLE, RED, GOLD = "#0b6fb3", "#3a9a5b", "#8a5aa8", "#d1491b", "#c08a00"
STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 8, "mathtext.fontset": "stix", "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "legend.frameon": False, "lines.linewidth": 1.1,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
}
WIDTH = 3.45  # one IEEE column (in)


def smooth(v: np.ndarray, n: int) -> np.ndarray:
    return np.convolve(np.pad(v, (n // 2, n - 1 - n // 2), mode="edge"), np.ones(n) / n, "valid")


def fig_system(out: Path) -> None:
    f, a = plt.subplots(figsize=(WIDTH, 2.35))
    a.set_xlim(0, 100)
    a.set_ylim(0, 68)
    a.axis("off")

    def box(x, y, w, text, dashed=False):
        a.add_patch(FancyBboxPatch((x, y), w, 14, boxstyle="round,pad=0.2,rounding_size=1.5",
                                   fc="#ffffff" if dashed else "#eef3f8", ec="#23405c", lw=0.8,
                                   ls="--" if dashed else "-"))
        a.text(x + w / 2, y + 7, text, ha="center", va="center", linespacing=1.15, fontsize=7.2)

    def arrow(p, q, ls="-"):
        a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#222", ls=ls,
                                             shrinkA=0, shrinkB=0, mutation_scale=7))

    box(1, 28, 21, "AirSim\n(lockstep)")
    box(31, 46, 27, "Depth image\n84×84 pixels,\n$k$ frames")
    box(31, 10, 27, "Body velocity\n(simulator\nground truth)")
    box(67, 28, 31, "Policy (PPO, SAC)\n$v_x$, $v_y$, yaw rate")
    box(67, 4, 31, "Safety monitor\n(deployment only)", dashed=True)
    arrow((22.5, 38), (30.6, 51))
    arrow((22.5, 32), (30.6, 19))
    arrow((58.4, 51), (72, 42.5))
    arrow((58.4, 19), (66.5, 31))
    a.plot([90, 90, 11.5], [42.5, 64.5, 64.5], color="#222", lw=0.8)
    arrow((11.5, 64.5), (11.5, 42.6))
    a.text(50, 65.3, "velocity command, 10 Hz", ha="center", va="bottom", fontsize=7.2)
    arrow((82.5, 27.6), (82.5, 18.5), "--")
    a.plot([66.6, 62, 62, 11.5], [7, 7, 4, 4], color="#222", lw=0.8, ls="--")
    arrow((11.5, 4), (11.5, 27.6), "--")
    f.savefig(out / "fig1_system.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(f)


def fig_training(out: Path) -> None:
    runs = [("A", BLUE, "-", "A"), ("B", BLUE, "--", "B"), ("C", BLUE, ":", "C"),
            ("D", GREEN, "-", "D: no smoothness"), ("E", PURPLE, "-", "E: progress only"),
            ("F", RED, "-", "F: single frame")]
    f, ax = plt.subplots(2, 1, figsize=(WIDTH, 3.7), sharex=True)
    for run, colour, ls, label in runs:
        t = load_training(run)
        lw = 1.6 if run == "F" else 1.1
        ax[0].plot(t["step"] / 1e3, t["episode_length"], c=colour, ls=ls, lw=lw, label=label)
        if run != "E":  # collisions carry no reward in run E, so they were not logged
            ax[1].plot(t["step"] / 1e3, smooth(-t["r_collision"] * 10, 15), c=colour, ls=ls, lw=lw)
    ax[0].set(ylabel="Episode length (steps)", ylim=(0, 860), yticks=[0, 200, 400, 600])
    ax[1].set(ylabel="Collisions per 1,000 steps", ylim=(0, 5), xlabel="Training steps (thousands)")
    ax[0].legend(ncol=2, fontsize=7.5, loc="upper left", handlelength=2.2, columnspacing=1,
                 labelspacing=0.25)
    for a, name in zip(ax, "ab"):
        a.text(0.985, 0.97, f"({name})", transform=a.transAxes, ha="right", va="top")
    f.tight_layout(pad=0.3)
    f.savefig(out / "fig2_training.png", dpi=600)
    plt.close(f)


def fig_checkpoints(out: Path) -> None:
    c = load_checkpoints("G")
    x = np.array([p["step"] for p in c]) / 1e3
    y = np.array([p["median_return"] for p in c])
    ok = np.array([p["collision_free"] for p in c])
    t = load_training("G")
    f, a = plt.subplots(figsize=(WIDTH, 2.15))
    a.plot(x, y, c="#b9c4cd", lw=0.7, zorder=1)
    a.scatter(x[~ok], y[~ok], s=8, c="#50606e", zorder=2, label="Collision in at least one flight")
    a.scatter(x[ok], y[ok], s=24, c=RED, marker="D", zorder=3, label="No collision in five flights")
    a.plot(t["step"] / 1e3, t["episode_return"], c=BLUE, lw=1.4, label="Training return")
    a.set(ylim=(-60, 2050), yticks=[0, 500, 1000, 1500], ylabel="Return",
          xlabel="Training steps (thousands)")
    a.legend(fontsize=7.5, loc="upper left", labelspacing=0.25, handlelength=1.6)
    f.tight_layout(pad=0.3)
    f.savefig(out / "fig3_checkpoints.png", dpi=600)
    plt.close(f)


def fig_long_runs(out: Path) -> None:
    f, a = plt.subplots(figsize=(WIDTH, 2.1))
    for runs, colour, ls, label, lw in (
        ("S", GOLD, "-", "S: SAC, single frame", 1.3), ("F", RED, "-", "F: PPO, single frame", 1.3),
        ("BI", BLUE, "-", "B, I: PPO, four frames", 1.3), ("G", BLUE, "--", "G: PPO, four frames", 1.1),
        ("H", BLUE, ":", "H: PPO, four frames", 1.1),
    ):
        parts = [load_training(r) for r in runs]
        a.plot(np.concatenate([p["step"] for p in parts]) / 1e3,
               np.concatenate([p["episode_return"] for p in parts]), c=colour, ls=ls, lw=lw, label=label)
    a.set(ylim=(-150, 1450), xlabel="Training steps (thousands)", ylabel="Training return")
    a.legend(fontsize=7.2, loc="center right", bbox_to_anchor=(1.0, 0.53), labelspacing=0.2, handlelength=2)
    f.tight_layout(pad=0.3)
    f.savefig(out / "fig4_long_runs.png", dpi=600)
    plt.close(f)


def fig_paths(out: Path) -> None:
    f, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.35), gridspec_kw={"wspace": 0.12})
    for a, (run, title, colour, bar) in zip(ax, [("F", "(a) Run F", RED, 10), ("S", "(b) Run S", GOLD, 50),
                                                ("B", "(c) Run B", BLUE, 100)]):
        p = load_flight(run, 1)["xy"][:, ::-1]  # east to the right, north up
        mid, size = (p.max(0) + p.min(0)) / 2, np.ptp(p, axis=0)
        h = max(size[1] * 1.25, size[0] * 1.25 * 1.75)
        a.plot(*p.T, c=colour, lw=1)
        a.plot(*p[0], "o", c="k", ms=4)
        a.plot(*p[-1], "s", mfc="w", mec="k", ms=4)
        a.set(xlim=(mid[0] - h / 3.5, mid[0] + h / 3.5), ylim=(mid[1] - 0.56 * h, mid[1] + 0.5 * h),
              aspect="equal", xticks=[], yticks=[])
        a.grid(False)
        for s in a.spines.values():
            s.set_visible(True)
            s.set_color("#bbb")
        y = mid[1] - 0.52 * h
        a.plot([mid[0] - bar / 2, mid[0] + bar / 2], [y, y], c="k", lw=1.4)
        a.text(mid[0], y + 0.015 * h, f"{bar} m", ha="center", va="bottom", fontsize=7.5)
        a.set_title(title, fontsize=8, pad=3)
    f.savefig(out / "fig5_paths.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(f)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "figures")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    for draw in (fig_system, fig_training, fig_checkpoints, fig_long_runs, fig_paths):
        draw(out)
    print(f"Wrote {len(list(out.glob('fig*.png')))} figures to {out}")


if __name__ == "__main__":
    main()
