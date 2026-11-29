"""Multi-seed learning curves (episode return): IQM line + interquartile band, paper style.

Usage (from anywhere):
    uv run docs/figures/multiseed.py

Reads  logs/<algo>/<env>/multiseed/log_seed_<seed>.csv
Writes docs/figures/<name>.png

Line   = IQM (interquartile mean) over seeds at each step: sort the seeds, drop
         int(0.25 * n) from each end, average the rest (same trimming rule as
         scipy.stats.trim_mean). With 5 seeds that is the mean of the middle 3.
Shaded = 25-75th percentile over seeds at each step (spread across seeds,
         NOT a confidence interval of the IQM).
"""

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
COLUMN = "ep/reward_mean"

# name, log dir, title, solved threshold (Gymnasium spec `reward_threshold`)
EXPERIMENTS = [
    ("ppo_lunar_lander", ROOT / "logs/ppo/lunar_lander/multiseed",
     "PPO · LunarLander-v3", 200.0),
    ("dueling_ddqn_cartpole", ROOT / "logs/dqn/dueling_ddqn_cartpole/multiseed",
     "Dueling Double DQN · CartPole-v1", 475.0),
]

# paper style
TEXT = "#000000"
TEXT_2 = "#333333"
SOLVED = "#8c8c8c"
MAIN = "#1f3f8f"
BAND_ALPHA = 0.20


def load_runs(log_dir: Path) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return steps (n_steps,), values (n_steps, n_seeds), seeds."""
    series = {}
    for f in log_dir.glob("log_seed_*.csv"):
        m = re.fullmatch(r"log_seed_(\d+)\.csv", f.name)
        if not m:
            continue
        df = pd.read_csv(f)
        df = df.loc[:, ~df.columns.str.startswith("Unnamed")]  # trailing comma from CsvSink
        series[int(m.group(1))] = df.set_index("step")[COLUMN]
    if not series:
        sys.exit(f"no log_seed_*.csv under {log_dir}")
    seeds = sorted(series)
    table = pd.DataFrame({s: series[s] for s in seeds}).sort_index()
    # keep steps every seed logged; drops the NaN row before the first episode ends
    table = table.dropna(how="any")
    return table.index.to_numpy(), table.to_numpy(), seeds


def iqm(values: np.ndarray) -> np.ndarray:
    """Interquartile mean across seeds (axis 1) at each step."""
    n = values.shape[1]
    cut = int(0.25 * n)
    s = np.sort(values, axis=1)
    return s[:, cut:n - cut].mean(axis=1)


def plot(name, log_dir, title, solved):
    steps, values, seeds = load_runs(log_dir)
    q25, q75 = np.percentile(values, [25, 75], axis=1)

    with plt.rc_context({"font.family": "serif"}):
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        for side in ax.spines.values():
            side.set_color(TEXT)
            side.set_linewidth(0.8)
        ax.tick_params(colors=TEXT_2, labelsize=9, direction="in", top=True, right=True)

        ax.fill_between(steps, q25, q75, color=MAIN, alpha=BAND_ALPHA,
                        linewidth=0, label="25–75th percentile")
        ax.plot(steps, iqm(values), color=MAIN, linewidth=2.0, label="IQM")
        ax.axhline(solved, color=SOLVED, linestyle="--", linewidth=1.0,
                   label=f"solved ({solved:g})")

        ax.set_title(title, loc="left", fontsize=12, color=TEXT)
        ax.set_xlabel("step", fontsize=10, color=TEXT_2)
        ax.set_ylabel("episode return (mean of last 100)", fontsize=10, color=TEXT_2)
        ax.text(1.0, 1.02, f"{len(seeds)} seeds", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9, color=TEXT_2)
        ax.legend(loc="lower right", fontsize=8.5, frameon=False)

        fig.tight_layout()
        out = OUT_DIR / f"{name}.png"
        fig.savefig(out, dpi=150, facecolor="white")
        plt.close(fig)
    print(f"saved {out.relative_to(ROOT)}  (seeds: {', '.join(map(str, seeds))})")


def main():
    for name, log_dir, title, solved in EXPERIMENTS:
        plot(name, log_dir, title, solved)


if __name__ == "__main__":
    main()
