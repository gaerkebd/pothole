"""Charts for the slides from <results>/all_runs.csv and each run's oxford_per_class.csv.

    python scripts/analysis/plot_metrics.py --results <results dir>
Writes <results>/charts/*.png in the deck's colors.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PAPER, INK, MUTE, RULE = "#FFF1E5", "#33302E", "#66605C", "#CCC1B7"
CLARET, OXFORD_BLUE, TEAL = "#990F3D", "#0F5499", "#0D7680"


def style(ax):
    ax.set_facecolor(PAPER)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTE)
    ax.tick_params(colors=MUTE)
    ax.grid(axis="y", color=RULE, lw=1)
    ax.set_axisbelow(True)


def bars(ax, labels, series, colors, names):
    n = len(series)
    w = 0.8 / n
    for i, (vals, c, nm) in enumerate(zip(series, colors, names)):
        xs = [j + (i - (n - 1) / 2) * w for j in range(len(labels))]
        b = ax.bar(xs, vals, w * 0.92, color=c, label=nm)
        for x, v in zip(xs, vals):
            if pd.notna(v):
                ax.text(x, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=13, color=INK)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, color=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    a = ap.parse_args()
    out = a.results / "charts"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 15, "font.family": "DejaVu Sans"})
    df = pd.read_csv(a.results / "all_runs.csv")
    labels = [r.replace(", ", "\n") for r in df["run"]]

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
    fig.patch.set_facecolor(PAPER)
    style(ax)
    bars(ax, labels, [df.get("foreign_test_mAP50"), df.get("us_eval_mAP50")],
         [MUTE, CLARET], ["Foreign test", "U.S. test"])
    ax.set_ylabel("mAP@0.5", color=MUTE)
    ax.set_ylim(0, max(0.7, (df[["foreign_test_mAP50", "us_eval_mAP50"]].max().max() or 0) + 0.1))
    ax.legend(frameon=False, loc="upper right")
    plt.tight_layout()
    plt.savefig(out / "map_by_run.png", facecolor=PAPER)

    if "oxford_damage_detected" in df:
        fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
        fig.patch.set_facecolor(PAPER)
        style(ax)
        bars(ax, labels, [df["oxford_damage_detected"], df["oxford_pothole_found"], df["oxford_false_alarm"]],
             [CLARET, OXFORD_BLUE, RULE], ["Damage photos flagged", "Potholes found as pothole",
                                            "Clean-road photos flagged"])
        ax.set_ylabel("Share of Oxford photos (conf 0.25)", color=MUTE)
        ax.set_ylim(0, 1.12)
        ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=12)
        plt.tight_layout()
        plt.savefig(out / "oxford_by_run.png", facecolor=PAPER)

    per = []
    for run_dir in sorted(p for p in a.results.iterdir() if (p / "oxford_per_class.csv").exists()):
        d = pd.read_csv(run_dir / "oxford_per_class.csv")
        d["run"] = run_dir.name
        per.append(d)
    if per:
        pd.concat(per).to_csv(a.results / "oxford_all_runs.csv", index=False)
    print(f"Charts in {out}")


if __name__ == "__main__":
    main()
