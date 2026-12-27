"""Report figures from the saved training records (validation data only). evaluate.py reuses three of them.

train.py calls this after every epoch. To redraw:  .venv/Scripts/python src/plot_training.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import error_curve, error_rates

TRAINING = Path(__file__).resolve().parents[1] / "results" / "training"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
KINDS = {"mask3d": "3D mask", "paper_mask": "Paper mask", "print": "Print", "replay": "Replay"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "lines.linewidth": 2,
    "lines.solid_capstyle": "round", "legend.frameon": False, "savefig.dpi": 300})


def save(figure, path):
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def epoch_axis(axis, last):
    axis.set_xlabel("Epoch")
    axis.set_xlim(0.5, max(last, 2) + 0.5)
    axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))


def mark_best(axis, epoch):
    axis.axvline(epoch, color=MUTED, linewidth=1.5, dashes=(4, 2.7), zorder=1)
    axis.annotate(f"best: epoch {epoch}", (epoch, 1), xycoords=("data", "axes fraction"), xytext=(4, -2),
                  textcoords="offset points", color=MUTED, fontsize=8.5, va="top")


def draw_error_curve(scores, tau, name, path, split="validation"):
    """BPCER against APCER over every threshold, with the frozen threshold marked."""
    bpcer, apcer = error_curve(scores, np.unique(np.r_[0, scores.score, 1.01]))
    figure, axis = plt.subplots(figsize=(4.6, 4.2))
    axis.plot(100 * apcer, 100 * bpcer, color=BLUE)
    errors = error_rates(scores, tau)
    x, y = 100 * errors["APCER"], 100 * errors["BPCER"]
    axis.plot(x, y, "o", color=ORANGE, markersize=9, markeredgecolor="white", markeredgewidth=2, zorder=3)
    axis.annotate(f"frozen τ = {tau:.3f}\nAPCER {x:.1f}%, BPCER {y:.1f}%", (x, y), xytext=(12, 12),
                  textcoords="offset points", fontsize=9)
    limit = min(100, max(20, 4 * max(x, y)))
    axis.set(title=f"{name}: {split} error curve", xlabel="APCER: attacks accepted (%)",
             ylabel="BPCER: live faces rejected (%)", xlim=(0, limit), ylim=(0, limit))
    save(figure, path)


def draw_score_distribution(scores, tau, name, path, split="validation"):
    """How the live scores of live faces and attacks are spread."""
    figure, axes = plt.subplots(2, 1, figsize=(6.4, 4.2), sharex=True)
    for axis, label, color, title in ((axes[0], 1, BLUE, "Live faces"), (axes[1], 0, ORANGE, "Attacks")):
        part = scores[scores.label == label].score
        axis.hist(part, bins=np.linspace(0, 1, 41), weights=np.full(len(part), 100 / len(part)),
                  color=color, rwidth=0.88)
        axis.axvline(tau, color=MUTED, linewidth=1.5, dashes=(4, 2.7))
        axis.set_ylabel("Share (%)")
        axis.set_title(title, fontsize=10)
    on_left = tau > 0.6
    axes[0].annotate(f"τ = {tau:.3f}", (tau, 0.95), xycoords=("data", "axes fraction"), color=MUTED, fontsize=9,
                     xytext=(-5 if on_left else 5, 0), textcoords="offset points", ha="right" if on_left else "left", va="top")
    axes[1].set_xlabel("Live score (accepted at or above τ)")
    figure.suptitle(f"{name}: {split} scores", x=0.125, ha="left", fontsize=11, fontweight="bold")
    save(figure, path)


def draw_error_by_type(scores, tau, name, path, split="validation"):
    """Live faces rejected, and attacks of each type accepted, at the threshold."""
    errors = error_rates(scores, tau)
    labels = ["Live rejected (BPCER)"] + [f"{KINDS[k]} accepted" for k in KINDS]
    values = [100 * errors["BPCER"]] + [100 * errors[f"APCER_{k}"] for k in KINDS]
    counts = [errors["n_live"]] + [errors[f"n_{k}"] for k in KINDS]
    figure, axis = plt.subplots(figsize=(6.4, 2.9))
    axis.barh(range(5), values, height=0.55, color=[ORANGE] + [BLUE] * 4)
    for i, value in enumerate(values):
        axis.annotate(f"{value:.1f}%", (value, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
    axis.set_yticks(range(5), [f"{a} (n = {n:,})" for a, n in zip(labels, counts)])
    axis.invert_yaxis()
    axis.grid(axis="y", visible=False)
    axis.set(title=f"{name}: {split} error by type at τ = {tau:.3f}", xlabel="Error (%)")
    axis.set_xlim(0, max(1, 1.15 * max(values)))
    save(figure, path)


def draw_model_figures(folder):
    """Loss, error by epoch, error curve, score distribution and error by attack type for one network."""
    history = pd.read_csv(folder / "history.csv")
    scores = pd.read_csv(folder / "val_scores.csv")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    name = f"{summary['model'].capitalize()} CNN"
    best, tau = summary["best_validation"], summary["best_validation"]["tau"]
    marker = {"marker": "o", "markersize": 4.5} if len(history) < 3 else {}

    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    axis.plot(history.epoch, history.train_loss, color=BLUE, label="Training", **marker)
    axis.plot(history.epoch, history.val_loss, color=ORANGE, label="Validation", **marker)
    axis.set(title=f"{name}: loss by epoch", ylabel="Binary cross-entropy")
    axis.set_ylim(bottom=0, top=1.12 * max(history.train_loss.max(), history.val_loss.max()))
    epoch_axis(axis, len(history))
    mark_best(axis, best["epoch"])
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2)
    save(figure, folder / "loss.png")

    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    for column, color, label in (("ACER", BLUE, "ACER"), ("BPCER", ORANGE, "BPCER (live rejected)"),
                                 ("APCER", AQUA, "APCER (attacks accepted)")):
        axis.plot(history.epoch, 100 * history[column], color=color, label=label, **marker)
    axis.set(title=f"{name}: validation error by epoch", ylabel="Error (%)")
    axis.set_ylim(0, 1.15 * 100 * history[["BPCER", "APCER"]].max().max())
    epoch_axis(axis, len(history))
    mark_best(axis, best["epoch"])
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=3)
    save(figure, folder / "validation_error.png")

    draw_error_curve(scores, tau, name, folder / "error_curve.png")
    draw_score_distribution(scores, tau, name, folder / "score_distribution.png")
    draw_error_by_type(scores, tau, name, folder / "error_by_type.png")


def draw_comparison(folders, out):
    """Validation ACER by epoch for both networks."""
    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    last = top = 0
    for folder, color, shift in zip(folders, (BLUE, ORANGE), (9, -17)):
        history = pd.read_csv(folder / "history.csv")
        axis.plot(history.epoch, 100 * history.ACER, color=color, label=f"{folder.name.capitalize()} CNN")
        low = history.loc[history.ACER.idxmin()]
        axis.plot(low.epoch, 100 * low.ACER, "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=2)
        axis.annotate(f"{100 * low.ACER:.2f}%", (low.epoch, 100 * low.ACER), xytext=(0, shift),
                      textcoords="offset points", ha="center", fontsize=9)
        last, top = max(last, len(history)), max(top, 100 * history.ACER.max())
    axis.set(title="Validation ACER by epoch (dot: best epoch)", ylabel="ACER (%)", ylim=(0, 1.1 * top))
    epoch_axis(axis, last)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2)
    save(figure, out)


if __name__ == "__main__":
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else TRAINING
    ready = [base / n for n in ("reference", "deep") if (base / n / "history.csv").exists()]
    for item in ready:
        draw_model_figures(item)
    if len(ready) == 2:
        draw_comparison(ready, base / "comparison.png")
