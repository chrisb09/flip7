"""Plot the full-deck results and write the solo table."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
with (root / "solo/results.csv").open() as f:
    data = {(r["rule"], int(r["cutoff"]), int(r["override"])): r for r in csv.DictReader(f)}
cuts = np.arange(22, 30)


def value(rule, cutoff=0, sc=False, metric="points"):
    return float(data[rule, cutoff, sc][metric])


policies = [
    ("Always draw", "always", 0, False),
    ("Full 27 plain", "full", 27, False),
    ("Full 25 +SC", "full", 25, True),
    ("Full 26 +SC", "full", 26, True),
    ("Full 27 +SC", "full", 27, True),
    ("Number-only 24 plain", "numbers", 24, False),
    ("Number-only 25 plain", "numbers", 25, False),
    ("Number-only 23 +SC", "numbers", 23, True),
    (r"\textbf{Number-only 24 +SC}", "numbers", 24, True),
    ("Number-only 25 +SC", "numbers", 25, True),
    ("One-turn gain", "resolved", 0, False),
    ("One-step gain", "legacy", 0, False),
    (r"\textbf{Bellman optimal}", "optimal", 0, False),
]
with (root / "solo/rows.tex").open("w") as out:
    for label, *key in policies:
        mean = value(*key)
        surv = 100 * value(*key, "survival")
        seven = 100 * value(*key, "seven")
        print(f"{label} & {mean:.4f} & {value('optimal')-mean:.4f} & {surv:.2f} & {seven:.3f}",
              r"\\", file=out)

ink, teal, rust = "#17344a", "#006e77", "#b7471c"
mpl.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "text.color": ink,
                     "axes.labelcolor": ink, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "axes.titlepad": 9,
                     "xtick.color": ink, "ytick.color": ink,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#a3b6bf",
                     "axes.axisbelow": True, "grid.color": "#d8e2e6"})


def save(fig, name):
    fig.savefig(root / f"{name}.pdf", bbox_inches="tight", pad_inches=.04,
                metadata={"CreationDate": None})
    plt.close(fig)


fig, axs = plt.subplots(2, 1, figsize=(6.55, 4.65), sharey=True)
fig.subplots_adjust(hspace=.63)
for ax, sc in zip(axs, (True, False)):
    scores = [value("full", c, sc) for c in cuts]
    numbers = [value("numbers", c, sc) for c in cuts]
    assert cuts[np.argmax(scores)] == (26 if sc else 27)
    assert cuts[np.argmax(numbers)] == (24 if sc else 25)
    ax.set_title("A    Draw while protected (+SC)" if sc else "B    Plain cutoff", loc="left")
    ax.set_xticks(cuts)
    ax.grid(axis="y")
    ax.tick_params(length=0, pad=5)
    ax.set_ylabel("Points per round")
    ax.plot(cuts, numbers, "o-", color=teal, label="Number cards only", lw=1.7)
    ax.plot(cuts, scores, "s--", color=rust, label="Full score", lw=1.7, ms=5)
    ax.margins(y=.17)
axs[0].legend(loc="lower center", bbox_to_anchor=(.5, 1.22), ncol=2, frameon=False)
axs[-1].set_xlabel("Stopping cutoff", labelpad=6)
save(fig, "bases")

fig, ax = plt.subplots(figsize=(6.55, 2.85))
labels = ["24 numbers plain", "24 numbers +SC", "One-turn gain", "One-step gain", "Optimal solo", "Always draw"]
rates = [100 * value(*policies[i][1:], "seven") for i in (5, 8, 10, 11, 12, 0)]
ax.set_yticks(range(len(labels)), labels)
ax.set_xscale("log")
ax.set_xlim(.015, 36)
ax.set_xticks([.02, .05, .1, .2, .5, 1, 2, 5, 10, 20],
              [".02", ".05", ".1", ".2", ".5", "1", "2", "5", "10", "20"])
ax.set_ylim(len(labels)-.5, -.5)
ax.tick_params(length=0, pad=6)
ax.grid(axis="both")
for i, v in enumerate(rates):
    ax.plot(v, i, "o", ms=7, color=rust if i == 5 else teal)
    ax.annotate(f"{v:.3f}%", (v, i), xytext=(8, 0), textcoords="offset points",
                va="center", bbox={"facecolor": "white", "pad": .5, "edgecolor": "none"})
ax.set_xlabel("Solo rounds ending with seven distinct numbers (%, log scale)", labelpad=6)
save(fig, "seven-rates")
