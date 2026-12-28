"""Plot exact solo results. Run after exact.py and sevens.py."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
full = json.loads((root / "exact_results.json").read_text())["rows"]
with (root / "sevens.csv").open() as f:
    raw = list(csv.DictReader(f))
cuts = np.arange(24, 33)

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
    scores = [r["avg_score"] for r in full if r["cutoff"] in cuts
              and r["second_chance_override"] == sc]
    numbers = [float(r["points"]) for r in raw if r["override"] == str(int(sc))
               and r["cutoff"] in set(map(str, cuts))]
    assert cuts[np.argmax(scores)] == 27 and cuts[np.argmax(numbers)] == 25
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
labels = ["27 plain", "27 +SC", "25 numbers +SC", "One-step gain", "Optimal solo", "Always draw"]
rates = [full[4]["flip7_pct"], full[13]["flip7_pct"],
         float(next(r["seven_pct"] for r in raw if r["cutoff"] == "25" and r["override"] == "1")),
         full[-2]["flip7_pct"], full[-1]["flip7_pct"], float(raw[0]["seven_pct"])]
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
