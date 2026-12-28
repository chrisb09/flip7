"""Reconcile replayed score histograms with the saved games and plot their tails."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
primary = json.loads((root / "fixed_results.json").read_text())["mp_random_seat"]
hist = defaultdict(list)
with (root / "lineups_scores.csv").open() as f:
    for row in csv.DictReader(f):
        hist[row["policy"]].append((int(row["score"]), int(row["won"]), int(row["count"])))

def describe(entries):
    score, win, count = np.array(entries).T
    assert set(win) == {0, 1} and count.sum() == primary["games"]
    mean = np.average(score, weights=count)
    se = np.sqrt(np.average((score-mean)**2, weights=count) / count.sum())
    return (mean, se, np.average(win, weights=count) * 100,
            np.average(score, weights=count * win), np.average(score, weights=count * (1-win)))

scores = {}
for label, entries in hist.items():
    mean, se, pct, won, lost = describe(entries)
    matches = [i for i, row in enumerate(primary["rows"])
               if abs(row["avg_score"]-mean) < 1e-8 and abs(row["win_rate"]-pct) < 1e-8]
    assert len(matches) == 1, (label, mean, pct)
    scores[matches[0]] = entries
    print(label, f"mean {mean:.3f} +/- {1.96*se:.3f}, wins {pct:.3f}%, "
                 f"winner mean {won:.3f}, other mean {lost:.3f}")

mpl.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "text.color": "#17344a",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#a3b6bf"})
fig, ax = plt.subplots(figsize=(6.55, 1.95))
ax.set_axisbelow(True)
ax.grid(axis="y", color="#d8e2e6")
ax.tick_params(length=0, pad=5, colors="#17344a")
edges = np.arange(0, 361, 20)
for i, color, shift in [(9, "#b7471c", -4), (14, "#006e77", 4)]:
    score, win, count = np.array(scores[i]).T
    assert score.min() >= 0 and score.max() < edges[-1]
    freq, _ = np.histogram(score, edges, weights=count)
    ax.bar(edges[:-1]+10+shift, 100*freq/count.sum(), width=8,
           color=color, label=f"{i+15} +SC", hatch="//" if i == 9 else None,
           edgecolor="white", linewidth=.3)
    print(i+15, "under 100 / 200+ (%)", 100*freq[:5].sum()/count.sum(),
          100*freq[10:].sum()/count.sum())
ax.axvline(200, color="#17344a", ls=":", lw=1.3)
ax.set_xticks(np.arange(0, 361, 40))
ax.set_xlim(0, 360)
ax.set_ylabel("Games (%)")
ax.set_xlabel("Final score (20-point bins)", labelpad=5)
ax.legend(loc="upper left", frameon=False)
fig.savefig(root / "scores.pdf", bbox_inches="tight", pad_inches=.04,
            metadata={"CreationDate": None})
