"""Compare physical-set and random-prefix averages for number-only states."""
import csv
import itertools
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
mass = np.zeros((58, 7))
reward = np.zeros_like(mass)
for k in range(1, 7):
    for hand in itertools.combinations(range(13), k):
        s = sum(hand)
        weight = math.prod(max(1, v) for v in hand)
        duplicates = sum(max(0, v-1) for v in hand)
        safe = 79 - k - duplicates
        numerator = 650 - sum(v*v for v in hand) + 30 + s - duplicates*s
        if k == 6:
            numerator += 15*safe
        mass[s, k] += weight
        reward[s, k] += weight*numerator/(94-k)

scores = np.arange(18, 37)
fig, ax = plt.subplots(figsize=(6.55, 2.85))
mpl.rcParams["pdf.fonttype"] = 42
ax.spines[:].set_visible(False)
ax.set_axisbelow(True)
ax.grid(axis="y", color="#d8e2e6")
ax.axhline(0, color="#17344a", linewidth=1.2)
ax.tick_params(length=0, pad=5, colors="#17344a")
ax.set_xticks(scores[::2])
ax.set_xlabel("Sum of distinct number cards", labelpad=5)
ax.set_ylabel("Mean gain from one draw (points)")
with (root / "weights.csv").open("w") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["weighting", "sum", "mean_gain", "six_card_share"])
    for prefix, fmt, label, colour in [(False, "o-", "Physical sets", "#006e77"),
                                       (True, "s--", "Random prefixes", "#b7471c")]:
        scale = np.array([math.comb(94, k) if prefix else 1 for k in range(7)])
        total = (mass/scale).sum(axis=1)
        gain = (reward/scale).sum(axis=1)/total
        six = mass[:, 6]/scale[6]/total
        cross = 24 if prefix else 32
        assert gain[cross-1] > 0 > gain[cross]
        for s in scores:
            writer.writerow([label, s, gain[s], six[s]])
        ax.plot(scores, gain[scores], fmt, color=colour, label=label, markersize=4.5)
ax.legend(loc="lower left", frameon=False)
fig.savefig(root / "weights.pdf", bbox_inches="tight", pad_inches=.04,
            metadata={"CreationDate": None})
