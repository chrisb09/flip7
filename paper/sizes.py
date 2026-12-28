"""Rebuild fixed-size tables and matched policy contrasts."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
field = pd.read_csv(root / "field.csv").set_index(["variant_id", "players"]).sort_index()
paired = pd.read_csv(root / "paired.csv")
assert len(field) == 282 and field.index.is_unique and field.games.eq(2000).all()
assert len(paired) == 24 and paired.games.eq(3000).all()
assert (field.number_cards_per_round <= field.draws_per_round).all()
assert (field.seven_sum * 7 <= field.number_cards_sum).all()

with (root / "size_rows.tex").open("w") as out:
    for i, name in [(28, "Number-only 25 +SC"), (14, "Full 29 +SC"),
                    (36, "One-step gain"), (45, "Always draw")]:
        for n, r in field.loc[i].iterrows():
            print(name if n == 3 else "", n, f"{100*r.win_mean:.2f}",
                  f"{r.score_mean:.1f}", f"{r.rounds_mean:.2f}",
                  f"{r.draws_per_round:.2f}", f"{r.number_cards_per_round:.2f}",
                  f"{100*r.seven_per_round:.2f}", f"{100*r.no_turn_per_round:.1f}",
                  sep=" & ", end=" \\\\\n", file=out)
        if i != 45:
            print(r"\midrule", file=out)

with (root / "paired_200_rows.tex").open("w") as out:
    labels = {
        "Numbers 25": "Number-only 25 +SC",
        "Full 27": "Full-score 27 +SC",
        "Full 29": "Full-score 29 +SC",
        "One-step": "One-step gain",
    }
    for key, label in labels.items():
        sub = paired[paired.policy == key]
        ge = sub.ge200_pct.mean()
        win = sub.win_pct.mean()
        loss = sub.loss_ge200_pct.mean()
        conv = 100.0 * win / ge
        r3 = sub[sub["size"] == 3].iloc[0]
        r8 = sub[sub["size"] == 8].iloc[0]
        print(
            label,
            f"{ge:.2f}",
            f"{win:.2f}",
            f"{loss:.2f}",
            f"{conv:.2f}",
            f"{r3.cond_win_ge200_pct:.1f}",
            f"{r8.cond_win_ge200_pct:.1f}",
            sep=" & ",
            end=" \\\\\n",
            file=out,
        )

# Independent cells: average within each fixed cutoff grid, then difference.
for start in (0, 9):
    a, b = [field.loc[start+j:start+j+8] for j in (0, 18)]
    for key, se, scale in (("win_mean", "win_se", 100), ("score_mean", "score_se", 1),
                           ("seven_per_round", "seven_se", 100),
                           ("draws_per_round", "draws_se", 1)):
        print(start, key, scale*(b[key].mean()-a[key].mean()),
              1.96*scale*np.linalg.norm(np.r_[a[se], b[se]])/len(a))

ink = "#17344a"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "text.color": ink,
                     "xtick.color": ink, "ytick.color": ink, "axes.labelcolor": ink})
fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.65), sharey=True)
for ax, (key, se, title) in zip(axes, [("win_gap_pp", "gap_se_pp", "Win difference (pp)"),
                                      ("score_gap", "score_gap_se", "Final points difference")]):
    ax.axvline(0, color=ink, lw=1)
    ax.set_yticks(range(3, 9))
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#e1eaec")
    ax.tick_params(length=0, pad=5)
    ax.set_title(title, fontsize=11, weight="bold", color=ink)
    for j, (name, color, marker) in enumerate(zip(
            ("Full 27", "Full 29", "One-step"), ("#006e77", "#b7471c", ink), "os^")):
        rows = paired[paired.policy == name]
        ax.errorbar(rows[key], rows["size"]+.23*(j-1), xerr=1.96*rows[se],
                    fmt=marker, ms=4, color=color, label=name, capsize=2, lw=1.15)
        print(name, key, rows[key].mean(), 1.96*np.linalg.norm(rows[se])/6)
axes[0].invert_yaxis()
axes[0].set_ylabel("Players at table")
axes[0].legend(loc="upper left", bbox_to_anchor=(0, -.09), ncol=3, frameon=False)
fig.savefig(root / "paired.pdf", bbox_inches="tight", metadata={"CreationDate": None})

# Absolute levels by cutoff, not a ranking of the noisiest cells.
fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.65), sharex=True, sharey="row")
for col, start in enumerate((0, 9)):
    axes[0, col].set_title(("Plain", "Draw while protected")[col], weight="bold", color=ink)
    for row, (key, se, scale) in enumerate([("win_mean", "win_se", 100), ("score_mean", "score_se", 1)]):
        ax = axes[row, col]
        ax.grid(axis="y", color="#dce6ea")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_xticks(range(24, 33))
        for offset, label, color, marker in [(0, "Full score", "#b7471c", "s--"),
                                             (18, "Numbers only", "#006e77", "o-")]:
            cells = field.loc[start+offset:start+offset+8].groupby("cutoff")
            mu = cells[key].mean()*scale
            margin = cells[se].agg(np.linalg.norm)*1.96*scale/6
            ax.errorbar(mu.index+(.08 if offset else -.08), mu, yerr=margin,
                        color=color, fmt=marker, label=label, ms=4, capsize=2, lw=1.1)
axes[0, 0].set_ylabel("Wins (%)")
axes[1, 0].set_ylabel("Final points")
axes[1, 0].legend(loc="upper left", bbox_to_anchor=(.22, -.15), ncol=2, frameon=False)
fig.savefig(root / "field-cutoffs.pdf", bbox_inches="tight", metadata={"CreationDate": None})
