"""Rebuild the manuscript's vector figures and results tables from the saved runs."""
import csv
import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
data = json.loads((root / "fixed_results.json").read_text())
solo, random_seat, first, pool = (data[key]["rows"] for key in
                                  ("solo", "mp_random_seat", "mp_sweep", "pool_100k"))
assert len(solo) == len(random_seat) == len(first) == 29
assert all(a["variant"] == b["variant"] == c["variant"]
           for a, b, c in zip(solo, random_seat, first))
cuts = np.arange(24, 33)
with (root / "cutoffs.csv").open("w") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow("cutoff solo plainCI soloSC scCI wins winCI winsSC winSCCI".split())
    for i, c in enumerate(cuts):
        pair = [c]
        for rows, key in [(solo, "avg_score"), (random_seat, "win_rate")]:
            for j, suffix in [(i, "noSC"), (i+9, "+SC")]:
                row = rows[j]
                assert row["variant"] == f"stop@{c} (draw<={c-1}) {suffix}"
                pair.extend((round(row[key], 6), round(1.96 * row["se"], 6)))
        writer.writerow(pair)
names = [f"{c}{suffix}" for suffix in (" plain", " +SC") for c in cuts] + [
    "One-step gain", "GLM multiplayer", "Claude multiplayer", "Gemini +SC",
    "Gemini", "Score lookup", "Improved random", "Regression random",
    "Fixed draw count", "Always draw", "Coin flip"]
pool_names = {a["variant"]: name for a, name in zip(solo[18:], names[18:])}
pool_names.update(Draw_Till_Thirty_Strategy="30 plain",
                  Draw_Till_Thirty_Or_Second_Chance_Strategy="30 +SC",
                  Claude_Strategy="26 plain (Claude)",
                  Claude_Second_Chance_Strategy="26 +SC (Claude)")

ink, blue, rust = "#17344a", "#006e77", "#b7471c"
mpl.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "text.color": ink,
                     "axes.labelcolor": ink, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "axes.titlepad": 10,
                     "xtick.color": ink, "ytick.color": ink,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#a3b6bf",
                     "axes.axisbelow": True, "grid.color": "#d8e2e6"})


def save(fig, name):
    fig.savefig(root / f"{name}.pdf", bbox_inches="tight", pad_inches=.04,
                metadata={"CreationDate": None})
    plt.close(fig)


def curves(rows, fields, filename):
    fig, axes = plt.subplots(2, 1, figsize=(6.55, 4.65))
    fig.subplots_adjust(hspace=.64)
    for ax, (field, title) in zip(axes, fields):
        ax.set_title(title, loc="left")
        ax.grid(axis="y")
        ax.tick_params(length=0, pad=5)
        ax.set_xticks(cuts)
        ax.set_xlim(23.7, 32.3)
        if field == "avg_score" and rows is random_seat:
            ax.set_yticks([150, 155, 160, 165])
        for start, label, colour, fmt in [(0, "Plain cutoff", rust, "s--"),
                                         (9, "Draw while protected (+SC)", blue, "o-")]:
            series = rows[start:start+9]
            y = np.array([a[field] for a in series])
            if field == "valid_pct":
                # The two series nearly coincide. Show protection-aware rounds only.
                if not start:
                    continue
                err = 1.96 * np.sqrt(y * (100-y) / data["solo"]["rounds"])
            elif field == "avg_score" and rows is random_seat:
                err = None  # The original game totals have no second moment.
            else:
                err = [1.96 * a["se"] for a in series]
            ax.errorbar(cuts, y, yerr=err, fmt=fmt, label=label, color=colour,
                        capsize=3, markersize=5, linewidth=1.6, elinewidth=1.2)
    axes[0].legend(loc="lower center", bbox_to_anchor=(.5, 1.21),
                   ncol=2, frameon=False, handlelength=2.7)
    axes[-1].set_xlabel("Stopping cutoff (points)", labelpad=6)
    save(fig, filename)


curves(solo, [("avg_score", "A    Mean points per solo round"),
              ("valid_pct", "B    Rounds completed without busting (%)   ·   +SC only")], "solo")
curves(random_seat, [("avg_score", "A    Mean final score (points per game)"),
                     ("win_rate", "B    Games won, including ties (%)")], "multiplayer")


def differences(rows, field):
    for i, j in [(14, 5), (14, 11), (14, 15), (18, 14)]:
        yield (rows[i][field] - rows[j][field],
               1.96 * math.hypot(rows[i]["se"], rows[j]["se"]))


fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.45), sharey=True)
fig.subplots_adjust(wspace=.24)
for ax, rows, field, title in zip(axes, [solo, random_seat], ["avg_score", "win_rate"],
                                  ["Solo points", "Win rate (pp)"]):
    ax.set_title(title)
    ax.axvline(0, color=ink, lw=1.2)
    ax.set_yticks(range(4), ["29 +SC − 29 plain", "29 +SC − 26 +SC",
                             "29 +SC − 30 +SC", "One-step − 29 +SC"])
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="y")
    ax.set_ylim(3.35, -.65)
    for n, (d, h) in enumerate(differences(rows, field)):
        ax.errorbar(d, n, xerr=h, fmt="o", capsize=4, color=blue, lw=2)
        ax.text(d, n-.25, f"{d:+.3f}", ha="center", fontsize=9,
                bbox={"facecolor": "white", "pad": .8, "edgecolor": "none"})
    ax.margins(x=.14)
save(fig, "contrasts")

# All opponent coefficients for a single candidate; the regression output
# stores win effects as proportions, not percentage points.
with (root / "lineups_associations.csv").open() as f:
    effects = {(r["opponent"], r["outcome"]): r for r in csv.DictReader(f)
               if r["policy"] == "29+SC"}
opponents = sorted(pool_names, key=lambda j: -float(effects[j, "win"]["effect"]))
fig, axes = plt.subplots(1, 2, figsize=(5.65, 4.65), sharey=True)
fig.subplots_adjust(wspace=.16)
for ax, outcome, scale, title in zip(axes, ["win", "score"], [100, 1],
                                     ["Win difference (pp)", "Final points"]):
    rows = [effects[j, outcome] for j in opponents]
    d = np.array([float(r["effect"]) * scale for r in rows])
    h = np.array([float(r["high"]) * scale for r in rows]) - d
    ax.axvline(0, color=ink, linewidth=1)
    ax.grid(axis="y")
    ax.tick_params(length=0, pad=6)
    ax.set_title(title)
    ax.set_yticks(range(15), [pool_names[j] for j in opponents])
    ax.set_ylim(14.55, -.55)
    ax.set_xticks([-6, -3, 0, 3, 6, 9])
    ax.set_xlim(-7, 9.5)
    for i, (v, margin) in enumerate(zip(d, h)):
        ax.errorbar(v, i, xerr=margin, fmt="o", markersize=4, capsize=3,
                    lw=1.5, color=blue if v >= 0 else rust)
save(fig, "opponents")


def table_rows(order, design):
    for i in order:
        s, r, f = solo[i], random_seat[i], first[i]
        if design == "solo":
            cells = [s["avg_score"], 1.96*s["se"], s["valid_pct"],
                     100*s["avg_score"]/s["valid_pct"], s["flip7_pct"]]
        else:
            cells = [r["avg_score"], r["avg_rounds"], r["win_rate"],
                     1.96*r["se"], f["win_rate"]]
        yield [names[i]] + [f"{v:.3f}" if design == "solo" and j == 4
                            else f"{v:.2f}" for j, v in enumerate(cells)]


with (root / "results.tex").open("w") as out:
    def macro(name, rows, breaks):
        print(r"\newcommand{\%s}{%%" % name, file=out)
        for n, cells in enumerate(rows):
            if n in breaks:
                print(r"\midrule", file=out)
            print(" & ".join(cells) + r"\\", file=out)
        print("}", file=out)

    for design in ("solo", "multi"):
        macro(design+"Rows", table_rows(range(29), design), [9, 18])
    macro("poolRows", ([pool_names[r["strategy"]], f'{r["games_played"]:,}',
                        f'{r["wins"]:,}', f'{r["avg_score"]:.2f}', f'{r["win_rate"]:.2f}']
                       for r in pool), [])
    with (root / "timing.csv").open() as timings:
        rows = list(csv.DictReader(timings))
    assert len(rows) == len(names)
    macro("timingRows", ([name, r["decision_us_best"], r["decision_us_median"],
                           r["solo_ms_per_round_median"], r["solo_decisions_per_round"],
                           r["mp_ms_per_game_median"], r["mp_decisions_per_game"]]
                          for name, r in zip(names, rows)), [9, 18])
