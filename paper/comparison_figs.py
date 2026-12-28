"""Rebuild the interleaved mixed-pool and controlled-matchup displays."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
INK = "#17344a"


def write_rows(name, rows):
    (ROOT / name).write_text("".join(" & ".join(row) + " \\\\\n" for row in rows))


def paired_displays(data):
    policies = {
        "Numbers 25": "Number-only 25 +SC",
        "Full 27": "Full 27 +SC",
        "Full 29": "Full 29 +SC",
        "One-step": "One-step gain",
    }
    rows = []
    for policy, label in policies.items():
        group = data[data.policy == policy].set_index("size")
        reach, win = group[["ge200_pct", "win_pct"]].mean()
        conditional = group.cond_win_ge200_pct
        rows.append([label, f"{reach:.2f}", f"{win:.2f}", f"{reach - win:.2f}",
                     f"{100 * win / reach:.2f}", f"{conditional.loc[3]:.1f}",
                     f"{conditional.loc[8]:.1f}"])
    write_rows("paired_interleaved_rows.tex", rows)

    fig, axes = plt.subplots(2, 1, figsize=(3.55, 3.8), sharex=True, layout="constrained")
    for ax, metric, stderr, title in [
        (axes[0], "win_gap_pp", "gap_se_pp", "A  Win-rate difference (pp)"),
        (axes[1], "score_gap", "score_gap_se", "B  Final-score difference (points)"),
    ]:
        ax.axhline(0, color=INK, lw=0.8)
        ax.grid(axis="y", color="#dce6ea")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=9, weight="bold", loc="left")
        for policy, color, marker, offset in [
            ("Full 27", "#006e77", "o", -0.16),
            ("Full 29", "#b7471c", "s", 0.0),
            ("One-step", INK, "^", 0.16),
        ]:
            group = data[data.policy == policy]
            ax.errorbar(group["size"] + offset, group[metric], yerr=1.96 * group[stderr],
                        fmt=marker, ms=3.5, color=color, label=policies[policy], capsize=2)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False,
                   fontsize=7.6, columnspacing=0.8, handletextpad=0.4)
    axes[1].set_xticks(range(3, 9))
    axes[1].set_xlabel("Players")
    fig.savefig(ROOT / "paired_interleaved.pdf", bbox_inches="tight",
                metadata={"CreationDate": None})
    plt.close(fig)


def matchup_rows(data):
    rows = []
    for row in data.itertuples():
        focal = row.focal_policy if row.focal_policy == "One-step gain" else f"Full {row.focal_policy}"
        opponent = row.opponent_policy.replace("26 plain", "Full 26 plain")
        margin = (row.delta_win_ci_high - row.delta_win_ci_low) / 2
        rows.append([focal, opponent, f"{row.focal_win_pct:.1f}", f"{row.copy_win_pct:.1f}",
                      f"${row.delta_win_pp:+.1f}\\pm{margin:.1f}$"])
    write_rows("matchups_interleaved_rows.tex", rows)


if __name__ == "__main__":
    mpl.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "text.color": INK})
    paired_displays(pd.read_csv(ROOT / "paired_interleaved.csv"))
    matchup_rows(pd.read_csv(ROOT / "matchups_interleaved.csv"))
