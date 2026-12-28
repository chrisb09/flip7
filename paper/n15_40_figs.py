"""Generate IEEE-sized vector figures and LaTeX table fragments from n15_40 and solo CSVs."""
from pathlib import Path
import json
import math
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INK = "#17344a"
TEAL = "#006e77"
GRID = "#d8e2e6"

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "font.size": 8.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titleweight": "bold",
    "axes.titlesize": 9.2,
    "axes.titlepad": 6,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": "#a3b6bf",
    "axes.axisbelow": True,
    "grid.color": GRID,
})


def save_pdf(fig, name):
    fig.savefig(ROOT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03,
                metadata={"CreationDate": None})
    plt.close(fig)


def make_heatmap(df):
    piv = df.pivot(index="cutoff", columns="players", values="win_share_pct")
    col_mean = piv.mean(axis=0)
    rel_pct = piv.sub(col_mean, axis=1).div(col_mean, axis=1) * 100.0

    cmap = LinearSegmentedColormap.from_list(
        "rust_mist_sea", ["#c85a32", "#f6ede8", "#f8fafb", "#d8ecee", TEAL]
    )
    norm = TwoSlopeNorm(vmin=-55.0, vcenter=0.0, vmax=35.0)

    fig, ax = plt.subplots(figsize=(3.55, 5.15))
    x_edges = np.arange(len(piv.columns) + 1) - 0.5
    y_edges = np.arange(len(piv.index) + 1) - 0.5
    im = ax.pcolormesh(x_edges, y_edges, rel_pct.values, cmap=cmap, norm=norm)
    ax.invert_yaxis()

    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f"{n}P" for n in piv.columns], fontsize=8.0, weight="bold")
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([str(c) for c in piv.index], fontsize=7.5)
    ax.set_ylabel("Number-only +SC cutoff", fontsize=8.5, weight="bold", labelpad=5)

    col_max_rows = piv.values.argmax(axis=0)
    cutoffs = list(piv.index)
    players = list(piv.columns)
    for r_idx in range(len(cutoffs)):
        for c_idx in range(len(players)):
            val = piv.iloc[r_idx, c_idx]
            is_max = (r_idx == col_max_rows[c_idx])
            ax.text(
                c_idx, r_idx, f"{val:.2f}",
                ha="center", va="center",
                color="black",
                fontsize=6.7,
                weight="bold" if is_max else "normal",
            )
            if is_max:
                ax.add_patch(Rectangle(
                    (c_idx - 0.47, r_idx - 0.45), 0.94, 0.90,
                    fill=False, edgecolor=INK, linewidth=1.35, zorder=4
                ))

    ax.set_xticks(np.arange(-0.5, len(players), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(cutoffs), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.8)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=0, pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.solids.set_rasterized(False)
    cbar.set_ticks([-50, -25, 0, 15, 30])
    cbar.ax.tick_params(labelsize=7.0, length=0)
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:+.0f}%" if x != 0 else "0%"))
    cbar.set_label("Relative difference vs. column mean", fontsize=7.8, labelpad=4)
    cbar.outline.set_visible(False)

    save_pdf(fig, "n15_40_heatmap")


def make_objectives(df):
    fig, axs = plt.subplots(3, 1, figsize=(3.55, 4.25), sharex=True,
                            layout="constrained")
    for ax, (metric, label, title) in zip(axs, [
        ("score_mean", "Points", "A  Mean final score"),
        ("ge200_pct", "Rate (%)", "B  Reaching 200 points"),
        ("win_share_pct", "Rate (%)", "C  Winning"),
    ]):
        ax.set_title(title, loc="left")
        ax.set_ylabel(label)
        ax.grid(axis="y")
        ax.tick_params(length=0, pad=4)
        values = df.groupby("cutoff")[metric].mean()
        best = values.idxmax()
        ax.plot(values.index, values, "o-", color=TEAL, ms=2.4, lw=1.15)
        ax.plot(best, values[best], "o", color=TEAL, ms=5, zorder=5)
        ax.text(0.98, 0.08, f"Peak: {best}", ha="right",
                transform=ax.transAxes, fontsize=7.5,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1})
    axs[-1].set_xticks([15, 18, 21, 24, 27, 30, 33, 36, 40])
    axs[-1].set_xlabel("Number-only +SC cutoff")
    save_pdf(fig, "n15_40_objectives")


def write_tables(df):
    offset_policies = [
        (f"${offset}+N$", df[df.cutoff == offset + df.players])
        for offset in range(20, 26)
    ]
    benchmarks = [
        ("Fixed 26", df[df.cutoff == 26]),
        ("Per-size maximum", df.loc[df.groupby("players").win_share_pct.idxmax()]),
    ]
    offset_rows = []
    for label, cells in offset_policies + benchmarks:
        win, points, reach, loss = cells[
            ["win_share_pct", "score_mean", "ge200_pct", "loss_ge200_pct"]
        ].mean()
        offset_rows.append(
            rf"{label} & {win:.3f} & {points:.2f} & {reach:.2f} & {loss:.2f} \\"
        )
    offset_rows.insert(len(offset_policies), r"\midrule")
    (ROOT / "n15_40_dyn_rows.tex").write_text("\n".join(offset_rows) + "\n")

    # Full 26-row cutoff matrix for appendix.
    piv = df.pivot(index="cutoff", columns="players", values="win_share_pct")
    agg = df.groupby("cutoff").agg(
        win_share_pct=("win_share_pct", "mean"),
        score_mean=("score_mean", "mean"),
        ge200_pct=("ge200_pct", "mean"),
        loss_ge200_pct=("loss_ge200_pct", "mean"),
        seven_pct=("seven_per_round_pct", "mean"),
    )
    col_max = {n: piv[n].idxmax() for n in range(3, 9)}
    mat_rows = []
    for c in range(15, 41):
        cells = []
        for n in range(3, 9):
            v = piv.loc[c, n]
            cells.append(rf"\textbf{{{v:.2f}}}" if c == col_max[n] else f"{v:.2f}")
        r = agg.loc[c]
        mat_rows.append(
            f"{c} & " + " & ".join(cells) +
            f" & {r.win_share_pct:.2f} & {r.score_mean:.1f} & {r.ge200_pct:.2f} & {r.loss_ge200_pct:.2f} & {r.seven_pct:.2f} \\\\"
        )
    (ROOT / "n15_40_matrix_rows.tex").write_text("\n".join(mat_rows) + "\n")

    # Solo summary rows from exact_results.json, hands_cutoffs.csv and sevens.csv.
    exact_all = json.loads((ROOT / "exact_results.json").read_text())["rows"]
    hc = pd.read_csv(ROOT / "hands_cutoffs.csv")
    sev = pd.read_csv(ROOT / "sevens.csv")

    def get_hc(c, sc, basis):
        return hc[(hc.cutoff == c) & (hc.second_chance_override == sc) & (hc.decision_basis == basis)].iloc[0]

    always_row = sev[sev.cutoff == "always"].iloc[0]
    one_step = next(r for r in exact_all if r.get("one_step"))
    opt = next(r for r in exact_all if r.get("optimal"))

    solo_lines = []
    for label, mean, surv, seven, draws in [
        ("Always draw", always_row.points, always_row.survival_pct, always_row.seven_pct, always_row.draws),
        ("Full 25 plain", get_hc(25, 0, "full_score").avg_score, get_hc(25, 0, "full_score").valid_pct, get_hc(25, 0, "full_score").flip7_pct, get_hc(25, 0, "full_score").avg_total_draws),
        ("Full 27 plain", get_hc(27, 0, "full_score").avg_score, get_hc(27, 0, "full_score").valid_pct, get_hc(27, 0, "full_score").flip7_pct, get_hc(27, 0, "full_score").avg_total_draws),
        ("Full 29 plain", get_hc(29, 0, "full_score").avg_score, get_hc(29, 0, "full_score").valid_pct, get_hc(29, 0, "full_score").flip7_pct, get_hc(29, 0, "full_score").avg_total_draws),
        ("Full 25 +SC", get_hc(25, 1, "full_score").avg_score, get_hc(25, 1, "full_score").valid_pct, get_hc(25, 1, "full_score").flip7_pct, get_hc(25, 1, "full_score").avg_total_draws),
        ("Full 27 +SC", get_hc(27, 1, "full_score").avg_score, get_hc(27, 1, "full_score").valid_pct, get_hc(27, 1, "full_score").flip7_pct, get_hc(27, 1, "full_score").avg_total_draws),
        ("Full 29 +SC", get_hc(29, 1, "full_score").avg_score, get_hc(29, 1, "full_score").valid_pct, get_hc(29, 1, "full_score").flip7_pct, get_hc(29, 1, "full_score").avg_total_draws),
        ("Number-only 25 plain", get_hc(25, 0, "number_only").avg_score, get_hc(25, 0, "number_only").valid_pct, get_hc(25, 0, "number_only").flip7_pct, get_hc(25, 0, "number_only").avg_total_draws),
        ("Number-only 24 +SC", get_hc(24, 1, "number_only").avg_score, get_hc(24, 1, "number_only").valid_pct, get_hc(24, 1, "number_only").flip7_pct, get_hc(24, 1, "number_only").avg_total_draws),
        (r"\textbf{Number-only 25 +SC}", get_hc(25, 1, "number_only").avg_score, get_hc(25, 1, "number_only").valid_pct, get_hc(25, 1, "number_only").flip7_pct, get_hc(25, 1, "number_only").avg_total_draws),
        ("Number-only 27 +SC", get_hc(27, 1, "number_only").avg_score, get_hc(27, 1, "number_only").valid_pct, get_hc(27, 1, "number_only").flip7_pct, get_hc(27, 1, "number_only").avg_total_draws),
        ("One-step gain", one_step["avg_score"], one_step["valid_pct"], one_step["flip7_pct"], float("nan")),
        (r"\textbf{Bellman optimal (DP)}", opt["avg_score"], opt["valid_pct"], opt["flip7_pct"], float("nan")),
    ]:
        shortfall = opt["avg_score"] - mean
        d_str = "--" if np.isnan(draws) else f"{draws:.3f}"
        solo_lines.append(
            f"{label} & {mean:.3f} & {shortfall:.3f} & {surv:.2f} & {seven:.3f} & {d_str} \\\\"
        )
    (ROOT / "solo_compact_rows.tex").write_text("\n".join(solo_lines) + "\n")


def print_win_contrasts(data):
    cov = pd.read_csv(ROOT / "n15_40_interleaved_joint.csv").set_index(
        ["players", "cutoff", "other_cutoff"]
    ).win_share_ratio_cov
    cells = data.set_index(["players", "cutoff"])
    win = 100 * cells.win_share_sum / cells.games_appeared
    for label, cutoffs in [
        ("26 vs 27", [(26, 27)] * 6),
        ("26 vs 25", [(26, 25)] * 6),
        ("21+N vs 26", [(21 + n, 26) for n in range(3, 9)]),
    ]:
        pairs = list(zip(range(3, 9), cutoffs))
        gap = sum(win.loc[n, a] - win.loc[n, b] for n, (a, b) in pairs) / 6
        variance = sum(cov.loc[n, a, a] + cov.loc[n, b, b] - 2*cov.loc[n, a, b]
                       for n, (a, b) in pairs) / 36
        margin = 1.96 * 100 * math.sqrt(variance)
        print(f"{label}: {gap:+.3f} pp ({gap-margin:+.3f}, {gap+margin:+.3f})")


def main():
    df = pd.read_csv(ROOT / "n15_40_interleaved.csv")
    make_heatmap(df)
    make_objectives(df)
    write_tables(df)
    print_win_contrasts(df)
    print("Generated n15_40_heatmap.pdf, n15_40_objectives.pdf, and LaTeX rows for the solo and cutoff tables.")


if __name__ == "__main__":
    main()
