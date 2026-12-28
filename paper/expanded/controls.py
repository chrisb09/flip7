#!/usr/bin/env python3
"""Reproducible analysis, LaTeX table rows, and comparison PDF for controls.cpp.

Usage:
    python3 paper/expanded/controls.py --data-dir paper/expanded/controls_out
    python3 paper/expanded/controls.py --data-dir /tmp/opencode/smoke --out-dir /tmp/opencode/smoke

Reads CSVs emitted by controls.cpp and writes (into --out-dir):
    controls_paired_rows.tex            per-policy paired metrics (3-8, 9-18, overall)
    controls_paired_contrast_rows.tex   paired contrasts (26 vs 25, 227, 402; etc.)
    controls_matchups_rows.tex          controlled 3-player matchup rows
    controls_bracket_rows.tex           36-player bracket rows (cluster CIs)
    controls_comparison.pdf             single 4-panel comparison figure
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_DIR = ROOT / "data" / "controls"

INK = "#17344a"
SEA = "#006e77"
RUST = "#b7471c"
GOLD = "#b07d16"
SLATE = "#6b7c8a"
GRID = "#dce6ea"

Z95 = 1.959963984540054


def fmt_num(val: float, digits: int = 2) -> str:
    if pd.isna(val) or not math.isfinite(float(val)):
        return "--"
    return f"{float(val):.{digits}f}"


def fmt_pm(val: float, se: float, digits: int = 2, signed: bool = False) -> str:
    if pd.isna(val) or pd.isna(se) or not (math.isfinite(float(val)) and math.isfinite(float(se))):
        return "--"
    margin = Z95 * float(se)
    v = f"{float(val):+.{digits}f}" if signed else f"{float(val):.{digits}f}"
    return f"${v}\\pm{margin:.{digits}f}$"


def fmt_ci(val: float, lo: float, hi: float, digits: int = 2, signed: bool = True) -> str:
    if any(pd.isna(x) or not math.isfinite(float(x)) for x in (val, lo, hi)):
        return "--"
    v = f"{float(val):+.{digits}f}" if signed else f"{float(val):.{digits}f}"
    return f"{v} [{float(lo):+.{digits}f}, {float(hi):+.{digits}f}]" if signed else f"{v} [{float(lo):.{digits}f}, {float(hi):.{digits}f}]"


def write_rows(path: Path, rows: list[list[str]]) -> None:
    path.write_text("".join(" & ".join(row) + " \\\\\n" for row in rows), encoding="utf-8")


def validate_paired(paired: pd.DataFrame, exh: pd.DataFrame | None) -> None:
    if paired.empty:
        raise ValueError("controls_paired.csv is empty")
    if (paired["winner_lt_200"] > 0).any():
        bad = int(paired["winner_lt_200"].sum())
        print(f"[warn] paired: {bad} games had winner score < 200")
    diff = (paired["ge200_pct"] - (paired["win_pct"] + paired["loss_ge200_pct"])).abs()
    if (paired["winner_lt_200"] == 0).all() and diff.max() > 1e-4:
        raise AssertionError(f"paired ge200 identity violated: max diff={diff.max():.6f}")
    if exh is not None:
        sizes_num = exh[exh["size"].astype(str).str.fullmatch(r"\d+")]
        if len(sizes_num) != paired["size"].nunique():
            raise AssertionError("paired exhaustion size count mismatch")


def validate_matchups(df: pd.DataFrame) -> None:
    if len(df) != 12:
        raise AssertionError(f"expected 12 matchup rows, got {len(df)}")
    if (df["winner_lt_200"] > 0).any():
        print(f"[warn] matchups: {int(df['winner_lt_200'].sum())} games had winner score < 200")
    for r in df.itertuples():
        if not (r.seat0_games == r.seat1_games == r.seat2_games == r.games // 3):
            raise AssertionError(
                f"unbalanced seats for {r.focal_code} vs {r.opponent_code}: "
                f"{r.seat0_games}, {r.seat1_games}, {r.seat2_games}"
            )


def validate_bracket(df: pd.DataFrame, meta: pd.DataFrame | None) -> None:
    if len(df) != 6:
        raise AssertionError(f"expected 6 bracket rows, got {len(df)}")
    n = int(df["brackets"].iloc[0])
    if int(df["advance_count"].sum()) != 6 * n:
        raise AssertionError("bracket advance_count sum != 6 * brackets")
    if int(df["title_count"].sum()) != n:
        raise AssertionError("bracket title_count sum != brackets")
    if abs(df["advance_pct"].sum() - 100.0) > 1e-4:
        raise AssertionError("bracket advance_pct sum != 100")
    if abs(df["title_share_pct"].sum() - 100.0) > 1e-4:
        raise AssertionError("bracket title_share_pct sum != 100")
    if abs(df["title_pct"].sum() - 100.0 / 6.0) > 1e-4:
        raise AssertionError("bracket title_pct sum != 100/6")
    if meta is not None and (meta["winner_lt_200"] > 0).any():
        print(f"[warn] bracket: {int(meta['winner_lt_200'].sum())} games had winner score < 200")


def write_paired_tex(summary: pd.DataFrame, s_contrasts: pd.DataFrame, out_dir: Path) -> None:
    # Equal-sized strata: raw proportions pool exactly across table sizes.
    rows: list[list[str]] = []
    for r in summary.itertuples():
        rows.append([
            str(r.size_group).replace("-", "--"),
            str(r.policy),
            fmt_num(r.mean_score),
            fmt_num(r.ge200_pct, 2),
            fmt_num(r.win_pct, 2),
            fmt_num(r.loss_ge200_pct, 2),
            fmt_num(r.cond_win_ge200_pct, 2),
        ])
    write_rows(out_dir / "controls_paired_rows.tex", rows)

    # Columns: Window & Contrast & dWin (pp, 95% CI) & dScore (95% CI) & d(Win|>=200) (pp, 95% CI)
    label_map = {
        "26_vs_25": "N26+SC $-$ N25+SC",
        "26_vs_227": "N26+SC $-$ F27+SC",
        "26_vs_402": "N26+SC $-$ One-step",
        "25_vs_227": "N25+SC $-$ F27+SC",
        "25_vs_402": "N25+SC $-$ One-step",
        "227_vs_402": "F27+SC $-$ One-step",
    }
    crows: list[list[str]] = []
    for r in s_contrasts.itertuples():
        crows.append([
            str(r.size_group),
            label_map.get(r.contrast, f"{r.policy_a} $-$ {r.policy_b}"),
            fmt_ci(r.win_diff_pp, r.win_diff_ci_low, r.win_diff_ci_high, 2, signed=True),
            fmt_ci(r.score_diff, r.score_diff_ci_low, r.score_diff_ci_high, 2, signed=True),
            fmt_ci(r.cond_win_diff_pp, r.cond_win_diff_ci_low, r.cond_win_diff_ci_high, 2, signed=True),
        ])
    write_rows(out_dir / "controls_paired_contrast_rows.tex", crows)


def write_matchups_tex(df: pd.DataFrame, out_dir: Path) -> None:
    # Focal and mean opponent win rates, followed by their difference.
    rows: list[list[str]] = []
    for r in df.itertuples():
        rows.append([
            str(r.focal_policy),
            str(r.opponent_policy),
            fmt_num(r.focal_win_pct, 1),
            fmt_num(r.copy_win_pct, 1),
            fmt_pm(r.delta_win_pp, r.delta_win_se_pp, 1, signed=True),
        ])
    write_rows(out_dir / "controls_matchups_rows.tex", rows)


def write_bracket_tex(df: pd.DataFrame, out_dir: Path) -> None:
    # Columns matching paper/bracket_interleaved_rows.tex
    rows: list[list[str]] = []
    for r in df.itertuples():
        rows.append([
            str(r.policy),
            fmt_pm(r.advance_pct, r.advance_se_pp, 2),
            fmt_pm(r.cond_win_pct, r.cond_win_se_pp, 2),
            fmt_pm(r.title_pct, r.title_se_pp, 2),
            fmt_num(r.title_share_pct, 1),
        ])
    write_rows(out_dir / "controls_bracket_rows.tex", rows)


def _style_ax(ax: plt.Axes, title: str) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, fontsize=9, weight="bold", loc="left", color=INK)


def _placeholder(ax: plt.Axes, title: str, msg: str) -> None:
    _style_ax(ax, title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.5, 0.5, msg, ha="center", va="center", color=SLATE, fontsize=8, transform=ax.transAxes)


def plot_comparison(
    contrasts: pd.DataFrame | None,
    exhaustion: pd.DataFrame | None,
    matchups: pd.DataFrame | None,
    bracket: pd.DataFrame | None,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.9), layout="constrained")
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # Panel A: Paired win-rate difference vs Number-only 25 +SC across table sizes
    if contrasts is not None and not contrasts.empty:
        _style_ax(ax_a, "A  Paired win-rate gap vs Number-only 25 +SC (pp)")
        ax_a.axhline(0, color=INK, lw=0.8)
        specs = [
            ("26_vs_25", "Number-only 26 +SC", SEA, "o", -0.18),
            ("25_vs_227", "Full 27 +SC", RUST, "s", 0.0),
            ("25_vs_402", "One-step gain", INK, "^", 0.18),
        ]
        all_sizes = sorted(int(s) for s in contrasts["size"].unique())
        if min(all_sizes) <= 8 < max(all_sizes):
            ax_a.axvline(8.5, color=SLATE, ls="--", lw=0.8, alpha=0.8)
            ax_a.text(8.32, 0.97, "3–8", transform=ax_a.get_xaxis_transform(),
                      ha="right", va="top", fontsize=6.5, color=SLATE,
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.85})
            ax_a.text(8.68, 0.97, "9–18", transform=ax_a.get_xaxis_transform(),
                      ha="left", va="top", fontsize=6.5, color=SLATE,
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.85})
        for cname, label, color, marker, offset in specs:
            sub = contrasts[contrasts["contrast"] == cname].copy()
            if sub.empty:
                continue
            sub["size"] = sub["size"].astype(int)
            sub = sub.sort_values("size")
            # For 25_vs_227 and 25_vs_402, flip sign to show (policy - 25 +SC).
            sign = -1.0 if cname.startswith("25_vs_") else 1.0
            y = sign * sub["win_diff_pp"].to_numpy(dtype=float)
            yerr = Z95 * sub["win_diff_se_pp"].to_numpy(dtype=float)
            ax_a.errorbar(
                sub["size"].to_numpy(dtype=float) + offset, y, yerr=yerr,
                fmt=marker, ms=3.5, lw=0.9, capsize=1.8, color=color, label=label,
            )
        ax_a.set_xticks(all_sizes)
        ax_a.tick_params(axis="x", labelsize=7)
        ax_a.set_xlabel("Players (N)")
        ax_a.set_ylabel("Policy − Number-only 25 +SC (pp)")
        ax_a.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False,
            fontsize=6.4, columnspacing=0.8, handletextpad=0.35,
        )
        ax_a.set_title("A  Paired win-rate gap vs Number-only 25 +SC (pp)",
                       fontsize=9, weight="bold", loc="left", color=INK, pad=18)
    else:
        _placeholder(ax_a, "A  Paired win-rate gap vs Number-only 25 +SC", "Paired data not present")

    # Panel B: Deck exhaustion by table size
    if exhaustion is not None and not exhaustion.empty:
        num = exhaustion[exhaustion["size"].astype(str).str.fullmatch(r"\d+")].copy()
        num["size"] = num["size"].astype(int)
        num = num.sort_values("size")
        _style_ax(ax_b, "B  Deck exhaustion rate by table size (%)")
        sizes = num["size"].to_numpy(dtype=float)
        if min(sizes) <= 8 < max(sizes):
            ax_b.axvline(8.5, color=SLATE, ls="--", lw=0.8, alpha=0.8)
        exh_pct = num["exhausted_pct"].to_numpy(dtype=float)
        exh_se = num["exhausted_se_pp"].to_numpy(dtype=float)
        ax_b.errorbar(
            sizes, exh_pct, yerr=Z95 * exh_se,
            fmt="o-", ms=3.6, lw=1.2, capsize=2, color=SEA, label="Per game (4 focal replays)",
        )
        if "any_exhausted_lineup_pct" in num.columns:
            ax_b.plot(
                sizes, num["any_exhausted_lineup_pct"].to_numpy(dtype=float),
                "s--", ms=3.0, lw=0.9, color=RUST, alpha=0.85, label="Any of 4 focal games",
            )
        ax_b.set_xticks(num["size"].tolist())
        ax_b.tick_params(axis="x", labelsize=7)
        ax_b.set_xlabel("Players (N)")
        ax_b.set_ylabel("Affected (%)")
        ax_b.set_ylim(bottom=0)
        ax_b.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
            fontsize=6.4, columnspacing=0.9, handletextpad=0.35,
        )
        ax_b.set_title("B  Rounds ended by the study convention",
                       fontsize=9, weight="bold", loc="left", color=INK, pad=18)
    else:
        _placeholder(ax_b, "B  Deck exhaustion rate by table size", "Exhaustion data not present")

    # Panel C: Controlled 3-player delta win rate
    if matchups is not None and not matchups.empty:
        _style_ax(ax_c, "C  Controlled 3-player delta win rate (pp)")
        ax_c.axhline(0, color=INK, lw=0.8)
        opps = [400, 326, 402]
        opp_labels = ["Always draw", "Full 26 plain", "One-step gain"]
        focals = [
            (25, "Number-only 25 +SC", SEA, "o", -0.22),
            (26, "Number-only 26 +SC", GOLD, "D", -0.07),
            (227, "Full 27 +SC", RUST, "s", 0.07),
            (402, "One-step gain", INK, "^", 0.22),
        ]
        xbase = np.arange(len(opps), dtype=float)
        for code, label, color, marker, offset in focals:
            ys, es, xs = [], [], []
            for xi, opp in enumerate(opps):
                row = matchups[(matchups["focal_code"] == code) & (matchups["opponent_code"] == opp)]
                if not row.empty:
                    xs.append(xbase[xi] + offset)
                    ys.append(float(row["delta_win_pp"].iloc[0]))
                    es.append(Z95 * float(row["delta_win_se_pp"].iloc[0]))
            if xs:
                ax_c.errorbar(xs, ys, yerr=es, fmt=marker, ms=4.2, lw=1.0, capsize=2,
                              color=color, label=label)
        ax_c.set_xticks(xbase)
        ax_c.set_xticklabels(opp_labels, fontsize=7.5)
        ax_c.set_xlabel("Two identical opponents")
        ax_c.set_ylabel("Focal − opponent avg win (pp)")
        ax_c.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
            fontsize=6.4, columnspacing=0.9, handletextpad=0.35,
        )
        ax_c.set_title("C  Three-player win-rate gap (pp)",
                       fontsize=9, weight="bold", loc="left", color=INK, pad=26)
    else:
        _placeholder(ax_c, "C  Controlled 3-player delta win rate", "Matchups data not present")

    # Panel D: 36-player bracket title rate vs naive Adv^2
    if bracket is not None and not bracket.empty:
        _style_ax(ax_d, "D  36-player bracket: title vs naive Adv² (%)")
        df = bracket.sort_values("title_pct", ascending=True).reset_index(drop=True)
        y = np.arange(len(df), dtype=float)
        ax_d.grid(axis="x", color=GRID, linewidth=0.7)
        ax_d.grid(axis="y", visible=False)
        ax_d.axvline(100.0 / 36.0, color=SLATE, ls="--", lw=0.8, alpha=0.8, label="Symmetric (2.78%)")
        ax_d.errorbar(
            df["title_pct"].to_numpy(dtype=float), y + 0.14,
            xerr=Z95 * df["title_se_pp"].to_numpy(dtype=float),
            fmt="o", ms=4.5, lw=1.1, capsize=2, color=SEA, label="Observed title (95% CI)",
        )
        ax_d.plot(
            df["naive_sq_pct"].to_numpy(dtype=float), y - 0.14,
            "s", ms=4.0, color=RUST, label="Naive Adv²",
        )
        ax_d.set_yticks(y)
        ax_d.set_yticklabels(df["policy"].tolist(), fontsize=7.3)
        ax_d.set_xlabel("Title probability per entrant (%)")
        ax_d.set_xlim(left=0)
        ax_d.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
            fontsize=6.4, columnspacing=0.9, handletextpad=0.35,
        )
        ax_d.set_title("D  Tournament titles per entrant (%)",
                       fontsize=9, weight="bold", loc="left", color=INK, pad=26)
    else:
        _placeholder(ax_d, "D  36-player bracket: title vs naive Adv²", "Bracket data not present")

    fig.savefig(out_path, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def read_if_exists(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze controls.cpp outputs and build TeX rows + PDF plot.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DIR, help="Directory with controls_*.csv")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output dir for .tex/.pdf (default: --data-dir)")
    args = parser.parse_args()

    data_dir = args.data_dir
    out_dir = args.out_dir if args.out_dir is not None else data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    mpl.rcParams.update({
        "font.size": 8,
        "pdf.fonttype": 42,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    })

    paired = read_if_exists(data_dir / "controls_paired.csv")
    contrasts = read_if_exists(data_dir / "controls_paired_contrasts.csv")
    p_summary = read_if_exists(data_dir / "controls_paired_summary.csv")
    p_scontrasts = read_if_exists(data_dir / "controls_paired_summary_contrasts.csv")
    exhaustion = read_if_exists(data_dir / "controls_paired_exhaustion.csv")
    matchups = read_if_exists(data_dir / "controls_matchups.csv")
    bracket = read_if_exists(data_dir / "controls_bracket.csv")
    b_meta = read_if_exists(data_dir / "controls_bracket_meta.csv")

    generated: list[str] = []

    if paired is not None:
        validate_paired(paired, exhaustion)
        if p_summary is not None and p_scontrasts is not None:
            write_paired_tex(p_summary, p_scontrasts, out_dir)
            generated.extend(["controls_paired_rows.tex", "controls_paired_contrast_rows.tex"])
        print(f"[paired] validated {len(paired)} rows across {paired['size'].nunique()} sizes")

    if matchups is not None:
        validate_matchups(matchups)
        write_matchups_tex(matchups, out_dir)
        generated.append("controls_matchups_rows.tex")
        print(f"[matchups] validated {len(matchups)} cells, {int(matchups['games'].iloc[0])} games/cell")

    if bracket is not None:
        validate_bracket(bracket, b_meta)
        write_bracket_tex(bracket, out_dir)
        generated.append("controls_bracket_rows.tex")
        print(f"[bracket] validated {len(bracket)} policies, {int(bracket['brackets'].iloc[0])} brackets")

    if any(df is not None for df in (contrasts, exhaustion, matchups, bracket)):
        pdf_path = out_dir / "controls_comparison.pdf"
        plot_comparison(contrasts, exhaustion, matchups, bracket, pdf_path)
        generated.append("controls_comparison.pdf")
        print(f"[plot] wrote {pdf_path}")
    else:
        raise SystemExit(f"No controls_*.csv files found in {data_dir}")

    print("[done] generated:", ", ".join(generated))


if __name__ == "__main__":
    main()
