#!/usr/bin/env python3
"""Simulate a 36-player, two-stage six-seat elimination tournament.

Six copies of each of six policies enter Stage 1 (six 6-player tables).
One unique winner advances from each table; the six qualifiers are
reshuffled and play a fresh 6-player final with scores reset. Tied leaders
at or above 200 continue playing rounds together until one player leads.

Outputs:
    paper/bracket.csv
    paper/bracket_meta.csv
    paper/bracket_rows.tex
    paper/bracket.pdf

With --interleaved, all four filenames use bracket_interleaved instead.
--tex --interleaved renders only those interleaved tables and figures.
"""

import argparse
import csv
import hashlib
import math
import multiprocessing as mp
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import reproduce
import interleaved

HERE = Path(__file__).resolve().parent
SEED = 20260904
BATCHES = 60
COPIES = 6

POLICIES = (
    ("One-step gain", "Objective_Gain_Strategy", None, None),
    ("Number-only 25 +SC", "number_cutoff", 25, True),
    ("Full-score 27 +SC", "cutoff", 27, True),
    ("Full-score 29 +SC", "cutoff", 29, True),
    ("Gemini +SC", "Gemini_Second_Chance_Strategy", None, None),
    ("26 plain", "cutoff", 26, False),
)


def make_factory(ns, spec):
    _, kind, cutoff, use_sc = spec
    if kind == "number_cutoff":
        class NumberSumCutoff(ns["Cutoff_Strategy"]):
            def _draw_card(self, hand):
                if self.use_second_chance and "Second Chance" in hand:
                    return True
                return sum(v for v in hand if isinstance(v, int)) < self.cutoff

        return lambda c=cutoff, sc=use_sc: NumberSumCutoff(c, use_second_chance=sc)
    if kind == "cutoff":
        return lambda c=cutoff, sc=use_sc: ns["Cutoff_Strategy"](c, use_second_chance=sc)
    return ns[kind]


def play_unique_game(ns, factories, use_interleaved=False):
    """Play six-player game until a unique leader reaches >= 200 points."""
    players = [factory() for factory in factories]
    if use_interleaved:
        result = interleaved.simulate_game(players)
        return (result["winner_ids"][0], result["scores"], result["rounds_played"],
                result["tie_rounds"], result["overtook"])
    scores = [0] * len(players)
    rounds = 0
    tie_rounds = 0
    first_tie_leaders = None
    while rounds < 500:
        round_results = ns["_simulate_round"](players)
        rounds += 1
        for i, val in enumerate(round_results):
            scores[i] += val
        top = max(scores)
        if top >= 200:
            leaders = [i for i, s in enumerate(scores) if s == top]
            if len(leaders) == 1:
                winner = leaders[0]
                overtook = (
                    first_tie_leaders is not None and winner not in first_tie_leaders
                )
                return winner, scores, rounds, tie_rounds, overtook
            if first_tie_leaders is None:
                first_tie_leaders = set(leaders)
            tie_rounds += 1
    raise RuntimeError("Exceeded 500 rounds without a unique winner")


def self_check(ns):
    """Verify tie-breaker logic, NumberSumCutoff semantics, and game parity."""
    # 1. Synthetic tie at exactly 200, repeated tie, then resolution
    seq1 = iter([
        [200, 200, 150, 100, 100, 100],
        [0, 0, 0, 0, 0, 0],
        [5, 10, 0, 0, 0, 0],
    ])
    mock_ns = {
        "_simulate_round": lambda _players: next(seq1),
        "Cutoff_Strategy": ns["Cutoff_Strategy"],
    }
    w, s, r, tr, ov = play_unique_game(mock_ns, [lambda: None] * 6)
    assert (w, s[w], r, tr, ov) == (1, 210, 3, 2, False)

    # 2. Synthetic tie above 200 where a trailing player overtakes
    seq2 = iter([
        [205, 205, 198, 150, 120, 110],
        [0, 0, 12, 0, 0, 0],
    ])
    mock_ns["_simulate_round"] = lambda _players: next(seq2)
    w, s, r, tr, ov = play_unique_game(mock_ns, [lambda: None] * 6)
    assert (w, s[w], r, tr, ov) == (2, 210, 2, 1, True)

    # 3. Number-only 25 +SC decision semantics
    n25 = make_factory(ns, POLICIES[1])()
    assert n25._draw_card([10, 8, "+10"]) is True
    assert n25._draw_card([10, 8, "x2"]) is True
    assert n25._draw_card([12, 11, 2]) is False
    assert n25._draw_card([12, 11, 2, "Second Chance"]) is True

    # 4. Parity with simulate_game whenever no tie occurs
    factories = [make_factory(ns, spec) for spec in POLICIES]
    checked_unique = 0
    for seed in range(9000, 9024):
        random.seed(seed)
        ref = ns["simulate_game"]([f() for f in factories])
        ref_rng = random.getstate()
        if len(ref["winner_ids"]) == 1:
            random.seed(seed)
            w, s, r, tr, ov = play_unique_game(ns, factories)
            assert w == ref["winner_ids"][0]
            assert s == ref["scores"]
            assert r == ref["rounds_played"]
            assert tr == 0 and not ov
            assert random.getstate() == ref_rng
            checked_unique += 1
    assert checked_unique >= 20


def run_batch(args):
    batch_id, n_brackets, use_interleaved = args
    ns = reproduce._NS
    factories = [make_factory(ns, spec) for spec in POLICIES]
    n_policies = len(POLICIES)
    table_rng = random.Random(SEED + batch_id)

    rows = []
    for _ in range(n_brackets):
        entrants = [idx for idx in range(n_policies) for _ in range(COPIES)]
        table_rng.shuffle(entrants)

        advance = [0] * n_policies
        finalists = []
        stage1_rounds = 0
        stage1_tie_games = 0
        stage1_tie_rounds = 0
        stage1_overtook = 0

        for t in range(6):
            seat_ids = entrants[6 * t : 6 * (t + 1)]
            random.seed(table_rng.getrandbits(128))
            winner_seat, _, rounds, tie_rounds, overtook = play_unique_game(
                ns, [factories[idx] for idx in seat_ids], use_interleaved
            )
            winner_idx = seat_ids[winner_seat]
            advance[winner_idx] += 1
            finalists.append(winner_idx)
            stage1_rounds += rounds
            stage1_tie_games += int(tie_rounds > 0)
            stage1_tie_rounds += tie_rounds
            stage1_overtook += int(overtook)

        table_rng.shuffle(finalists)
        random.seed(table_rng.getrandbits(128))
        final_seat, final_scores, final_rounds, final_tie_rounds, final_overtook = (
            play_unique_game(ns, [factories[idx] for idx in finalists], use_interleaved)
        )
        champion = finalists[final_seat]
        rows.append(
            (
                advance,
                champion,
                stage1_rounds,
                stage1_tie_games,
                stage1_tie_rounds,
                stage1_overtook,
                final_rounds,
                int(final_tie_rounds > 0),
                final_tie_rounds,
                int(final_overtook),
                final_scores[final_seat],
            )
        )
    return rows


def summarize(brackets_data):
    n = len(brackets_data)
    n_policies = len(POLICIES)
    summary_rows = []
    for idx, (label, kind, cutoff, sc) in enumerate(POLICIES):
        adv_counts = [b[0][idx] for b in brackets_data]
        win_flags = [int(b[1] == idx) for b in brackets_data]

        sum_adv = sum(adv_counts)
        sum_win = sum(win_flags)
        p_adv = sum_adv / (COPIES * n)
        p_title = sum_win / (COPIES * n)
        title_share = sum_win / n
        p_cond = sum_win / sum_adv

        # Tournament-level standard errors (each 36-entrant bracket is 1 cluster)
        adv_props = [a / COPIES for a in adv_counts]
        title_props = [w / COPIES for w in win_flags]
        se_adv = math.sqrt(
            sum((x - p_adv) ** 2 for x in adv_props) / (n * (n - 1))
        )
        se_title = math.sqrt(
            sum((x - p_title) ** 2 for x in title_props) / (n * (n - 1))
        )
        se_share = COPIES * se_title
        se_cond = (
            math.sqrt(
                n / (n - 1) * sum((w - p_cond * a) ** 2 for w, a in zip(win_flags, adv_counts))
            )
            / sum_adv
        )

        # Selection gap: P(win final | advance) - P(advance), cluster delta-method SE
        sel_gap = p_cond - p_adv
        # Gradient wrt (a_t, w_t): d/da = -w_bar / a_bar^2 - 1/COPIES; d/dw = 1/a_bar
        a_bar = sum_adv / n
        grad_a = -p_cond / a_bar - 1.0 / COPIES
        grad_w = 1.0 / a_bar
        u_vals = [grad_a * (a - a_bar) + grad_w * (w - title_share) for a, w in zip(adv_counts, win_flags)]
        se_sel = math.sqrt(sum(u * u for u in u_vals) / (n * (n - 1)))

        # Distribution of copies in final (0..6)
        copy_hist = [sum(1 for a in adv_counts if a == k) for k in range(7)]
        mean_final_copies_given_any = (
            sum(a for a in adv_counts if a > 0) / sum(1 for a in adv_counts if a > 0)
        )

        summary_rows.append(
            dict(
                policy=label,
                brackets=n,
                entrants=COPIES * n,
                advance_count=sum_adv,
                title_count=sum_win,
                advance_pct=100 * p_adv,
                advance_se_pp=100 * se_adv,
                cond_win_pct=100 * p_cond,
                cond_win_se_pp=100 * se_cond,
                title_pct=100 * p_title,
                title_se_pp=100 * se_title,
                naive_sq_pct=100 * (p_adv ** 2),
                title_share_pct=100 * title_share,
                title_share_se_pp=100 * se_share,
                selection_gap_pp=100 * sel_gap,
                selection_gap_se_pp=100 * se_sel,
                mean_final_copies_if_present=mean_final_copies_given_any,
                **{f"final_copies_{k}": copy_hist[k] for k in range(7)},
            )
        )

    summary_rows.sort(key=lambda r: r["title_pct"], reverse=True)
    assert sum(r["advance_count"] for r in summary_rows) == COPIES * n
    assert sum(r["title_count"] for r in summary_rows) == n
    assert abs(sum(r["advance_pct"] for r in summary_rows) - 100.0) < 1e-9
    assert abs(sum(r["title_share_pct"] for r in summary_rows) - 100.0) < 1e-9
    assert abs(sum(r["title_pct"] for r in summary_rows) - 100.0 / COPIES) < 1e-9

    stats = dict(
        brackets=n,
        total_games=7 * n,
        stage1_games=6 * n,
        final_games=n,
        stage1_mean_rounds=sum(b[2] for b in brackets_data) / (6 * n),
        final_mean_rounds=sum(b[6] for b in brackets_data) / n,
        stage1_tie_games=sum(b[3] for b in brackets_data),
        stage1_tie_rounds=sum(b[4] for b in brackets_data),
        stage1_overtook=sum(b[5] for b in brackets_data),
        final_tie_games=sum(b[7] for b in brackets_data),
        final_tie_rounds=sum(b[8] for b in brackets_data),
        final_overtook=sum(b[9] for b in brackets_data),
        mean_champion_score=sum(b[10] for b in brackets_data) / n,
    )
    return summary_rows, stats


def build_outputs(csv_path=HERE / "bracket.csv", *, use_interleaved=False):
    df = pd.read_csv(csv_path)
    stem = "bracket_interleaved" if use_interleaved else "bracket"
    if use_interleaved:
        df["policy"] = df["policy"].replace({"26 plain": "Full 26 plain"})
    with (HERE / f"{stem}_rows.tex").open("w") as out:
        for _, r in df.iterrows():
            print(
                r.policy,
                f"{r.advance_pct:.2f} $\\pm$ {1.96*r.advance_se_pp:.2f}",
                f"{r.cond_win_pct:.2f} $\\pm$ {1.96*r.cond_win_se_pp:.2f}",
                f"{r.title_pct:.2f} $\\pm$ {1.96*r.title_se_pp:.2f}",
                f"{r.naive_sq_pct:.2f}",
                f"{r.title_share_pct:.1f}",
                sep=" & ",
                end=" \\\\\n",
                file=out,
            )

    ink = "#17344a"
    sea = "#006e77"
    rust = "#b7471c"
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 11 if use_interleaved else 10,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.labelcolor": ink,
        }
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 3.8) if use_interleaved else (7.1, 3.35), sharey=True)
    y = list(range(len(df)))

    ax = axes[0]
    ax.axvline(100 / 6, color="#8aa0a8", ls="--", lw=1, label="Null 16.67%")
    ax.errorbar(
        df["advance_pct"],
        [i - 0.14 for i in y],
        xerr=1.96 * df["advance_se_pp"],
        fmt="o",
        color=sea,
        ms=4.5,
        capsize=2,
        lw=1.2,
        label="Stage 1: P(advance)",
    )
    ax.errorbar(
        df["cond_win_pct"],
        [i + 0.14 for i in y],
        xerr=1.96 * df["cond_win_se_pp"],
        fmt="s",
        color=rust,
        ms=4.5,
        capsize=2,
        lw=1.2,
        label="Stage 2: P(win final | advance)",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(df["policy"])
    ax.invert_yaxis()
    ax.set_xlabel("Success probability (%)")
    ax.set_title("Stage-specific win rates", fontsize=11, weight="bold", color=ink)
    ax.grid(axis="y", color="#e1eaec")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=1, frameon=False,
              fontsize=10 if use_interleaved else 8.8)

    ax = axes[1]
    ax.axvline(100 / 36, color="#8aa0a8", ls="--", lw=1, label="Null 2.78%")
    ax.errorbar(
        df["title_pct"],
        [i - 0.10 for i in y],
        xerr=1.96 * df["title_se_pp"],
        fmt="o",
        color=ink,
        ms=4.5,
        capsize=2,
        lw=1.2,
        label="Observed P(title)",
    )
    ax.plot(
        df["naive_sq_pct"],
        [i + 0.10 for i in y],
        "D",
        mfc="white",
        mec=rust,
        mew=1.3,
        ms=4.5,
        linestyle="none",
        label=r"Naive $P(\mathrm{advance})^2$",
    )
    ax.set_xlabel("Title probability per entrant (%)" if use_interleaved else "Per-entrant title probability (%)")
    ax.set_title("Title rate vs. squared advance rate", fontsize=11, weight="bold", color=ink)
    ax.grid(axis="y", color="#e1eaec")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=1, frameon=False,
              fontsize=10 if use_interleaved else 8.8)

    fig.subplots_adjust(wspace=0.14)
    fig.savefig(HERE / f"{stem}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--brackets", type=int, default=6000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--tex", action="store_true")
    parser.add_argument("--interleaved", action="store_true",
                        help="publisher rules engine; separate interleaved CSV/TeX/PDF")
    args = parser.parse_args()
    if args.tex:
        build_outputs(HERE / ("bracket_interleaved.csv" if args.interleaved else "bracket.csv"),
                      use_interleaved=args.interleaved)
        return

    ns = reproduce.load_notebook_namespace(reproduce.DEFAULT_NB)
    self_check(ns)

    n_brackets = 120 if args.smoke else args.brackets
    batches = min(BATCHES, n_brackets)
    base, rem = divmod(n_brackets, batches)
    jobs = [(b, base + (1 if b < rem else 0), args.interleaved) for b in range(batches)]

    start = time.perf_counter()
    with mp.Pool(
        args.workers, initializer=reproduce.init_worker, initargs=(reproduce.DEFAULT_NB,)
    ) as pool:
        results = pool.map(run_batch, jobs, chunksize=1)
    elapsed = time.perf_counter() - start

    flat = [row for chunk in results for row in chunk]
    summary_rows, stats = summarize(flat)

    if args.smoke:
        print(f"Smoke OK: {len(flat)} brackets in {elapsed:.2f}s")
        for r in summary_rows:
            print(
                f"  {r['policy']:20s} adv={r['advance_pct']:.2f}% "
                f"cond={r['cond_win_pct']:.2f}% title={r['title_pct']:.2f}% "
                f"(sq={r['naive_sq_pct']:.2f}%)"
            )
        return

    suffix = "_interleaved" if args.interleaved else ""
    write_csv(HERE / f"bracket{suffix}.csv", summary_rows)
    meta_rows = [
        {"key": k, "value": v}
        for k, v in {
            "seed": SEED,
            "batches": batches,
            "workers": args.workers,
            "elapsed_seconds": elapsed,
            f"sha256_{reproduce.DEFAULT_NB.relative_to(HERE.parent)}":
                hashlib.sha256(reproduce.DEFAULT_NB.read_bytes()).hexdigest(),
            "sha256_paper/bracket.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            **({"sha256_paper/interleaved.py": hashlib.sha256(
                (HERE / "interleaved.py").read_bytes()).hexdigest(),
                "engine": "publisher_3.1_interleaved"} if args.interleaved else {}),
            **stats,
        }.items()
    ]
    write_csv(HERE / f"bracket{suffix}_meta.csv", meta_rows)
    build_outputs(HERE / f"bracket{suffix}.csv", use_interleaved=args.interleaved)
    print(f"{n_brackets} brackets ({stats['total_games']} games) in {elapsed:.2f}s")
    for r in summary_rows:
        print(
            f"  {r['policy']:20s} adv={r['advance_pct']:.2f}% "
            f"cond={r['cond_win_pct']:.2f}% title={r['title_pct']:.2f}% "
            f"(sq={r['naive_sq_pct']:.2f}%)"
        )


if __name__ == "__main__":
    main()
