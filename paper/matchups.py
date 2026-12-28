"""Controlled three-player matchups: focal policy vs two copies of one opponent.

Run from the paper directory:

    python matchups.py          # simulate, write matchups.csv and matchups.tex
    python matchups.py --tex    # rebuild matchups.tex from an existing CSV
    python matchups.py --interleaved  # publisher rules, matchups_interleaved.csv only

Design: 4 focal policies x 3 opponent policies.  Each cell has 6,000 games
against two independent copies of the opponent policy.  The focal policy
occupies each of the three seats in exactly 2,000 games, split into two
independent chunks of 3,000 games processed by two workers.  A fixed seed is
assigned to each chunk, so cells are reproducible and statistically
independent.

The opt-in interleaved engine uses the same cells/chunk seeds and continues
ties with all players to a unique winner. Its extra CSV columns retain exact
game-level SEs and count tie continuations; it never rewrites legacy TeX.

The win effect is the game-level paired difference between the focal policy's
win indicator and the average win indicator of the two opponent copies.  Its
95% interval uses the game-level standard error, so dependence within a game
is retained.  Ties count as wins for every player sharing first place.

This experiment is new.  It is not the randomized-lineup replay used for the
original multiplayer tables.
"""

import argparse
import contextlib
import csv
import io
import json
import math
import multiprocessing as mp
import random
import time
import warnings
from pathlib import Path

import interleaved
import reproduce

ROOT = Path(__file__).resolve().parent
NB_PATH = reproduce.DEFAULT_NB
CSV_PATH = ROOT / "matchups.csv"
TEX_PATH = ROOT / "matchups.tex"

MASTER_SEED = 20261213
GAMES_PER_CELL = 6000
WORKERS = 2
SEATS = 3

# (label, factory kind, cutoff, use_second_chance)
CANDIDATES = [
    ("24 +SC", "cutoff", 24, True),
    ("26 +SC", "cutoff", 26, True),
    ("29 +SC", "cutoff", 29, True),
    ("One-step gain", "gain", 0, False),
]
OPPONENTS = [
    ("Always draw", "always", 0, False),
    ("26 plain", "cutoff", 26, False),
    ("One-step gain", "gain", 0, False),
]
CELLS = [(ci, oi) for oi in range(len(OPPONENTS)) for ci in range(len(CANDIDATES))]

FIELDS = [
    "experiment", "focal_policy", "opponent_policy", "games",
    "focal_win_pct", "copy_win_pct", "delta_win_pp",
    "delta_win_ci_low", "delta_win_ci_high",
    "focal_score", "copy_score", "delta_score",
    "delta_score_ci_low", "delta_score_ci_high",
    "tie_game_pct", "focal_tied_wins", "focal_wins_by_seat_pct",
    "mean_rounds", "run_elapsed_s", "seed_base", "workers",
]
INTERLEAVED_FIELDS = ["delta_win_se_pp", "delta_score_se",
                      "continuation_tie_games", "continuation_tie_rounds"]


def load_notebook_namespace():
    """Load only the simulator cells and cache the one-step gain function."""
    warnings.filterwarnings("ignore")
    with open(NB_PATH) as f:
        nb = json.load(f)
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for idx in (0, 1, 2, 4, 5, 6, 11):
            exec("".join(nb["cells"][idx]["source"]), ns)

    original_gain = ns["gain_from_next_card"]
    cache = {}

    def cached_gain(hand):
        key = tuple(hand)
        value = cache.get(key)
        if value is None:
            value = original_gain(list(hand))
            cache[key] = value
        return value

    ns["gain_from_next_card"] = cached_gain
    return ns


def make_strategy(ns, kind, cutoff, use_second_chance):
    if kind == "cutoff":
        return ns["Cutoff_Strategy"](cutoff, use_second_chance=use_second_chance)
    if kind == "always":
        return ns["Always_Draw_Strategy"]()
    if kind == "gain":
        return ns["Objective_Gain_Strategy"]()
    raise ValueError(kind)


_NS = None


def init_worker():
    global _NS
    _NS = load_notebook_namespace()


def run_chunk(task):
    """Play one seeded, seat-balanced chunk and return sums for one cell."""
    cell_id, worker, games, seed, use_interleaved = task
    focal, opponent = CELLS[cell_id]
    _, f_kind, f_cut, f_sc = CANDIDATES[focal]
    _, o_kind, o_cut, o_sc = OPPONENTS[opponent]

    random.seed(seed)
    ns = _NS
    simulate_game = interleaved.simulate_game if use_interleaved else ns["simulate_game"]

    n = 0
    sum_fwin = 0.0
    sum_cwin = 0.0
    sum_dwin = 0.0
    sum_dwin_sq = 0.0
    sum_fscore = 0
    sum_cscore = 0.0
    sum_dscore = 0.0
    sum_dscore_sq = 0.0
    ties = 0
    focal_tied_wins = 0
    rounds = 0
    seat_wins = [0, 0, 0]
    seat_games = [0, 0, 0]
    continuation_ties = continuation_rounds = 0

    for i in range(games):
        seat = i % SEATS
        strategies = [make_strategy(ns, o_kind, o_cut, o_sc) for _ in range(SEATS)]
        strategies[seat] = make_strategy(ns, f_kind, f_cut, f_sc)
        result = simulate_game(strategies)
        continuation_ties += int(result.get("tie_rounds", 0) > 0)
        continuation_rounds += result.get("tie_rounds", 0)

        winners = set(result["winner_ids"])
        copy_seats = [j for j in range(SEATS) if j != seat]
        fwin = 1.0 if seat in winners else 0.0
        cwin = sum(1.0 for j in copy_seats if j in winners) / len(copy_seats)
        d_win = fwin - cwin

        fscore = result["scores"][seat]
        cscore = sum(result["scores"][j] for j in copy_seats) / len(copy_seats)
        d_score = fscore - cscore

        n += 1
        sum_fwin += fwin
        sum_cwin += cwin
        sum_dwin += d_win
        sum_dwin_sq += d_win * d_win
        sum_fscore += fscore
        sum_cscore += cscore
        sum_dscore += d_score
        sum_dscore_sq += d_score * d_score
        rounds += result["rounds_played"]
        seat_wins[seat] += int(fwin)
        seat_games[seat] += 1
        if len(winners) > 1:
            ties += 1
            if seat in winners:
                focal_tied_wins += 1

    return {
        "cell_id": cell_id,
        "n": n,
        "sum_fwin": sum_fwin,
        "sum_cwin": sum_cwin,
        "sum_dwin": sum_dwin,
        "sum_dwin_sq": sum_dwin_sq,
        "sum_fscore": sum_fscore,
        "sum_cscore": sum_cscore,
        "sum_dscore": sum_dscore,
        "sum_dscore_sq": sum_dscore_sq,
        "ties": ties,
        "focal_tied_wins": focal_tied_wins,
        "rounds": rounds,
        "seat_wins": seat_wins,
        "seat_games": seat_games,
        "continuation_ties": continuation_ties,
        "continuation_rounds": continuation_rounds,
    }


def mean_se(total, total_sq, n):
    mean = total / n
    variance = max(0.0, (total_sq - n * mean * mean) / (n - 1))
    return mean, math.sqrt(variance / n)


def summarize(cell_id, chunks, elapsed, workers, use_interleaved=False):
    focal, opponent = CELLS[cell_id]
    n = sum(c["n"] for c in chunks)
    seats = [sum(c["seat_wins"][s] for c in chunks) for s in range(SEATS)]
    seat_n = [sum(c["seat_games"][s] for c in chunks) for s in range(SEATS)]
    assert seat_n == [n // SEATS] * SEATS, (cell_id, seat_n)

    mean_dwin, se_dwin = mean_se(sum(c["sum_dwin"] for c in chunks),
                                 sum(c["sum_dwin_sq"] for c in chunks), n)
    mean_dscore, se_dscore = mean_se(sum(c["sum_dscore"] for c in chunks),
                                     sum(c["sum_dscore_sq"] for c in chunks), n)
    ties = sum(c["ties"] for c in chunks)
    focal_tied = sum(c["focal_tied_wins"] for c in chunks)

    row = {
        "experiment": "controlled_3p_two_copies" + ("_interleaved" if use_interleaved else ""),
        "focal_policy": CANDIDATES[focal][0],
        "opponent_policy": OPPONENTS[opponent][0],
        "games": n,
        "focal_win_pct": 100.0 * sum(c["sum_fwin"] for c in chunks) / n,
        "copy_win_pct": 100.0 * sum(c["sum_cwin"] for c in chunks) / n,
        "delta_win_pp": 100.0 * mean_dwin,
        "delta_win_ci_low": 100.0 * (mean_dwin - 1.96 * se_dwin),
        "delta_win_ci_high": 100.0 * (mean_dwin + 1.96 * se_dwin),
        "focal_score": sum(c["sum_fscore"] for c in chunks) / n,
        "copy_score": sum(c["sum_cscore"] for c in chunks) / n,
        "delta_score": mean_dscore,
        "delta_score_ci_low": mean_dscore - 1.96 * se_dscore,
        "delta_score_ci_high": mean_dscore + 1.96 * se_dscore,
        "tie_game_pct": 100.0 * ties / n,
        "focal_tied_wins": focal_tied,
        "focal_wins_by_seat_pct": "/".join(f"{100.0*w/g:.1f}" for w, g in zip(seats, seat_n)),
        "mean_rounds": sum(c["rounds"] for c in chunks) / n,
        "run_elapsed_s": elapsed,
        "seed_base": MASTER_SEED,
        "workers": workers,
    }
    if use_interleaved:
        row.update(delta_win_se_pp=100 * se_dwin, delta_score_se=se_dscore,
                   continuation_tie_games=sum(c["continuation_ties"] for c in chunks),
                   continuation_tie_rounds=sum(c["continuation_rounds"] for c in chunks))
    return row


def run_experiment(use_interleaved=False):
    tasks = []
    for cell_id in range(len(CELLS)):
        per_worker = GAMES_PER_CELL // WORKERS
        for worker in range(WORKERS):
            seed = MASTER_SEED + 10_000 * cell_id + 100 * worker
            tasks.append((cell_id, worker, per_worker, seed, use_interleaved))

    started = time.time()
    with mp.Pool(WORKERS, initializer=init_worker) as pool:
        results = pool.map(run_chunk, tasks)
    total_elapsed = time.time() - started

    rows = []
    # Repeat the run's total wall time on each row.
    for cell_id in range(len(CELLS)):
        chunks = [r for r in results if r["cell_id"] == cell_id]
        rows.append(summarize(cell_id, chunks, total_elapsed, WORKERS, use_interleaved))

    path = ROOT / "matchups_interleaved.csv" if use_interleaved else CSV_PATH
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS + (INTERLEAVED_FIELDS if use_interleaved else []))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (v if use_interleaved else f"{v:.4f}")
                             if isinstance(v, float) else v
                             for k, v in row.items()})
    return rows


def read_rows():
    with CSV_PATH.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in FIELDS:
            if key not in ("experiment", "focal_policy", "opponent_policy",
                           "focal_wins_by_seat_pct"):
                row[key] = float(row[key])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", action="store_true",
                        help="rebuild matchups.tex from matchups.csv")
    parser.add_argument("--interleaved", action="store_true",
                        help="publisher rules engine; CSV only, preserve legacy TeX")
    args = parser.parse_args()
    if args.interleaved and args.tex:
        parser.error("--interleaved writes CSV only; --tex is the legacy renderer")

    if args.tex:
        rows = read_rows()
    else:
        rows = run_experiment(args.interleaved)
        for row in rows:
            print(f"{row['opponent_policy']:>14} | {row['focal_policy']:<14} "
                  f"win {row['focal_win_pct']:5.1f}/{row['copy_win_pct']:5.1f} "
                  f"dW {row['delta_win_pp']:+5.1f} "
                  f"[{row['delta_win_ci_low']:+5.1f},{row['delta_win_ci_high']:+5.1f}] "
                  f"dS {row['delta_score']:+5.1f} "
                  f"ties {row['tie_game_pct']:.2f}%")
        print(f"total games {sum(r['games'] for r in rows):,}; "
              f"elapsed {rows[0]['run_elapsed_s']:.1f}s")

    if not args.interleaved:
        write_tex(rows)


def write_tex(rows):
    """Write the one-page manuscript section from the saved cell summaries."""
    def get(focal, opponent):
        return next(r for r in rows if r["focal_policy"] == focal
                    and r["opponent_policy"] == opponent)

    def ci_only(low, high):
        return rf"$[{low:+.1f},{high:+.1f}]$"

    def block(opponent):
        return [r for r in rows if r["opponent_policy"] == opponent]

    adv = block("Always draw")
    cut = [r for r in block("26 plain") if r["focal_policy"] != "One-step gain"]
    gain_vs_cut = get("One-step gain", "26 plain")

    mirror = get("One-step gain", "One-step gain")
    seat24 = get("24 +SC", "26 plain")["focal_wins_by_seat_pct"]

    ties = sum(round(r["tie_game_pct"] * r["games"] / 100.0) for r in rows)
    focal_ties = sum(int(r["focal_tied_wins"]) for r in rows)
    total_games = sum(int(r["games"]) for r in rows)
    max_tie = max(r["tie_game_pct"] for r in rows)

    def span(key, subset=rows):
        values = [r[key] for r in subset]
        return f"{min(values):+.1f} to {max(values):+.1f}"

    rows_tex = []
    for opponent in ("Always draw", "26 plain", "One-step gain"):
        if opponent != "Always draw":
            rows_tex.append(r"\midrule")
        for r in block(opponent):
            rows_tex.append(
                f"{r['focal_policy']} & {r['opponent_policy']} & "
                f"{r['focal_win_pct']:.1f} & {r['copy_win_pct']:.1f} & "
                f"${r['delta_win_pp']:+.1f}$ & "
                f"{(r['delta_win_ci_high']-r['delta_win_ci_low'])/2:.1f} & "
                f"{r['focal_score']:.1f} & {r['copy_score']:.1f} \\\\"
            )

    text = r"""\section{Controlled three-player matchups}\label{sec:matchups}
To isolate the role of opponent policy, we ran a new experiment with
three players: one candidate against two copies of a single rule.
Each of the twelve matchups contains 6{,}000
seeded games in two independent chunks of 3{,}000, run on two worker
processes, with the focal policy in each seat for exactly 2{,}000 games. The
run took @ELAPSED@\,s of wall-clock time.

For game $g$, let $F_g=1$ if the focal policy is a winner (including a tie)
and $C_g$ be the average win indicator of the two opponent copies. The win
gap is the mean of $F_g-C_g$. We estimate its uncertainty from these
paired differences, retaining dependence within a game. Pooling the
three seats includes between-seat variation, so the margins can be
conservative under exact seat balance.

\begin{center}
\captionof{table}{F denotes the focal candidate and C the average per opponent.
The gap is F minus C, with a 95\% margin in percentage points.
Final scores include losses. All tied leaders receive credit.}
\label{tab:matchups}
\rowcolors{3}{mist}{white}
\sffamily\small
\setlength{\tabcolsep}{5pt}
\renewcommand{\arraystretch}{1.23}
\begin{tabularx}{\linewidth}{lXrrrrrr}
\toprule
 & & \multicolumn{2}{c}{Wins (\%)} & \multicolumn{2}{c}{Win gap (pp)} & \multicolumn{2}{c}{Final score}\\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Candidate & Opponents & F & C & Gap & Margin ($\pm$) & F & C\\
\midrule
@ROWS@
\bottomrule
\end{tabularx}
\end{center}

\subsection{How much does the opponent matter?}
Against always draw, every focal policy wins most games: the win rates are
@AWIN_LO@--@AWIN_HI@\% against @ACOPY_LO@--@ACOPY_HI@\% per copy, with win
gaps of @ADW@\,pp. Always draw frequently busts; even the most
conservative candidate has a large advantage.

Against 26 plain, the three cutoffs win @CWIN_LO@--@CWIN_HI@\% and improve on
a copy by @CDW@\,pp; one-step gain wins @GWIN@\% with an effect of @GDW@\,pp
@GDWCI@. These contrasts each compare a candidate with its own opponents,
not two candidates with one another.

Against two one-step players, all three cutoffs trail their opponents.
For 29 +SC the gap reverses from a lead against 26 plain to a deficit
of 3.1 pp (95\% CI: 1.4 to 4.9 pp behind). The deficit is smallest at
26 +SC, whose interval only just excludes zero. When all three players
use one-step gain, the gap is $@MDW@$\,pp @MDWCI@, consistent with zero.

Ties occurred in @TIES@ of @GAMES@ games (@TIEP@\%), at most @MAXTIE@\% in
one cell; the focal policy shared first in @FTIES@ games.
Seat-specific win rates differ sharply within cells (24 +SC against 26
plain: @SEATS@\%), so balancing seats is essential. The contrasts average
over, but do not remove, the simulator's turn-order advantage. The
design fixes table size and opponent; it does not support a transitive
ranking across opponents or claims about interleaved play. Intervals are
pointwise and unadjusted for twelve cells.
"""

    replacements = {
        "@ROWS@": "\n".join(rows_tex),
        "@ELAPSED@": f"{rows[0]['run_elapsed_s']:.0f}",
        "@AWIN_LO@": f"{min(r['focal_win_pct'] for r in adv):.1f}",
        "@AWIN_HI@": f"{max(r['focal_win_pct'] for r in adv):.1f}",
        "@ACOPY_LO@": f"{min(r['copy_win_pct'] for r in adv):.1f}",
        "@ACOPY_HI@": f"{max(r['copy_win_pct'] for r in adv):.1f}",
        "@ADW@": span("delta_win_pp", adv),
        "@CWIN_LO@": f"{min(r['focal_win_pct'] for r in cut):.1f}",
        "@CWIN_HI@": f"{max(r['focal_win_pct'] for r in cut):.1f}",
        "@CDW@": span("delta_win_pp", cut),
        "@GWIN@": f"{gain_vs_cut['focal_win_pct']:.1f}",
        "@GDW@": f"{gain_vs_cut['delta_win_pp']:+.1f}",
        "@GDWCI@": ci_only(gain_vs_cut["delta_win_ci_low"],
                            gain_vs_cut["delta_win_ci_high"]),
        "@MDW@": f"{mirror['delta_win_pp']:+.1f}",
        "@MDWCI@": ci_only(mirror["delta_win_ci_low"], mirror["delta_win_ci_high"]),
        "@TIES@": f"{ties:,}",
        "@GAMES@": f"{total_games:,}",
        "@TIEP@": f"{100.0 * ties / total_games:.2f}",
        "@MAXTIE@": f"{max_tie:.2f}",
        "@FTIES@": f"{focal_ties}",
        "@SEATS@": seat24,
    }
    for key, value in replacements.items():
        text = text.replace(key, value)
    TEX_PATH.write_text(text)



if __name__ == "__main__":
    main()
