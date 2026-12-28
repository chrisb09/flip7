"""Matched tables; --interleaved shares initial shuffles, not later histories."""
import argparse
import csv
import math
import multiprocessing as mp
import random
import time
from pathlib import Path
from statistics import mean, stdev

import reproduce
import interleaved

OUT = Path(__file__).with_suffix(".csv")
POLICIES = ("Numbers 25", "Full 27", "Full 29", "One-step")
GAMES = 3000
SEED = 801726


def block(job):
    size, batch, use_interleaved = job
    ns = reproduce._NS
    pool = reproduce.get_pool(ns)
    seed = SEED + 100*size + batch
    tables = random.Random(seed)

    class Numbers25(ns["Cutoff_Strategy"]):
        def _draw_card(self, hand):
            return ("Second Chance" in hand or
                    sum(v for v in hand if isinstance(v, int)) < self.cutoff)

    factories = (lambda: Numbers25(25, True),
                 lambda: ns["Cutoff_Strategy"](27, True),
                 lambda: ns["Cutoff_Strategy"](29, True),
                 ns["Objective_Gain_Strategy"])
    games = []
    for _ in range(GAMES // 10):
        seat = tables.randrange(size)
        opponents = [tables.choice(pool) for _ in range(size)]
        deck_seed = tables.getrandbits(128)
        observations = []
        for candidate in factories:
            players = [factory() for factory in opponents]
            players[seat] = candidate()
            seeds = random.Random(deck_seed)
            if use_interleaved:
                # Same schedule and first shuffle seed as the historical path.
                # Persistent decks diverge; future shuffles are NOT identical.
                initial_seed = seeds.getrandbits(128)
                random.seed(initial_seed)
                totals = interleaved.simulate_game(
                    players, rng=random.Random(initial_seed))["scores"]
            else:
                totals = [0]*size
                for _ in range(500):
                    # Reset only the round stream. Changes in consumption cannot
                    # change the next shuffle. Public histories can still diverge.
                    random.seed(seeds.getrandbits(128))
                    points = ns["_simulate_round"](players)
                    totals = [t+x for t, x in zip(totals, points)]
                    if max(totals) >= 200:
                        break
            won = int(totals[seat] == max(totals))
            ge200 = int(totals[seat] >= 200)
            assert not won or ge200
            loss_ge200 = int(ge200 and not won)
            observations.append((100*won, totals[seat], 100*ge200, 100*loss_ge200))
        games.append(observations)
    return games


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--interleaved", action="store_true")
    args = parser.parse_args()

    start = time.perf_counter()
    jobs = [(size, i, args.interleaved) for size in range(3, 9) for i in range(10)]
    with mp.Pool(args.workers, initializer=reproduce.init_worker, initargs=(reproduce.DEFAULT_NB,)) as pool:
        batches = pool.map(block, jobs, chunksize=1)
    elapsed = time.perf_counter() - start
    out_path = OUT.with_name("paired_interleaved.csv") if args.interleaved else OUT
    with out_path.open("w") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["size", "policy", "games", "win_pct", "score", "win_gap_pp",
                    "gap_se_pp", "score_gap", "score_gap_se", "run_seconds",
                    "ge200_pct", "loss_ge200_pct", "cond_win_ge200_pct",
                    "ge200_gap_pp", "ge200_gap_se_pp",
                    "loss_ge200_gap_pp", "loss_ge200_gap_se_pp"])
        for size in range(3, 9):
            games = [g for (n, _, _), group in zip(jobs, batches) if n == size for g in group]
            assert len(games) == GAMES
            for j, name in enumerate(POLICIES):
                win_pct, score, ge200_pct, loss_ge200_pct = [
                    mean(g[j][m] for g in games) for m in (0, 1, 2, 3)
                ]
                assert abs(ge200_pct - (win_pct + loss_ge200_pct)) < 1e-12
                cond_win_ge200 = 100.0 * win_pct / ge200_pct
                row = [size, name, GAMES, win_pct, score]
                for m in (0, 1):
                    diffs = [g[0][m]-g[j][m] for g in games]
                    row.extend([mean(diffs), stdev(diffs)/math.sqrt(GAMES)])
                row.extend([elapsed, ge200_pct, loss_ge200_pct, cond_win_ge200])
                for m in (2, 3):
                    diffs = [g[0][m]-g[j][m] for g in games]
                    row.extend([mean(diffs), stdev(diffs)/math.sqrt(GAMES)])
                w.writerow(row)
    tables = len(jobs)*GAMES//10
    print(f"{tables} matched tables ({tables*len(POLICIES)} games); "
          f"{elapsed:.2f} seconds; {out_path}")


if __name__ == "__main__":
    main()
