#!/usr/bin/env python3
"""Replay the archived random-seat seeds and audit size/opponent associations.

Run from any directory: python3 paper/lineups.py [--workers 3].
Requires the notebook's numpy/pandas/matplotlib dependencies and scipy.
Eight logical streams are preserved even when fewer processes are used.
"""

import argparse
from collections import Counter
import contextlib
import csv
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import warnings

# Keep numerical-library threads inside the same three-core budget as replay.
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"
import numpy as np
from scipy import stats


HERE = Path(__file__).resolve().parent
POOL = (
    "Coin_Flip_Strategy", "Improved_Random_Strategy", "Random_Based_On_Regression",
    "Draw_N_Cards_Strategy", "Always_Draw_Strategy", "Draw_Till_Thirty_Strategy",
    "Draw_Till_Thirty_Or_Second_Chance_Strategy",
    "Draw_Based_On_Card_Sum_Based_Benefit", "Objective_Gain_Strategy",
    "Gemini_Strategy", "Claude_Strategy", "Gemini_Second_Chance_Strategy",
    "Claude_Second_Chance_Strategy", "Claude_Multiplayer_Strategy",
    "GLM_Multiplayer_Strategy",
)
# Original variant index, display label, cutoff (None means one-step).
POLICIES = ((9, "24+SC", 24), (11, "26+SC", 26), (14, "29+SC", 29),
            (15, "30+SC", 30), (18, "one-step", None))
NS = None


def init_worker():
    global NS
    warnings.filterwarnings("ignore")
    nb = json.loads((HERE.parent / "flip7.ipynb").read_text())
    NS = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for idx in (0, 1, 2, 4, 5, 6, 11):
            exec("".join(nb["cells"][idx]["source"]), NS)
        exec("".join(nb["cells"][3]["source"]).split("print(chance_to_fail)")[0], NS)
    original = NS["gain_from_next_card"]
    cache = {}

    def fast_gain(hand):
        key = tuple(hand)
        if key not in cache:
            cache[key] = original(list(hand))
        return cache[key]

    NS["gain_from_next_card"] = fast_gain


def replay(task):
    index, label, cutoff, worker = task
    random.seed(70000 + 100 * index + worker)
    pool = [NS[name] for name in POOL]
    rows = []
    for _ in range(2500):
        size = random.randint(3, 8)
        seat = random.randrange(size)
        # Preserve the discarded focal-seat choice: it consumes original RNG.
        selected = [random.choice(pool)() for _ in range(size)]
        counts = Counter(type(s).__name__ for i, s in enumerate(selected) if i != seat)
        selected[seat] = (NS["Objective_Gain_Strategy"]() if cutoff is None
                          else NS["Cutoff_Strategy"](cutoff, use_second_chance=True))
        result = NS["simulate_game"](selected)
        rows.append((size, seat, result["scores"][seat],
                     int(seat in result["winner_ids"]), result["rounds_played"],
                     *(counts[name] for name in POOL)))
    return label, rows


def write_csv(name, rows):
    rows = list(rows)
    assert rows
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def wilson(wins, n):
    p = wins / n
    z = stats.norm.ppf(.975)
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def hc3(x, y):
    inverse = np.linalg.inv(x.T @ x)
    beta = inverse @ x.T @ y
    residual = y - x @ beta
    leverage = np.einsum("ij,jk,ik->i", x, inverse, x)
    weighted = x * (residual / (1 - leverage))[:, None]
    covariance = inverse @ (weighted.T @ weighted) @ inverse
    return beta, covariance


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.empty(len(order))
    running = 0.
    for rank, idx in enumerate(order):
        running = max(running, (len(order) - rank) * pvalues[idx])
        adjusted[idx] = min(1., running)
    return adjusted


def analyse(games, archive):
    aggregates, sizes, balances, combinations, associations, scores = [], [], [], [], [], []
    joint_tests = []
    for index, label, cutoff in POLICIES:
        a = np.array(games[label], dtype=int)
        assert a.shape == (20000, 20)
        assert np.all(a[:, 5:].sum(axis=1) == a[:, 0] - 1)
        assert np.all((a[:, 1] >= 0) & (a[:, 1] < a[:, 0]))
        original = archive["mp_random_seat"]["rows"][index]
        n = len(a)
        wins, points, rounds = (int(a[:, c].sum()) for c in (3, 2, 4))
        expected = (round(original["win_rate"] * n / 100),
                    round(original["avg_score"] * n), round(original["avg_rounds"] * n))
        exact = (wins, points, rounds) == expected
        aggregates.append(dict(policy=label, games=n, wins=wins, points=points,
                               rounds=rounds, expected_wins=expected[0],
                               expected_points=expected[1], expected_rounds=expected[2],
                               exact_match=int(exact)))
        print(f"{label}: exact={exact}; wins/points/rounds={(wins, points, rounds)}, "
              f"archived={expected}", flush=True)
        for (score, won), count in sorted(Counter(map(tuple, a[:, [2, 3]])).items()):
            scores.append(dict(policy=label, score=score, won=won, count=count))
        for size in range(3, 9):
            subset = a[a[:, 0] == size]
            m = len(subset)
            w = int(subset[:, 3].sum())
            low, high = wilson(w, m)
            mean = subset[:, 2].mean()
            se = subset[:, 2].std(ddof=1) / math.sqrt(m)
            combo = Counter(map(tuple, subset[:, 5:]))
            distinct = len(combo)
            singleton = sum(v == 1 for v in combo.values())
            pure = int((subset[:, 5:].max(axis=1) == size - 1).sum())
            sizes.append(dict(policy=label, size=size, games=m, wins=w,
                              win_rate=w/m, win_low=low, win_high=high,
                              mean_score=mean, score_se=se,
                              score_low=mean - 1.96 * se, score_high=mean + 1.96 * se,
                              distinct_lineups=distinct, singleton_lineups=singleton,
                              possible_lineups=math.comb(15 + size - 2, size - 1),
                              pure_lineups=pure, expected_pure=m * 15. ** (2-size)))
            for counts, count in sorted(combo.items()):
                combinations.append(dict(policy=label, size=size, count=count,
                                         **dict(zip(POOL, counts))))
            for j, name in enumerate(POOL):
                counts = subset[:, 5+j]
                balances.append(dict(policy=label, size=size, opponent=name,
                                     slots=int(counts.sum()), expected_slots=m*(size-1)/15,
                                     games_present=int((counts > 0).sum()),
                                     expected_present=m*(1-(14/15)**(size-1))))
        # Table-size x focal-seat fixed effects (33 cells); all 15 opponent
        # counts with sum-zero coefficients. The last effect is -sum(first 14).
        cells = [(s, seat) for s in range(3, 9) for seat in range(s)]
        fixed = np.column_stack([(a[:, 0] == s) & (a[:, 1] == seat)
                                 for s, seat in cells]).astype(float)
        opponents = a[:, 5:].astype(float)
        contrasts = opponents[:, :-1] - opponents[:, -1:]
        x = np.column_stack((fixed, contrasts))
        transform = np.vstack((np.eye(14), -np.ones((1, 14))))
        for outcome, column in (("win", 3), ("score", 2)):
            beta, covariance = hc3(x, a[:, column].astype(float))
            b, cov = beta[-14:], covariance[-14:, -14:]
            effects = transform @ b
            errors = np.sqrt(np.diag(transform @ cov @ transform.T))
            global_stat = float(b @ np.linalg.solve(cov, b))
            joint_tests.append(dict(policy=label, outcome=outcome, df=14,
                                    wald=global_stat, p=stats.chi2.sf(global_stat, 14)))
            for name, effect, se in zip(POOL, effects, errors):
                associations.append(dict(policy=label, outcome=outcome, opponent=name,
                                         effect=effect, se=se, low=effect-1.96*se,
                                         high=effect+1.96*se,
                                         p=2*stats.norm.sf(abs(effect/se))))
    for row, adjusted in zip(associations, holm([r["p"] for r in associations])):
        row["p_holm_150"] = adjusted
    for row, adjusted in zip(joint_tests, holm([r["p"] for r in joint_tests])):
        row["p_holm_10"] = adjusted
    write_csv("lineups_aggregate.csv", aggregates)
    write_csv("lineups_sizes.csv", sizes)
    write_csv("lineups_balance.csv", balances)
    write_csv("lineups_combinations.csv", combinations)
    write_csv("lineups_associations.csv", associations)
    write_csv("lineups_tests.csv", joint_tests)
    write_csv("lineups_scores.csv", scores)
    assert sum(r["count"] for r in scores) == 100000
    assert all(r["exact_match"] for r in aggregates), "Fresh replay: archived aggregates differ"


def balance_diagnostics():
    """Audit the saved multinomial margins without another replay."""
    with (HERE / "lineups_sizes.csv").open() as stream:
        sizes = list(csv.DictReader(stream))
    with (HERE / "lineups_balance.csv").open() as stream:
        balance = list(csv.DictReader(stream))
    tests = []
    for _, label, _ in POLICIES:
        ns = [int(r["games"]) for r in sizes if r["policy"] == label]
        result = stats.chisquare(ns)
        tests.append(dict(policy=label, margin="table_size", size="all",
                          statistic=result.statistic, df=5, p=result.pvalue))
        for size in range(3, 9):
            rows = [r for r in balance if r["policy"] == label and int(r["size"]) == size]
            result = stats.chisquare([int(r["slots"]) for r in rows])
            tests.append(dict(policy=label, margin="opponent_slots", size=size,
                              statistic=result.statistic, df=14, p=result.pvalue))
    for row, adjusted in zip(tests, holm([r["p"] for r in tests])):
        row["p_holm_35"] = adjusted
    write_csv("lineups_diagnostics.csv", tests)
    standardized = []
    for _, label, _ in POLICIES:
        rows = [r for r in sizes if r["policy"] == label]
        win = np.mean([float(r["win_rate"]) for r in rows])
        variance = sum(float(r["win_rate"])*(1-float(r["win_rate"]))/int(r["games"])
                       for r in rows) / 36
        score = np.mean([float(r["mean_score"]) for r in rows])
        score_variance = sum(float(r["score_se"])**2 for r in rows) / 36
        standardized.append(dict(policy=label, win_rate=win, win_se=math.sqrt(variance),
                                 mean_score=score, score_se=math.sqrt(score_variance)))
    write_csv("lineups_standardized.csv", standardized)
    contrasts = []
    lookup = {r["policy"]: r for r in standardized}
    for left, right in (("29+SC", "30+SC"), ("one-step", "29+SC"),
                        ("29+SC", "24+SC"), ("29+SC", "26+SC")):
        for outcome, key, se_key in (("win", "win_rate", "win_se"),
                                     ("score", "mean_score", "score_se")):
            effect = lookup[left][key] - lookup[right][key]
            se = math.hypot(lookup[left][se_key], lookup[right][se_key])
            contrasts.append(dict(left=left, right=right, outcome=outcome, effect=effect,
                                  se=se, low=effect-1.96*se, high=effect+1.96*se))
    write_csv("lineups_contrasts.csv", contrasts)


def self_test():
    lo, hi = wilson(0, 10)
    assert abs(lo) < 1e-12 and 0 < hi < 1
    assert np.allclose(holm([.01, .04, .03]), [.03, .06, .06])
    rng = np.random.default_rng(42)
    x = np.column_stack((np.ones(100), rng.normal(size=100)))
    y = 2 + 3*x[:, 1] + rng.normal(size=100)
    beta, cov = hc3(x, y)
    assert np.allclose(beta, np.linalg.lstsq(x, y, rcond=None)[0])
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    assert len(POOL) == 15 and len(set(POOL)) == 15


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        print("Self-tests passed")
        return
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:args.workers])
    archive = json.loads((HERE / "fixed_results.json").read_text())
    games = {label: [] for _, label, _ in POLICIES}
    tasks = [(idx, label, cutoff, w) for idx, label, cutoff in POLICIES for w in range(8)]
    with mp.Pool(args.workers, initializer=init_worker) as pool:
        for label, rows in pool.imap(replay, tasks):
            games[label].extend(rows)
            if len(games[label]) == 20000:
                print(f"Finished {label}", flush=True)
    analyse(games, archive)
    balance_diagnostics()


if __name__ == "__main__":
    main()
