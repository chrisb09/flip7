#!/usr/bin/env python3
"""Portable reproduction of the Flip 7 fixed-results JSON.

Reads the bundled reference_notebook.ipynb and writes a new JSON
(default: paper/reproduced_results.json), so fixed_results.json is never
touched.

Full mode regenerates all four sections of fixed_results.json -- pool_100k,
solo, mp_sweep and mp_random_seat -- with the original seeds, variant/strategy
order and random sampling. Work is always split into 8 logical chunks (seeds
...+0..7); --workers only controls physical parallelism and cannot change the
random streams or results.

Dependencies (imported by notebook cell 0):
    Python 3.9+, numpy, pandas, matplotlib
    Tested with Python 3.12.3, numpy 1.26.4, pandas 2.2.3, matplotlib 3.10.0.
Input:
    reference_notebook.ipynb (or --notebook PATH)
Usage:
    python3 paper/reproduce.py                  # full run, ~9 min on 8 cores
    python3 paper/reproduce.py --smoke          # tiny run, all four designs
    python3 paper/reproduce.py --workers 2 --out /tmp/reproduced.json
"""

import argparse
import contextlib
import importlib.util
import io
import json
import math
import multiprocessing as mp
import os
import random
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_NB = HERE / "reference_notebook.ipynb"
CHUNKS = 8

FULL_TOTALS = {"pool": 100_000, "solo": 200_000, "mp": 20_000, "random_seat": 20_000}
SMOKE_TOTALS = {"pool": 8, "solo": 8, "mp": 8, "random_seat": 8}


def load_notebook_namespace(nb_path):
    warnings.filterwarnings("ignore")
    with open(nb_path, encoding="utf-8") as f:
        nb = json.load(f)
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for idx in (0, 1, 2, 4, 5, 6, 11):
            exec("".join(nb["cells"][idx]["source"]), ns)
        src3 = "".join(nb["cells"][3]["source"]).split("print(chance_to_fail)")[0]
        exec(src3, ns)

    orig_gain = ns["gain_from_next_card"]
    cache = {}

    def fast_gain(hand):
        key = tuple(hand)
        result = cache.get(key)
        if result is None:
            result = orig_gain(list(hand))
            cache[key] = result
        return result

    ns["gain_from_next_card"] = fast_gain
    return ns


_NS = None


def init_worker(nb_path):
    global _NS
    _NS = load_notebook_namespace(nb_path)


def get_pool(ns):
    return [
        ns["Coin_Flip_Strategy"],
        ns["Improved_Random_Strategy"],
        ns["Random_Based_On_Regression"],
        ns["Draw_N_Cards_Strategy"],
        ns["Always_Draw_Strategy"],
        ns["Draw_Till_Thirty_Strategy"],
        ns["Draw_Till_Thirty_Or_Second_Chance_Strategy"],
        ns["Draw_Based_On_Card_Sum_Based_Benefit"],
        ns["Objective_Gain_Strategy"],
        ns["Gemini_Strategy"],
        ns["Claude_Strategy"],
        ns["Gemini_Second_Chance_Strategy"],
        ns["Claude_Second_Chance_Strategy"],
        ns["Claude_Multiplayer_Strategy"],
        ns["GLM_Multiplayer_Strategy"],
    ]


def make_strategy(ns, kind, cutoff, use_sc):
    if kind == "cutoff":
        return ns["Cutoff_Strategy"](cutoff, use_second_chance=use_sc)
    return ns[kind]()


def run_pool_chunk(args):
    n_games, seed = args
    random.seed(seed)
    ns = _NS
    pool = get_pool(ns)
    simulate_game = ns["simulate_game"]
    stats = {s.__name__: [0, 0, 0] for s in pool}  # wins, total_score, games
    total_rounds = 0
    for _ in range(n_games):
        n_players = random.randint(3, 8)
        selected = [random.choice(pool)() for _ in range(n_players)]
        res = simulate_game(selected)
        total_rounds += res["rounds_played"]
        for i, strat in enumerate(selected):
            name = strat.__class__.__name__
            stats[name][2] += 1
            stats[name][1] += res["scores"][i]
            if i in res["winner_ids"]:
                stats[name][0] += 1
    return stats, total_rounds


def run_solo_chunk(args):
    kind, cutoff, use_sc, n_rounds, seed = args
    random.seed(seed)
    ns = _NS
    keep_drawing = ns["keep_drawing"]
    number_card_amount = ns["number_card_amount"]
    strat = make_strategy(ns, kind, cutoff, use_sc)

    total_score = 0
    total_sq = 0
    valid_count = 0
    total_cards = 0
    flip7_count = 0
    for _ in range(n_rounds):
        if hasattr(strat, "reset_round"):
            strat.reset_round()
        hand, total, valid = keep_drawing(strat, debug=False)
        total_score += total
        total_sq += total * total
        if valid:
            valid_count += 1
        nc = number_card_amount(hand)
        total_cards += nc
        if valid and nc == 7:
            flip7_count += 1
    return total_score, total_sq, valid_count, total_cards, flip7_count


def run_mp_chunk(args):
    kind, cutoff, use_sc, n_games, seed = args
    random.seed(seed)
    ns = _NS
    simulate_game = ns["simulate_game"]
    pool = get_pool(ns)

    wins = 0
    total_score = 0
    total_rounds = 0
    for _ in range(n_games):
        n_players = random.randint(3, 8)
        selected = [make_strategy(ns, kind, cutoff, use_sc)] + [
            random.choice(pool)() for _ in range(n_players - 1)
        ]
        res = simulate_game(selected)
        total_rounds += res["rounds_played"]
        total_score += res["scores"][0]
        if 0 in res["winner_ids"]:
            wins += 1
    return wins, total_score, total_rounds


def run_mp_random_seat_chunk(args):
    kind, cutoff, use_sc, n_games, seed = args
    random.seed(seed)
    ns = _NS
    simulate_game = ns["simulate_game"]
    pool = get_pool(ns)

    wins = 0
    total_score = 0
    total_rounds = 0
    for _ in range(n_games):
        n_players = random.randint(3, 8)
        seat = random.randrange(n_players)
        selected = [random.choice(pool)() for _ in range(n_players)]
        selected[seat] = make_strategy(ns, kind, cutoff, use_sc)
        res = simulate_game(selected)
        total_rounds += res["rounds_played"]
        total_score += res["scores"][seat]
        if seat in res["winner_ids"]:
            wins += 1
    return wins, total_score, total_rounds


def build_variants():
    variants = []
    for use_sc in (False, True):
        sc_tag = "+SC" if use_sc else "noSC"
        for c in range(24, 33):  # stop@24..32 (draw<=23..31)
            variants.append((f"stop@{c} (draw<={c-1}) {sc_tag}", "cutoff", c, use_sc))

    other_strategies = [
        "Objective_Gain_Strategy",
        "GLM_Multiplayer_Strategy",
        "Claude_Multiplayer_Strategy",
        "Gemini_Second_Chance_Strategy",
        "Gemini_Strategy",
        "Draw_Based_On_Card_Sum_Based_Benefit",
        "Improved_Random_Strategy",
        "Random_Based_On_Regression",
        "Draw_N_Cards_Strategy",
        "Always_Draw_Strategy",
        "Coin_Flip_Strategy",
    ]
    for sname in other_strategies:
        variants.append((sname, sname, 0, False))
    return variants


def merge_pool_rows(results, total_rounds):
    merged = {}
    for stats, rounds in results:
        total_rounds += rounds
        for name, (wins, score, games) in stats.items():
            if name not in merged:
                merged[name] = [0, 0, 0]
            merged[name][0] += wins
            merged[name][1] += score
            merged[name][2] += games
    rows = []
    for name, (wins, score, games) in merged.items():
        rows.append({
            "strategy": name,
            "games_played": games,
            "wins": wins,
            "win_rate": 100.0 * wins / games,
            "avg_score": score / games,
        })
    rows.sort(key=lambda r: r["win_rate"], reverse=True)
    return rows, total_rounds


def merge_mp_rows(results, total_games):
    wins = sum(r[0] for r in results)
    total_score = sum(r[1] for r in results)
    total_rounds = sum(r[2] for r in results)
    wr = wins / total_games
    se = math.sqrt(wr * (1.0 - wr) / total_games)
    return {
        "win_rate": 100.0 * wr,
        "se": 100.0 * se,
        "avg_score": total_score / total_games,
        "avg_rounds": total_rounds / total_games,
    }


def check_environment(nb_path, parser):
    if not nb_path.is_file():
        parser.error(f"notebook not found: {nb_path}")
    missing = [
        name for name in ("numpy", "pandas", "matplotlib")
        if importlib.util.find_spec(name) is None
    ]
    if missing:
        parser.error(f"missing dependencies: {', '.join(missing)} (pip install numpy pandas matplotlib)")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--smoke", action="store_true", help="tiny run through all four designs")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, CHUNKS),
                        help="physical workers (default: min(cpus, 8))")
    parser.add_argument("--out", type=Path, default=None,
                        help="output JSON (default: reproduced_results.json or .smoke.json)")
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NB, help="override the bundled reference notebook")
    args = parser.parse_args(argv)

    if args.workers < 1:
        parser.error("--workers must be >= 1")
    nb_path = args.notebook.resolve()
    check_environment(nb_path, parser)

    if args.out is None:
        name = "reproduced_results.smoke.json" if args.smoke else "reproduced_results.json"
        out_path = HERE / name
    else:
        out_path = args.out
    original = (HERE / "fixed_results.json").resolve()
    if out_path.resolve() == original:
        parser.error("refusing to overwrite original fixed_results.json; choose a separate --out")

    totals = SMOKE_TOTALS if args.smoke else FULL_TOTALS
    chunks = {name: total // CHUNKS for name, total in totals.items()}
    variants = build_variants()
    mode = "SMOKE" if args.smoke else "FULL"
    print(f"{mode}: {CHUNKS} logical chunks, {args.workers} worker(s), notebook {nb_path}")

    out_data = {}
    initargs = (str(nb_path),)
    with mp.Pool(args.workers, initializer=init_worker, initargs=initargs) as ex:
        # 1. 15-strategy pool tournament
        total_pool = chunks["pool"] * CHUNKS
        t0 = time.time()
        res_p = ex.map(
            run_pool_chunk,
            [(chunks["pool"], 1000 + w) for w in range(CHUNKS)],
        )
        pool_rows, total_pool_rounds = merge_pool_rows(res_p, 0)
        out_data["pool_100k"] = {
            "games": total_pool,
            "total_rounds": total_pool_rounds,
            "elapsed": time.time() - t0,
            "rows": pool_rows,
        }
        print(f"=== POOL ({total_pool:,} games, {time.time()-t0:.1f}s) ===")
        for r in pool_rows:
            print(f"  {r['strategy']:<42} {r['win_rate']:6.2f}%  avg={r['avg_score']:6.2f}  ({r['wins']}/{r['games_played']})")

        # 2. Solo sweep
        total_solo = chunks["solo"] * CHUNKS
        t0 = time.time()
        solo_rows = []
        print(f"\n=== SOLO ({total_solo:,} rounds/variant) ===")
        for idx, (vname, kind, cutoff, use_sc) in enumerate(variants):
            tasks = [
                (kind, cutoff, use_sc, chunks["solo"], 10000 + idx * 100 + w)
                for w in range(CHUNKS)
            ]
            res = ex.map(run_solo_chunk, tasks)
            ts = sum(r[0] for r in res)
            tsq = sum(r[1] for r in res)
            vc = sum(r[2] for r in res)
            tc = sum(r[3] for r in res)
            fc = sum(r[4] for r in res)
            mean = ts / total_solo
            var = max(0.0, tsq / total_solo - mean * mean)
            se = math.sqrt(var / total_solo)
            row = {
                "variant": vname,
                "avg_score": mean,
                "se": se,
                "valid_pct": 100.0 * vc / total_solo,
                "avg_cards": tc / total_solo,
                "flip7_pct": 100.0 * fc / total_solo,
            }
            solo_rows.append(row)
            print(f"  {vname:<38} avg={mean:7.4f} +/- {se:6.4f}  valid={row['valid_pct']:6.2f}%  cards={row['avg_cards']:5.3f}  flip7={row['flip7_pct']:5.3f}%", flush=True)
        out_data["solo"] = {"rounds": total_solo, "elapsed": time.time() - t0, "rows": solo_rows}

        # 3. Multiplayer seat-0 sweep
        total_mp = chunks["mp"] * CHUNKS
        t0 = time.time()
        mp_rows = []
        print(f"\n=== MULTIPLAYER SEAT-0 ({total_mp:,} games/variant, 3-8 players) ===")
        for idx, (vname, kind, cutoff, use_sc) in enumerate(variants):
            tasks = [
                (kind, cutoff, use_sc, chunks["mp"], 50000 + idx * 100 + w)
                for w in range(CHUNKS)
            ]
            res = ex.map(run_mp_chunk, tasks)
            vals = merge_mp_rows(res, total_mp)
            row = {"variant": vname, **vals}
            mp_rows.append(row)
            print(f"  {vname:<38} win={row['win_rate']:6.2f}% +/- {row['se']:4.2f}%  avg={row['avg_score']:6.2f}  rounds={row['avg_rounds']:5.2f}", flush=True)
        out_data["mp_sweep"] = {"games": total_mp, "elapsed": time.time() - t0, "rows": mp_rows}

        # 4. Multiplayer random-seat sweep
        total_rs = chunks["random_seat"] * CHUNKS
        t0 = time.time()
        rs_rows = []
        print(f"\n=== MULTIPLAYER RANDOM SEAT ({total_rs:,} games/variant, 3-8 players) ===")
        for idx, (vname, kind, cutoff, use_sc) in enumerate(variants):
            tasks = [
                (kind, cutoff, use_sc, chunks["random_seat"], 70000 + idx * 100 + w)
                for w in range(CHUNKS)
            ]
            res = ex.map(run_mp_random_seat_chunk, tasks)
            vals = merge_mp_rows(res, total_rs)
            row = {"variant": vname, **vals}
            rs_rows.append(row)
            print(f"  {vname:<38} win={row['win_rate']:6.2f}% +/- {row['se']:4.2f}%  avg={row['avg_score']:6.2f}  rounds={row['avg_rounds']:5.2f}", flush=True)
        out_data["mp_random_seat"] = {"games": total_rs, "elapsed": time.time() - t0, "rows": rs_rows}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)
    print(f"\nSaved results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
