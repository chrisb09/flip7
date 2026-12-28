#!/usr/bin/env python3
"""Runtime benchmark for all 29 Flip 7 strategy variants.

Single process, stdlib only (the notebook namespace itself needs
pandas/matplotlib/numpy because the strategy code imports them).
All measurements are NEW; the only reused numbers are the historical
elapsed times copied from fixed_results.json (if present) into
timing_meta.csv for side-by-side documentation.

Benchmarks (all single process, wall clock via time.perf_counter):
  1. Decision latency on matched hands: every strategy replays the exact
     same corpus of decision-point hands against the same fixed table
     context, so per-call times are directly comparable.
  2. Cold vs cached one-step expected gain: gain_from_next_card() as the
     notebook defines it (re-evaluates every unseen card on every call) vs
     the memoized wrapper the production runners used (per-process dict).
  3. Full solo runtime: keep_drawing() rounds per strategy (ms/round and
     decisions/round). Objective_Gain is measured with cold AND cached gain.
  4. Multiplayer runtime: fixed 5-player games, tested strategy at seat 0,
     4 random opponents from the 15-strategy pool (ms/game, decisions/game).

Outputs (written next to this script):
  timing.csv        main table, one row per strategy variant
  timing_gain.csv   cold vs cached one-step gain, incl. solo cache hit rate
  timing_meta.csv   hardware/software context and historical elapsed times

Reproducibility: fixed seeds everywhere; medians over repeats; warmup
passes discarded. Usage: python3 timing.py [--quick]
"""

import argparse
import contextlib
import csv
import datetime
import io
import json
import os
import platform
import random
import statistics
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
NB_PATH = os.path.join(HERE, os.pardir, "flip7.ipynb")
FIXED_RESULTS = os.path.join(HERE, "fixed_results.json")

# ---------------------------------------------------------------- notebook


def load_namespace():
    """Exec the same notebook cells as the production runners
    (cells 0,1,2,4,5,6,11 plus cell 3 up to the first print)."""
    warnings.filterwarnings("ignore")
    with open(NB_PATH) as f:
        nb = json.load(f)
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for idx in (0, 1, 2, 4, 5, 6, 11):
            exec("".join(nb["cells"][idx]["source"]), ns)
        src3 = "".join(nb["cells"][3]["source"]).split("print(chance_to_fail)")[0]
        exec(src3, ns)
    ns["gain_orig"] = ns["gain_from_next_card"]
    return ns


def make_cached_gain():
    """The memoization wrapper used by the production runners."""
    cache = {}
    stats = {"hits": 0, "misses": 0}

    def cached_gain(orig, hand):
        key = tuple(hand)
        if key in cache:
            stats["hits"] += 1
            return cache[key]
        stats["misses"] += 1
        res = orig(list(hand))
        cache[key] = res
        return res

    return cache, stats, cached_gain

# --------------------------------------------------------------- variants

NAMED_STRATEGIES = [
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

TEX_NAMES = {
    "Objective_Gain_Strategy": "Objective gain (cached)",
    "GLM_Multiplayer_Strategy": "GLM multiplayer",
    "Claude_Multiplayer_Strategy": "Claude multiplayer",
    "Gemini_Second_Chance_Strategy": "Gemini +SC",
    "Gemini_Strategy": "Gemini",
    "Draw_Based_On_Card_Sum_Based_Benefit": "Benefit table",
    "Improved_Random_Strategy": "Improved random",
    "Random_Based_On_Regression": "Regression random",
    "Draw_N_Cards_Strategy": "Draw 3 cards",
    "Always_Draw_Strategy": "Always draw",
    "Coin_Flip_Strategy": "Coin flip",
}


def build_variants():
    """The same 29 variants as the production sweeps: 9 cutoffs x {plain,
    +SC} plus the 11 named strategies."""
    variants = []
    for use_sc in (False, True):
        tag = "+SC" if use_sc else "plain"
        for c in range(24, 33):
            variants.append((f"Cutoff {c} {tag}", "cutoff", c, use_sc))
    for sname in NAMED_STRATEGIES:
        variants.append((TEX_NAMES[sname], sname, 0, False))
    assert len(variants) == 29
    return variants


def make_strategy(ns, kind, cutoff, use_sc):
    if kind == "cutoff":
        return ns["Cutoff_Strategy"](cutoff, use_second_chance=use_sc)
    return ns[kind]()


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


class _Noop:
    def draw_card(self, hand, player, other_players):
        return True


class Counting:
    """Wraps a strategy and counts draw_card() calls; everything else
    (reset_round, share/use callbacks, attributes) delegates unchanged."""

    def __init__(self, inner):
        self.inner = inner
        self.count = 0

    def draw_card(self, hand, player, other_players):
        self.count += 1
        return self.inner.draw_card(hand, player, other_players)

    def __getattr__(self, name):
        return getattr(self.inner, name)

# ----------------------------------------------------------------- corpus


def build_corpus(ns, per_count, seed):
    """Decision-point hands from seeded forced-draw solo trajectories
    (mirror of keep_drawing with an always-draw policy), stratified by
    number-card count 0..6 and deduplicated within each stratum."""
    random.seed(seed)
    all_cards, draw_next_card = ns["all_cards"], ns["draw_next_card"]
    sort_cards = ns["sort_cards"]
    nca, ncs, isd = (
        ns["number_card_amount"],
        ns["number_card_sum"],
        ns["is_number_card_double"],
    )
    strata = {i: [] for i in range(7)}
    seen = {i: set() for i in range(7)}
    rounds = 0
    max_rounds = 200000
    while rounds < max_rounds and any(len(v) < per_count for v in strata.values()):
        rounds += 1
        deck = all_cards.copy()
        hand = []
        while nca(hand) < 7 and deck:
            c = nca(hand)
            if len(strata[c]) < per_count:
                key = tuple(hand)
                if key not in seen[c]:
                    seen[c].add(key)
                    strata[c].append(list(hand))
            card = draw_next_card(hand, deck)
            hand = sort_cards(hand)
            if hand.count("Second Chance") >= 2:
                hand.remove("Second Chance")
            if isd(hand):
                if "Second Chance" in hand:
                    hand.remove("Second Chance")
                    hand.remove(card)
                else:
                    break
    corpus = [h for c in range(7) for h in strata[c]]
    return corpus, {c: len(strata[c]) for c in strata}


def build_context(ns, corpus):
    """One fixed multiplayer context (player + 4 opponents with hands and
    scores) reused for every strategy and every hand: matched conditions."""
    Player = ns["Player"]
    player = Player(0, None)
    player.score = 30
    opp_hands = [list(corpus[i * 7]) for i in range(4)]
    opp_scores = [10, 60, 130, 190]
    others = []
    for i in range(4):
        p = Player(i + 1, None)
        p.hand = opp_hands[i]
        p.score = opp_scores[i]
        others.append(p)
    return player, others

# ------------------------------------------------------------- benchmarks


def bench_decisions(ns, variant, corpus, ctx, passes, warmup, seed):
    """Per draw_card() call over `passes` replays of the corpus.
    Returns (best_us, median_us): concurrent load and frequency scaling
    can only inflate a pass, so the best pass estimates the uncontended
    per-call cost while the median shows the loaded conditions."""
    _, kind, cutoff, use_sc = variant
    player, others = ctx
    per_call = []
    for p in range(passes + warmup):
        strat = make_strategy(ns, kind, cutoff, use_sc)
        if hasattr(strat, "reset_round"):
            strat.reset_round()
        random.seed(seed + p)
        t0 = time.perf_counter()
        for hand in corpus:
            player.hand = hand
            strat.draw_card(hand, player, others)
        dt = time.perf_counter() - t0
        if p >= warmup:
            per_call.append(dt / len(corpus))
    return min(per_call) * 1e6, statistics.median(per_call) * 1e6


def bench_solo(ns, kind, cutoff, use_sc, n_rounds, repeats, seed):
    """Full keep_drawing() rounds: (median_ms, min_ms, decisions_per_round)."""
    keep_drawing = ns["keep_drawing"]
    ms_rates, dec_rates = [], []
    for r in range(repeats):
        random.seed(seed + r)
        strat = Counting(make_strategy(ns, kind, cutoff, use_sc))
        decisions = 0
        t0 = time.perf_counter()
        for _ in range(n_rounds):
            if hasattr(strat, "reset_round"):
                strat.reset_round()
            strat.count = 0
            keep_drawing(strat, debug=False)
            decisions += strat.count
        dt = time.perf_counter() - t0
        ms_rates.append(1000.0 * dt / n_rounds)
        dec_rates.append(decisions / n_rounds)
    return (statistics.median(ms_rates), min(ms_rates),
            statistics.median(dec_rates))


def bench_mp(ns, kind, cutoff, use_sc, n_games, repeats, seed, n_players=5):
    """Full simulate_game() runs: (median_ms, min_ms, decisions_per_game),
    seat 0, n_players-1 random opponents from the 15-strategy pool."""
    simulate_game = ns["simulate_game"]
    pool = get_pool(ns)
    ms_rates, dec_rates = [], []
    for r in range(repeats):
        random.seed(seed + r)
        strat = Counting(make_strategy(ns, kind, cutoff, use_sc))
        decisions = 0
        t0 = time.perf_counter()
        for _ in range(n_games):
            strat.count = 0
            opponents = [random.choice(pool)() for _ in range(n_players - 1)]
            simulate_game([strat] + opponents)
            decisions += strat.count
        dt = time.perf_counter() - t0
        ms_rates.append(1000.0 * dt / n_games)
        dec_rates.append(decisions / n_games)
    return (statistics.median(ms_rates), min(ms_rates),
            statistics.median(dec_rates))


def bench_gain(ns, corpus, passes, warmup):
    """Cold vs cached one-step expected gain on the matched corpus.
    Returns (cold_min_us, cold_med_us, cached_min_us, cached_med_us,
    cache_size)."""
    orig = ns["gain_orig"]
    cold = []
    for p in range(passes + warmup):
        t0 = time.perf_counter()
        for hand in corpus:
            orig(list(hand))
        dt = time.perf_counter() - t0
        if p >= warmup:
            cold.append(dt / len(corpus))
    cache, stats, cached_gain = make_cached_gain()
    for hand in corpus:  # warm the cache exactly once
        cached_gain(orig, hand)
    cached = []
    for p in range(passes + warmup):
        t0 = time.perf_counter()
        for hand in corpus:
            cached_gain(orig, hand)
        dt = time.perf_counter() - t0
        if p >= warmup:
            cached.append(dt / len(corpus))
    return (
        min(cold) * 1e6, statistics.median(cold) * 1e6,
        min(cached) * 1e6, statistics.median(cached) * 1e6,
        len(cache),
    )

# ------------------------------------------------------------------- meta


def read_env():
    cpu, mem, kernel = "?", "?", platform.release()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    mem = f"{int(line.split()[1]) / 1024 / 1024:.1f} GiB"
                    break
    except OSError:
        pass
    try:
        load1, load5, _ = os.getloadavg()
        load = f"{load1:.2f}/{load5:.2f}"
    except OSError:
        load = "?"
    return {
        "measured_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "cpu_model": cpu,
        "logical_cpus": str(os.cpu_count()),
        "memory": mem,
        "os": f"{platform.system()} {kernel}",
        "python": platform.python_version(),
        "loadavg_1min/5min_at_start": load,
        "processes_used": "1 (single process, other system work concurrent)",
    }


def read_history():
    """Original elapsed times from the production runners (2026-12-13,
    8 worker processes, per-process gain memo cache) - historical, not new."""
    rows = []
    if os.path.exists(FIXED_RESULTS):
        with open(FIXED_RESULTS) as f:
            d = json.load(f)
        labels = {
            "pool_100k": ("pool tournament", "games"),
            "solo": ("solo sweep", "rounds/variant"),
            "mp_sweep": ("seat-0 multiplayer sweep", "games/variant"),
            "mp_random_seat": ("random-seat multiplayer sweep", "games/variant"),
        }
        for key, (label, unit) in labels.items():
            if key in d:
                rows.append((
                    f"original_elapsed_{key}",
                    f"{d[key]['elapsed']:.2f} s wall; {d[key].get('games', d[key].get('rounds')):,} {unit}; 8 worker processes",
                ))
    return rows

# ------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="smoke test sizes")
    args = ap.parse_args()

    q = 10 if args.quick else 1
    corpus_per_count = 42
    dec_passes, dec_warmup = max(2, 20 // q), 2
    gain_passes, gain_warmup = max(2, 12 // q), 2
    solo_rounds, solo_repeats = 1000 // q, 4 if q == 1 else 2
    mp_games, mp_repeats = 150 // q, 4 if q == 1 else 2

    print("Loading notebook namespace (executes setup cells)...", flush=True)
    t0 = time.perf_counter()
    ns = load_namespace()
    print(f"  loaded in {time.perf_counter() - t0:.1f} s")

    corpus, strata = build_corpus(ns, corpus_per_count, seed=20260101)
    ctx = build_context(ns, corpus)
    print(f"Corpus: {len(corpus)} matched hands, per number-card count: {strata}")

    env = read_env()
    print(f"Environment: {env['cpu_model']}, {env['logical_cpus']} logical CPUs, "
          f"load {env['loadavg_1min/5min_at_start']}")

    # --- 1+2: one-step gain, cold vs cached -----------------------------
    cold_min_us, cold_med_us, cached_min_us, cached_med_us, cache_size = (
        bench_gain(ns, corpus, gain_passes, gain_warmup))
    print(f"gain_from_next_card: cold {cold_min_us:.1f} us/call "
          f"(median {cold_med_us:.1f}), cached {cached_min_us:.2f} us/call "
          f"(median {cached_med_us:.2f}), "
          f"speedup x{cold_min_us / cached_min_us:.0f}")

    # --- solo runtime of Objective_Gain under both gain modes -----------
    ns["gain_from_next_card"] = ns["gain_orig"]
    ogs_cold_ms, _, ogs_dec = bench_solo(
        ns, "Objective_Gain_Strategy", 0, False,
        solo_rounds, solo_repeats, seed=6001)
    cache, gstats, cached_gain = make_cached_gain()
    ns["gain_from_next_card"] = lambda hand: cached_gain(ns["gain_orig"], hand)
    ogs_cached_ms, _, _ = bench_solo(
        ns, "Objective_Gain_Strategy", 0, False,
        solo_rounds, solo_repeats, seed=6001)
    ogs_hit_rate = gstats["hits"] / max(1, gstats["hits"] + gstats["misses"])
    print(f"Objective_Gain solo: cold {ogs_cold_ms:.3f} ms/round, "
          f"cached {ogs_cached_ms:.3f} ms/round "
          f"(cache hit rate {100 * ogs_hit_rate:.1f}%)")

    # --- 3: main table over all 29 variants ------------------------------
    variants = build_variants()
    rows = []
    for i, (label, kind, cutoff, use_sc) in enumerate(variants):
        dec_us, dec_med_us = bench_decisions(
            ns, (label, kind, cutoff, use_sc), corpus, ctx,
            dec_passes, dec_warmup, seed=3000 + i)
        solo_ms, solo_min_ms, solo_dec = bench_solo(
            ns, kind, cutoff, use_sc, solo_rounds, solo_repeats, seed=7000 + i)
        mp_ms, mp_min_ms, mp_dec = bench_mp(
            ns, kind, cutoff, use_sc, mp_games, mp_repeats, seed=9000 + i)
        rows.append({
            "strategy": label, "decision_us": dec_us,
            "decision_us_median": dec_med_us,
            "solo_ms_per_round": solo_ms, "solo_ms_per_round_min": solo_min_ms,
            "solo_decisions_per_round": solo_dec,
            "mp_ms_per_game": mp_ms, "mp_ms_per_game_min": mp_min_ms,
            "mp_decisions_per_game": mp_dec,
        })
        print(f"  {label:<28} dec={dec_us:8.2f} us (med {dec_med_us:6.2f})  "
              f"solo={solo_ms:7.3f} ms/r ({solo_dec:.1f} dec)  "
              f"mp={mp_ms:7.2f} ms/g ({mp_dec:.1f} dec)", flush=True)

    # measure the no-op floor (pure loop + context plumbing)
    per_call = []
    noop = _Noop()
    player, others = ctx
    for p in range(dec_passes + dec_warmup):
        t0 = time.perf_counter()
        for hand in corpus:
            noop.draw_card(hand, player, others)
        dt = time.perf_counter() - t0
        if p >= dec_warmup:
            per_call.append(dt / len(corpus))
    floor_us = statistics.median(per_call) * 1e6
    print(f"No-op floor (loop + context plumbing): {floor_us:.2f} us/call")

    # --- write CSVs ------------------------------------------------------
    with open(os.path.join(HERE, "timing.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "decision_us_best", "decision_us_median",
                    "solo_ms_per_round_median", "solo_ms_per_round_min",
                    "solo_decisions_per_round",
                    "mp_ms_per_game_median", "mp_ms_per_game_min",
                    "mp_decisions_per_game", "noop_floor_us"])
        for r in rows:
            w.writerow([r["strategy"], f"{r['decision_us']:.3f}",
                        f"{r['decision_us_median']:.3f}",
                        f"{r['solo_ms_per_round']:.4f}",
                        f"{r['solo_ms_per_round_min']:.4f}",
                        f"{r['solo_decisions_per_round']:.2f}",
                        f"{r['mp_ms_per_game']:.3f}",
                        f"{r['mp_ms_per_game_min']:.3f}",
                        f"{r['mp_decisions_per_game']:.2f}",
                        f"{floor_us:.3f}"])

    with open(os.path.join(HERE, "timing_gain.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "unit"])
        w.writerow(["gain_cold_best", f"{cold_min_us:.2f}", "us per one-step call"])
        w.writerow(["gain_cold_median", f"{cold_med_us:.2f}", "us per one-step call"])
        w.writerow(["gain_cached_best", f"{cached_min_us:.2f}", "us per one-step call"])
        w.writerow(["gain_cached_median", f"{cached_med_us:.2f}", "us per one-step call"])
        w.writerow(["gain_speedup_best", f"{cold_min_us / cached_min_us:.1f}", "x"])
        w.writerow(["gain_corpus_hands", str(len(corpus)), "hands"])
        w.writerow(["gain_cache_size", str(cache_size), "distinct hands"])
        w.writerow(["ogs_solo_cold", f"{ogs_cold_ms:.4f}", "ms per round"])
        w.writerow(["ogs_solo_cached", f"{ogs_cached_ms:.4f}", "ms per round"])
        w.writerow(["ogs_solo_decisions", f"{ogs_dec:.2f}", "per round"])
        w.writerow(["ogs_cache_hit_rate_solo",
                    f"{100 * ogs_hit_rate:.1f}", "percent"])
        w.writerow(["noop_floor", f"{floor_us:.3f}", "us per call"])

    try:
        load1, load5, _ = os.getloadavg()
        env["loadavg_1min/5min_at_end"] = f"{load1:.2f}/{load5:.2f}"
    except OSError:
        pass
    with open(os.path.join(HERE, "timing_meta.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "value"])
        for k, v in env.items():
            w.writerow([k, v])
        for k, v in read_history():
            w.writerow([k, v])

    # --- LaTeX table body ------------------------------------------------
    # decision: best pass; solo/mp: median batch (see timing.csv for the rest)
    print("\n--- LaTeX table body (timing.csv) ---")
    for r in rows:
        print(f"{r['strategy']} & {r['decision_us']:.2f} & "
              f"{r['solo_ms_per_round']:.3f} & {r['solo_decisions_per_round']:.1f} & "
              f"{r['mp_ms_per_game']:.2f} & {r['mp_decisions_per_game']:.1f} \\\\")


if __name__ == "__main__":
    main()
