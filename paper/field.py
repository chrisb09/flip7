#!/usr/bin/env python3
"""Seeded fixed-size random-seat field study; outputs field*.csv only.

36 cutoff policies vary only the voluntary stopping sum (modified score or
integer-number sum); 11 original extra candidates and the 15-label opponent
pool are unchanged. Actual scoring and action targeting always use notebook
rules. Round outcomes include rounds in which the focal player never acts.
"""

import argparse
import contextlib
import csv
import datetime
import hashlib
import io
import json
import math
import multiprocessing as mp
import platform
import random
import time
from pathlib import Path

import reproduce

HERE = Path(__file__).resolve().parent
ROUND_METRICS = ("seven", "number_cards", "draws", "no_turn", "no_decision")
NS = None
STATE = None


def variants():
    rows = []
    for basis in ("modified_score", "number_sum"):
        for sc in (False, True):
            for cutoff in range(24, 33):
                rows.append((f"stop@{cutoff} {'+SC' if sc else 'plain'} {basis}",
                             "cutoff", basis, cutoff, sc))
    for label, kind, cutoff, sc in reproduce.build_variants()[18:]:
        rows.append((label, kind, "original", cutoff, sc))
    assert len(rows) == 47
    return rows


def make_strategy(ns, variant):
    _, kind, basis, cutoff, sc = variant
    if kind != "cutoff" or basis == "modified_score":
        return reproduce.make_strategy(ns, kind, cutoff, sc)

    class NumberSumCutoff(ns["Cutoff_Strategy"]):
        def _draw_card(self, hand):
            if self.use_second_chance and "Second Chance" in hand:
                return True
            return sum(c for c in hand if isinstance(c, int)) < self.cutoff

    return NumberSumCutoff(cutoff, use_second_chance=sc)


def turn(player):
    if player.id == STATE["seat"]:
        STATE["turn"] = True


def end_round(players, flip7_player):
    p = players[STATE["seat"]]
    numbers = [c for c in p.hand if isinstance(c, int)]
    assert len(numbers) == len(set(numbers))
    seven = int(len(set(numbers)) == 7)
    assert seven == int(flip7_player is p)
    values = (seven, len(numbers), STATE["draws"],
              int(not STATE["turn"]), int(STATE["decisions"] == 0))
    for key, value in zip(ROUND_METRICS, values):
        STATE["totals"][key] += value
    STATE["rounds"] += 1
    STATE.update(draws=0, turn=False, decisions=0)


def instrument(ns, notebook):
    """Insert observation hooks into unchanged notebook control flow."""
    nb = json.loads(Path(notebook).read_text())
    source = "".join(nb["cells"][11]["source"])
    before = "            # Forced draws from Flip Three\n"
    after = "    return round_scores\n"
    assert source.count(before) == source.count(after) == 1
    source = source.replace(before, "            _field_turn(player)\n" + before)
    source = source.replace(after, "    _field_end(players, flip7_player)\n" + after)
    ns.update(_field_turn=turn, _field_end=end_round)
    exec(source, ns)
    original = ns["draw_and_resolve"]

    def counted_resolve(card, player, players):
        if player.id == STATE["seat"]:
            STATE["draws"] += 1
        return original(card, player, players)

    ns["draw_and_resolve"] = counted_resolve


class CountDecisions:
    def __init__(self, inner):
        self.inner = inner

    def draw_card(self, hand, player, other_players):
        STATE["decisions"] += 1
        return self.inner.draw_card(hand, player, other_players)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def init_worker(notebook):
    global NS
    NS = reproduce.load_notebook_namespace(notebook)  # per-process gain cache
    instrument(NS, notebook)


def game(ns, variant, size, observed=True):
    global STATE
    pool = reproduce.get_pool(ns)
    seat = random.randrange(size)
    selected = [random.choice(pool)() for _ in range(size)]
    focal = make_strategy(ns, variant)
    selected[seat] = CountDecisions(focal) if observed else focal
    if observed:
        STATE = dict(seat=seat, draws=0, turn=False, decisions=0, rounds=0,
                     totals=dict.fromkeys(ROUND_METRICS, 0))
    result = ns["simulate_game"](selected)
    if observed:
        assert STATE["rounds"] == result["rounds_played"]
    return result, seat


def parity_check(notebook):
    """Compare scores, winners, rounds AND RNG states to uncached notebook."""
    nb = json.loads(Path(notebook).read_text())
    raw = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for idx in (0, 1, 2, 4, 5, 6, 11):
            exec("".join(nb["cells"][idx]["source"]), raw)
        exec("".join(nb["cells"][3]["source"]).split("print(chance_to_fail)")[0], raw)
    observed = reproduce.load_notebook_namespace(notebook)
    instrument(observed, notebook)
    count = 0
    for size in range(3, 9):
        for i, variant in enumerate(variants()):
            seed = 8_100_000 + size * 1000 + i
            random.seed(seed)
            expected = game(raw, variant, size, False)
            expected_rng = random.getstate()
            random.seed(seed)
            actual = game(observed, variant, size)
            assert actual == expected, (size, variant, actual, expected)
            assert random.getstate() == expected_rng
            count += 1
    # Explicit modifier/SC semantics, independent of stochastic coverage.
    for basis in ("modified_score", "number_sum"):
        s = make_strategy(observed, ("test", "cutoff", basis, 24, False))
        assert s._draw_card([10, 8, "+10"]) == (basis == "number_sum")
        assert s._draw_card([10, 8, "x2"]) == (basis == "number_sum")
        s = make_strategy(observed, ("test", "cutoff", basis, 24, True))
        assert s._draw_card([12, 11, 10, "Second Chance"])
    instrumentation_check(observed)
    return count


def instrumentation_check(ns):
    """Exercise inactive rounds and discarded draws without depending on seeds."""
    global STATE
    STATE = dict(seat=0, draws=0, turn=False, decisions=0, rounds=0,
                 totals=dict.fromkeys(ROUND_METRICS, 0))
    players = [ns["Player"](i, ns["Always_Draw_Strategy"]()) for i in range(3)]
    end_round(players, None)
    assert STATE["totals"] == dict(seven=0, number_cards=0, draws=0,
                                   no_turn=1, no_decision=1)
    p = players[0]
    turn(p)
    for card in (10, "Second Chance", 10, "+10", "Flip Three", "Freeze"):
        ns["draw_and_resolve"](card, p, players)
    assert p.hand == [10, "+10"]
    assert not p.busted
    assert ns["number_card_sum"](p.hand) == 20
    assert ns["number_card_sum"]([10, 8, "x2"]) == 36
    end_round(players, None)
    assert STATE["totals"]["draws"] == 6
    assert STATE["totals"]["number_cards"] == 1
    assert STATE["totals"]["no_turn"] == 1
    p.hand = list(range(7))
    end_round(players, p)
    assert STATE["totals"]["seven"] == 1
    assert STATE["rounds"] == 3


def run_chunk(task):
    variant_id, size, chunk, games, seed = task
    random.seed(seed)
    variant = variants()[variant_id]
    sums = {}
    start = time.perf_counter()
    for _ in range(games):
        result, seat = game(NS, variant, size)
        r = result["rounds_played"]
        values = dict(win=int(seat in result["winner_ids"]),
                      score=result["scores"][seat], rounds=r, **STATE["totals"])
        for name, value in values.items():
            sums[name + "_sum"] = sums.get(name + "_sum", 0) + value
            sums[name + "_sumsq"] = sums.get(name + "_sumsq", 0) + value * value
            if name in ROUND_METRICS:
                key = name + "_rounds_cross"
                sums[key] = sums.get(key, 0) + value * r
    return dict(variant_id=variant_id, players=size, chunk=chunk, games=games,
                seed=seed, elapsed_seconds=time.perf_counter() - start, **sums)


def mean_se(total, square, n):
    mean = total / n
    return mean, math.sqrt(max(0, square - total * total / n) / (n * (n - 1)))


def summarize(parts):
    n = sum(p["games"] for p in parts)
    raw = {k: sum(p[k] for p in parts) for k in parts[0]
           if k.endswith(("_sum", "_sumsq", "_cross"))}
    variant_id, size = parts[0]["variant_id"], parts[0]["players"]
    label, kind, basis, cutoff, sc = variants()[variant_id]
    row = dict(variant_id=variant_id, policy=label, kind=kind, basis=basis,
               cutoff=cutoff, second_chance=int(sc), players=size, games=n)
    for key in ("win", "score", "rounds"):
        row[key + "_mean"], row[key + "_se"] = mean_se(
            raw[key + "_sum"], raw[key + "_sumsq"], n)
    rounds = raw["rounds_sum"]
    for key in ROUND_METRICS:
        ratio = raw[key + "_sum"] / rounds
        residual_ss = (raw[key + "_sumsq"] - 2 * ratio * raw[key + "_rounds_cross"]
                       + ratio * ratio * raw["rounds_sumsq"])
        se = math.sqrt(max(0, residual_ss) * n / (n - 1)) / rounds
        row[key + "_per_round"] = ratio
        row[key + "_se"] = se
        row[key + "_ci95_low"] = ratio - 1.96 * se
        row[key + "_ci95_high"] = ratio + 1.96 * se
    row.update(raw)
    return row


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", type=int, default=2000, help="per policy per size")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026121300)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    if args.games < 8 or args.workers < 1:
        ap.error("games must be >=8; workers must be >=1")
    notebook = reproduce.DEFAULT_NB
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    start = time.perf_counter()
    checks = parity_check(notebook)
    print(f"Parity: {checks} games match uncached notebook and RNG state", flush=True)
    if args.check_only:
        return
    games = 8 if args.smoke else args.games
    prefix = "field_smoke" if args.smoke else "field"
    metadata = dict(started_utc=started, status="running", games_per_policy_size=games,
                    workers=args.workers, logical_chunks=8, policies=47,
                    sizes="3,4,5,6,7,8", base_seed=args.seed, parity_games=checks,
                    notebook_sha256=hashlib.sha256(notebook.read_bytes()).hexdigest(),
                    python=platform.python_version(),
                    design="uniform 15-label opponents with replacement; uniform focal seats",
                    bases="cutoffs only; extras and opponent pool unchanged",
                    seed_formula="base_seed + players*100000 + variant_id*100 + chunk",
                    seven="terminal hand has seven distinct integers",
                    number_cards="terminal held integer cards, including busted hands",
                    draws="all resolved focal draws, including actions and discarded duplicates",
                    no_turn="focal never entered turn body after done/frozen checks",
                    no_decision="focal never called voluntary draw_card",
                    round_denominator="all game rounds, including inactive focal rounds",
                    moments="sums/sumsq of game totals; metric_rounds_cross=sum(game metric total*game rounds)",
                    se="sample SE for game means; game-cluster delta SE for pooled round ratios",
                    ci95="unclipped normal 1.96 SE; proportions use fraction units",
                    notebook_caveat="players recreated every round with score=0; notebook turn scheduling preserved")
    meta_path = HERE / (prefix + "_meta.csv")

    def save_meta():
        write_rows(meta_path, [dict(key=k, value=v) for k, v in metadata.items()])

    save_meta()
    tasks = []
    for size in range(3, 9):
        for variant_id in range(47):
            for chunk in range(8):
                n = games // 8 + int(chunk < games % 8)
                seed = args.seed + size * 100000 + variant_id * 100 + chunk
                tasks.append((variant_id, size, chunk, n, seed))
    parts = {}
    summary = []
    chunk_path = HERE / (prefix + "_chunks.csv")
    with chunk_path.open("w", newline="") as f:
        writer = None
        with mp.Pool(args.workers, initializer=init_worker,
                     initargs=(str(notebook),)) as pool:
            for result in pool.imap_unordered(run_chunk, tasks, chunksize=1):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(result))
                    writer.writeheader()
                writer.writerow(result)
                f.flush()
                key = result["players"], result["variant_id"]
                parts.setdefault(key, []).append(result)
                if len(parts[key]) == 8:
                    row = summarize(parts[key])
                    summary.append(row)
                    write_rows(HERE / (prefix + ".csv"),
                               sorted(summary, key=lambda x: (x["players"], x["variant_id"])))
                    print(f"{len(summary)}/282 size={key[0]} {row['policy']} "
                          f"win={row['win_mean']:.4f} SE={row['win_se']:.4f} "
                          f"elapsed={time.perf_counter()-start:.1f}s", flush=True)
    metadata.update(status="complete", elapsed_seconds=time.perf_counter() - start,
                    total_games=games * 47 * 6, summary_rows=len(summary),
                    finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save_meta()


if __name__ == "__main__":
    main()
