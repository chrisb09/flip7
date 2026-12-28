#!/usr/bin/env python3
"""Solo hand lengths and number-only versus full-score cutoffs.

python3 paper/hands.py --workers 2
Only hands*.csv and hands*.tex are written. Requires notebook dependencies
and g++; exact.py is imported but never changed. Eight fresh seeded batches
per policy keep the random streams independent of the physical worker count.
"""

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import subprocess
import tempfile
import time

import exact
import reproduce


HERE = Path(__file__).resolve().parent
SEED = 20261213
BATCHES = 8
METRICS = (
    "score", "valid", "seven", "total_draws", "distinct_numbers",
    "notebook_number_count", "hand_size", "action_draws", "duplicate_draws",
)
NS = None


def replace_once(source, old, new):
    """Fail loudly if the upstream recurrence changes."""
    assert source.count(old) == 1, old
    return source.replace(old, new)


def extended_source():
    """Reuse the finite-deck recurrence, adding a predicate and draw reward.

    The six inert Freeze/Flip Three cards can be removed for these deterministic
    cutoffs. Conditional on T effective draws, their expected prefix count is
    6*T/89: the 88 effective cards define 89 exchangeable gaps.
    """
    source = exact.SOURCE.split("int main() {")[0]
    changes = [
        ("std::array<double, 5>", "std::array<double, 6>"),
        ("bool protect, optimal, one_step;", "bool protect, optimal, one_step, number_only;"),
        ("Solver(int c, bool p, int mode) :", "Solver(int c, bool p, int mode, bool numbers = false) :"),
        ("one_step(mode == 2) {", "one_step(mode == 2), number_only(numbers) {"),
        ("double(k == 7), double(k)};", "double(k == 7), double(k), 0.};"),
        ("score >= cutoff", "(number_only ? sum[m] : score) >= cutoff"),
        ("z < 5", "z < 6"),
        ("Value{0., 0., 0., 0., double(k + 1)}",
         "Value{0., 0., 0., 0., double(k), 0.}"),
        ("for (auto &x : result) x /= remaining;",
         "for (auto &x : result) x /= remaining;\n        result[5] += 1.;"),
    ]
    for old, new in changes:
        source = replace_once(source, old, new)
    return source + r"""
int main() {
    // At six held ranks 0..5 with all modifiers and no SC, the next draw
    // either busts (distinct count remains six) or finishes seven.
    for (bool numbers : {false, true}) {
        Solver solver(100, false, 0, numbers);
        auto v = solver.solve(63, 63, solver.sc_index[3][2][0]);
        Value numerator{0., 0., 0., 0., 8.*6., 71.};
        for (int i = 6; i <= 12; ++i) {
            double score = 75 + 2*i;
            Value terminal{score, score*score, 1., 1., 7., 0.};
            for (int z = 0; z < 6; ++z) numerator[z] += i*terminal[z];
        }
        for (int z = 0; z < 6; ++z)
            assert(std::abs(v[z] - numerator[z]/71.) < 1e-10);
    }
    // A modifier changes the full-score decision, not the number-only one.
    {
        Solver full(24, false, 0), numbers(24, false, 0, true);
        auto a = full.solve(1 << 12, 32, 0);
        auto b = numbers.solve(1 << 12, 32, 0);
        assert(a[0] == 24. && a[5] == 0. && b[5] > 0.);
    }
    int cutoff, protect, numbers;
    std::cout << std::setprecision(17);
    while (std::cin >> cutoff >> protect >> numbers) {
        Solver solver(cutoff, protect, 0, numbers);
        auto v = solver.solve(0, 0, 0);
        std::cout << cutoff << " " << protect << " " << numbers;
        for (auto x : v) std::cout << " " << x;
        std::cout << " " << solver.visited << "\n";
    }
}
"""


def calculate_exact():
    start = time.perf_counter()
    jobs = [(c, p, n) for n in (0, 1) for p in (0, 1) for c in range(24, 33)]
    with tempfile.TemporaryDirectory(prefix="flip7-hands-", dir="/tmp/opencode") as tmp:
        source, binary = Path(tmp) / "hands.cpp", Path(tmp) / "hands"
        source.write_text(extended_source())
        subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-Wextra",
                        str(source), "-o", str(binary)], check=True)
        output = subprocess.run(
            [str(binary)], input="".join(f"{c} {p} {n}\n" for c, p, n in jobs),
            capture_output=True, text=True, check=True,
        ).stdout
    baseline = json.loads((HERE / "exact_results.json").read_text())["rows"]
    rows = []
    for line in output.splitlines():
        c, p, n, mean, second, valid, seven, distinct, draws, states = line.split()
        row = dict(cutoff=int(c), second_chance_override=int(p),
                   decision_basis="number_only" if int(n) else "full_score",
                   avg_score=float(mean), second_moment=float(second),
                   valid_pct=100 * float(valid), flip7_pct=100 * float(seven),
                   avg_distinct_numbers=float(distinct),
                   avg_effective_draws=float(draws),
                   avg_total_draws=float(draws) * 95 / 89, states=int(states))
        row["avg_notebook_number_count"] = float(distinct) + 1 - float(valid)
        if not int(n):
            old = next(r for r in baseline if r["cutoff"] == int(c)
                       and r["second_chance_override"] == bool(int(p)))
            for field in ("avg_score", "second_moment", "valid_pct", "flip7_pct"):
                assert math.isclose(row[field], old[field], abs_tol=1e-10), field
            assert math.isclose(row["avg_notebook_number_count"], old["avg_cards"],
                                abs_tol=1e-10)
        rows.append(row)
    assert len(rows) == 36
    for basis in ("number_only", "full_score"):
        for c in range(24, 33):
            plain, protected = [r for r in rows if r["decision_basis"] == basis
                                and r["cutoff"] == c]
            assert protected["avg_score"] >= plain["avg_score"]
            assert math.isclose(plain["valid_pct"], protected["valid_pct"], abs_tol=1e-10)
    return rows, time.perf_counter() - start


def init_worker():
    global NS
    NS = reproduce.load_notebook_namespace(reproduce.DEFAULT_NB)
    original = NS["draw_next_card"]
    NS["draw_counts"] = [0, 0, 0]

    def counted_draw(hand, deck):
        card = original(hand, deck)
        counts = NS["draw_counts"]
        counts[0] += 1
        counts[1] += card in ("Freeze", "Flip Three", "Second Chance")
        # draw_next_card has already appended this card.
        counts[2] += isinstance(card, int) and hand.count(card) == 2
        return card

    NS["draw_next_card"] = counted_draw
    check_notebook()


def check_notebook():
    """Exercise actual notebook bust retention and SC discard semantics."""
    original = NS["draw_next_card"]

    def run(cards):
        sequence = iter(cards)

        def fixed_draw(hand, deck):
            card = next(sequence)
            deck.remove(card)
            hand.append(card)
            return card

        NS["draw_next_card"] = fixed_draw
        return NS["keep_drawing"](NS["Always_Draw_Strategy"](), debug=False)

    try:
        hand, score, valid = run([12, 12])
        assert hand == [12, 12] and score == 0 and not valid
        hand, score, valid = run(["Second Chance", "Second Chance", 12, 12, 12])
        assert hand == [12, 12] and score == 0 and not valid
    finally:
        NS["draw_next_card"] = original


def simulate(task):
    index, variant, rounds, seed, number_only = task
    label, kind, cutoff, protect = variant
    random.seed(seed)
    strategy = reproduce.make_strategy(NS, kind, cutoff, protect)
    if number_only:
        strategy._draw_card = lambda hand: (
            (protect and "Second Chance" in hand)
            or sum(c for c in hand if isinstance(c, int)) < cutoff
        )
    sums = [0] * len(METRICS)
    squares = [0] * len(METRICS)
    for _ in range(rounds):
        if hasattr(strategy, "reset_round"):
            strategy.reset_round()
        NS["draw_counts"][:] = [0, 0, 0]
        hand, score, valid = NS["keep_drawing"](strategy, debug=False)
        nc = NS["number_card_amount"](hand)
        distinct = len({card for card in hand if isinstance(card, int)})
        assert nc == distinct + int(not valid)
        draws, actions, duplicates = NS["draw_counts"]
        assert draws >= len(hand) and draws >= distinct + duplicates
        values = (score, valid, valid and nc == 7, draws, distinct, nc,
                  len(hand), actions, duplicates)
        for i, value in enumerate(values):
            sums[i] += value
            squares[i] += value * value
    return index, sums, squares


def summarize(results, variants, rounds):
    rows = []
    for index, variant in enumerate(variants):
        chunks = [r for r in results if r[0] == index]
        assert len(chunks) == BATCHES
        row = {"variant": variant[0], "rounds": rounds,
               "seed_base": SEED + index * 100, "batches": BATCHES}
        for i, metric in enumerate(METRICS):
            mean = sum(r[1][i] for r in chunks) / rounds
            variance = max(0, sum(r[2][i] for r in chunks) / rounds - mean * mean)
            row[f"avg_{metric}"] = mean
            row[f"se_{metric}"] = math.sqrt(variance / rounds)
        rows.append(row)
    return rows


def compare_saved(rows):
    saved = json.loads((HERE / "fixed_results.json").read_text())["solo"]
    lookup = {r["variant"]: r for r in saved["rows"]}
    for row in rows:
        old = lookup[row["variant"]]
        row["saved_rounds"] = saved["rounds"]
        for new, oldfield, scale in (
            ("score", "avg_score", 1), ("valid", "valid_pct", 100),
            ("seven", "flip7_pct", 100), ("notebook_number_count", "avg_cards", 1),
        ):
            row[f"saved_{oldfield}"] = old[oldfield]
            row[f"delta_{oldfield}"] = scale * row[f"avg_{new}"] - old[oldfield]
            if new in ("valid", "seven"):
                p = old[oldfield] / 100
                oldse = math.sqrt(p * (1 - p) / saved["rounds"])
            elif new == "score":
                oldse = old["se"]
            else:
                # The archive has no number-count variance: no invented z-score.
                continue
            difference = row[f"avg_{new}"] - old[oldfield] / scale
            combined_se = math.hypot(row[f"se_{new}"], oldse)
            row[f"saved_comparison_z_{new}"] = (
                difference / combined_se if combined_se else
                (0.0 if difference == 0 else math.copysign(math.inf, difference))
            )
        row["saved_inferred_distinct_numbers"] = old["avg_cards"] - (1 - old["valid_pct"] / 100)


def check_saved_comparison():
    """Zero observed seven events in both runs must give z=0, not divide by zero."""
    old = next(r for r in json.loads((HERE / "fixed_results.json").read_text())["solo"]["rows"]
               if r["variant"] == "Draw_N_Cards_Strategy")
    row = dict(variant=old["variant"], avg_score=old["avg_score"], se_score=old["se"],
               avg_valid=old["valid_pct"] / 100, se_valid=0,
               avg_seven=0, se_seven=0, avg_notebook_number_count=old["avg_cards"])
    assert old["flip7_pct"] == 0
    compare_saved([row])
    assert row["saved_comparison_z_seven"] == row["saved_comparison_z_score"] == 0


def run_solo(workers, rounds, validation_rounds):
    start = time.perf_counter()
    variants = reproduce.build_variants()
    tasks = [(i, v, rounds // BATCHES, SEED + i * 100 + b, False)
             for i, v in enumerate(variants) for b in range(BATCHES)]
    validation_variants = [(f"number-only stop@{c} {'+SC' if p else 'plain'}",
                            "cutoff", c, p) for p in (False, True) for c in (26, 32)]
    # Distinct seed family; do not reuse any original-policy random stream.
    validation_tasks = [
        (i, v, validation_rounds // BATCHES, SEED + 100000 + i * 100 + b, True)
        for i, v in enumerate(validation_variants) for b in range(BATCHES)
    ]
    with mp.Pool(workers, initializer=init_worker) as pool:
        results = pool.map(simulate, tasks)
        validation_results = pool.map(simulate, validation_tasks)
    rows = summarize(results, variants, rounds)
    validation = summarize(validation_results, validation_variants, validation_rounds)
    for i, row in enumerate(validation):
        row["seed_base"] = SEED + 100000 + i * 100
        row["cutoff"] = validation_variants[i][2]
        row["second_chance_override"] = int(validation_variants[i][3])
    return rows, validation, time.perf_counter() - start


def validate_exact(simulation, validation, exact_rows):
    for row in simulation + validation:
        if row in validation:
            basis = "number_only"
            cutoff, protect = row["cutoff"], row["second_chance_override"]
        elif row["variant"].startswith("stop@"):
            basis = "full_score"
            cutoff = int(row["variant"].split()[0][5:])
            protect = int(row["variant"].endswith("+SC"))
        else:
            continue
        target = next(r for r in exact_rows if r["decision_basis"] == basis
                      and r["cutoff"] == cutoff and r["second_chance_override"] == protect)
        for metric, field, scale in (
            ("score", "avg_score", 1), ("valid", "valid_pct", 100),
            ("seven", "flip7_pct", 100), ("total_draws", "avg_total_draws", 1),
            ("distinct_numbers", "avg_distinct_numbers", 1),
        ):
            difference = row[f"avg_{metric}"] - target[field] / scale
            se = row[f"se_{metric}"]
            z = difference / se if se else (
                0.0 if abs(difference) < 1e-12 else math.copysign(math.inf, difference)
            )
            row[f"exact_z_{metric}"] = z
            assert abs(z) < 5, (row["variant"], metric, z)


def write_csv(name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (HERE / name).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(name):
    with (HERE / name).open() as stream:
        return [{k: float(v) if v and k not in ("variant", "decision_basis") else v
                 for k, v in row.items()} for row in csv.DictReader(stream)]


def short_label(row):
    label = row["variant"]
    if label.startswith("stop@"):
        return label.split()[0].replace("stop@", "") + (" +SC" if label.endswith("+SC") else " plain")
    return {
        "Objective_Gain_Strategy": "One-step gain (cached)",
        "GLM_Multiplayer_Strategy": "GLM multiplayer",
        "Claude_Multiplayer_Strategy": "Claude multiplayer",
        "Gemini_Second_Chance_Strategy": "Gemini +SC",
        "Gemini_Strategy": "Gemini",
        "Draw_Based_On_Card_Sum_Based_Benefit": "Benefit table",
        "Improved_Random_Strategy": "Improved random",
        "Random_Based_On_Regression": "Regression random",
        "Draw_N_Cards_Strategy": "Draw 3 (state reset)",
        "Always_Draw_Strategy": "Always draw",
        "Coin_Flip_Strategy": "Coin flip",
    }[label]


def write_tex(exact_rows, rows):
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Solo policy & Mean points & All draws & Distinct numbers & Seven (\%) \\",
        r"\midrule",
    ]
    for i, row in enumerate(rows):
        if i in (9, 18):
            lines.append(r"\midrule")
        lines.append(
            f'{short_label(row)} & {row["avg_score"]:.3f} & '
            f'{row["avg_total_draws"]:.3f} & {row["avg_distinct_numbers"]:.3f} & '
            f'{100 * row["avg_seven"]:.3f}' + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (HERE / "hands_table.tex").write_text("\n".join(lines))
    lines = [
        r"\begin{tabular}{rrrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{4}{c}{Plain cutoff} & \multicolumn{4}{c}{+SC cutoff} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"& \multicolumn{2}{c}{Mean points} & \multicolumn{2}{c}{Seven (\%)}"
        r"& \multicolumn{2}{c}{Mean points} & \multicolumn{2}{c}{Seven (\%)} \\",
        r"Cutoff & Full & Number & Full & Number & Full & Number & Full & Number \\",
        r"\midrule",
    ]
    for cutoff in range(24, 33):
        fields = [str(cutoff)]
        for protect in (0, 1):
            pair = [next(r for r in exact_rows if r["cutoff"] == cutoff
                         and r["second_chance_override"] == protect
                         and r["decision_basis"] == basis)
                    for basis in ("full_score", "number_only")]
            fields += [f'{r["avg_score"]:.3f}' for r in pair]
            fields += [f'{r["flip7_pct"]:.3f}' for r in pair]
        lines.append(" & ".join(fields) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (HERE / "hands_cutoffs.tex").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 9))
    parser.add_argument("--rounds", type=int, default=200000)
    parser.add_argument("--validation-rounds", type=int, default=100000)
    parser.add_argument("--exact-only", action="store_true")
    parser.add_argument("--tex", action="store_true", help="refresh tables from existing CSV only")
    args = parser.parse_args()
    if args.tex:
        write_tex(read_csv("hands_cutoffs.csv"), read_csv("hands_solo.csv"))
        return
    if min(args.rounds, args.validation_rounds) < BATCHES or (
        args.rounds % BATCHES or args.validation_rounds % BATCHES
    ):
        parser.error("round counts must be positive multiples of eight")
    check_saved_comparison()
    exact_rows, exact_seconds = calculate_exact()
    write_csv("hands_cutoffs.csv", exact_rows)
    print(f"36 exact policies and recurrence checks: {exact_seconds:.2f}s", flush=True)
    if args.exact_only:
        return
    rows, validation, solo_seconds = run_solo(args.workers, args.rounds, args.validation_rounds)
    write_csv("hands_solo.csv", rows)
    write_csv("hands_validation.csv", validation)
    compare_saved(rows)
    validate_exact(rows, validation, exact_rows)
    write_csv("hands_solo.csv", rows)
    write_csv("hands_validation.csv", validation)
    write_tex(exact_rows, rows)
    meta = {
        "workers": args.workers, "rounds_per_original_policy": args.rounds,
        "original_policies": len(rows), "validation_rounds_per_policy": args.validation_rounds,
        "validation_policies": len(validation), "seed": SEED, "logical_batches": BATCHES,
        "exact_wall_seconds_including_compile": exact_seconds,
        "solo_wall_seconds_including_notebook_load_and_validation": solo_seconds,
        "exact_checks": "closed-form suffix; modifier predicate; 18 archived baselines",
        "notebook_checks": "bust duplicate retained; repeated SC discarded; state reset",
        "simulation_checks": "22 policies x 5 metrics within 5 Monte Carlo SE of exact",
    }
    for name in ("paper/reference_notebook.ipynb", "paper/fixed_results.json",
                 "paper/exact.py", "paper/hands.py"):
        meta[f"sha256_{name}"] = hashlib.sha256((HERE.parent / name).read_bytes()).hexdigest()
    write_csv("hands_meta.csv", [{"key": k, "value": v} for k, v in meta.items()])
    print(f"29 fresh policies plus 4 validation policies: {solo_seconds:.2f}s", flush=True)
    for row in rows:
        print(f'{row["variant"]}: points={row["avg_score"]:.4f}, '
              f'draws={row["avg_total_draws"]:.4f}, '
              f'distinct={row["avg_distinct_numbers"]:.4f}, '
              f'seven={100 * row["avg_seven"]:.4f}%')


if __name__ == "__main__":
    main()
