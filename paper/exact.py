#!/usr/bin/env python3
"""Finite-deck DP for flip7.ipynb's keep_drawing, not the multiplayer rules.

Run: python3 paper/exact.py --validate
Requires Python's standard library and g++. Outputs only paper/exact* data.
The recurrence is exact; its numerical evaluation uses IEEE double precision.
"""

import argparse
import contextlib
import csv
from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path
import random
import subprocess
import tempfile

from reproduce import DEFAULT_NB

HERE = Path(__file__).resolve().parent
SOURCE = r"""
#include <array>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

// Equal held-number duplicates have identical effects, regardless of rank.
// State: number mask, bonus mask, SC drawn, SC consumed, SC held.
struct State { int drawn, used, held; };
using Value = std::array<double, 5>; // score, score^2, valid, flip7, number count
struct Solver {
    std::array<int, 8192> count{}, sum{}, squares{}, mass{}, index{};
    std::array<int, 64> bonus_count{}, bonus_sum{};
    std::array<std::array<std::array<int, 2>, 4>, 4> sc_index{};
    std::vector<State> sc;
    std::vector<Value> memo;
    int cutoff;
    bool protect, optimal, one_step;
    unsigned long visited = 0;

    Solver(int c, bool p, int mode) :
        cutoff(c), protect(p), optimal(mode == 1), one_step(mode == 2) {
        int masks = 0;
        for (int m = 0; m < 8192; ++m) {
            for (int i = 0; i <= 12; ++i) if (m & (1 << i)) {
                ++count[m]; sum[m] += i; squares[m] += i*i; mass[m] += (i ? i : 1);
            }
            if (count[m] < 7) index[m] = masks++;
        }
        for (int b = 0; b < 64; ++b) {
            for (int i = 0; i < 6; ++i) if (b & (1 << i)) {
                ++bonus_count[b];
                if (i < 5) bonus_sum[b] += 2 * (i + 1);
            }
        }
        for (int j = 0; j <= 3; ++j)
            for (int u = 0; u <= j; ++u)
                for (int h = 0; h <= 1 && u + h <= j; ++h) {
                    sc_index[j][u][h] = sc.size();
                    sc.push_back({j, u, h});
                }
        assert(sc.size() == 16 && masks == 4096);
        memo.resize(masks * 64 * sc.size());
        for (auto &v : memo) v[0] = -1;
    }

    Value solve(int m, int b, int a) {
        const auto [j, u, h] = sc[a];
        const int k = count[m];
        const int score = sum[m] * ((b & 32) ? 2 : 1) + bonus_sum[b];
        const int reward = score + (k == 7 ? 15 : 0);
        Value stop{double(reward), double(reward * reward), 1.,
                   double(k == 7), double(k)};
        if (k == 7) return stop;
        if (one_step) {
            // Policy counts the hand only. Actual transition weights below
            // also remove consumed duplicates and discarded SC cards.
            const int d0 = mass[m] - k;
            const int gain = ((b & 32) ? 2 : 1)*(650-squares[m])
                           + 30-bonus_sum[b] + ((b & 32) ? 0 : sum[m])
                           + (k == 6 ? 15*(79-k-d0) : 0) - (h ? 0 : score*d0);
            if (gain < 0) return stop;
        } else if (!optimal && score >= cutoff && !(protect && h)) return stop;
        auto &cached = memo[(index[m] * 64 + b) * sc.size() + a];
        if (cached[0] >= 0) return cached;
        ++visited;
        const int duplicates = mass[m] - k - u;
        const int remaining = 88 - k - bonus_count[b] - j - u;
        assert(duplicates >= 0 && remaining > 0);
        Value result{};
        int total_weight = 0;
        auto add = [&](int weight, const Value &v) {
            total_weight += weight;
            for (int z = 0; z < 5; ++z) result[z] += weight * v[z];
        };
        for (int i = 0; i <= 12; ++i)
            if (!(m & (1 << i)))
                add(i ? i : 1, solve(m | (1 << i), b, a));
        for (int i = 0; i < 6; ++i)
            if (!(b & (1 << i))) add(1, solve(m, b | (1 << i), a));
        if (j < 3)
            add(3 - j, solve(m, b, sc_index[j + 1][u][1]));
        if (duplicates) {
            if (h) add(duplicates, solve(m, b, sc_index[j][u + 1][0]));
            else add(duplicates, Value{0., 0., 0., 0., double(k + 1)});
        }
        assert(total_weight == remaining);
        for (auto &x : result) x /= remaining;
        // Full protection makes every next score weakly exceed the banked score.
        if (optimal && h) assert(result[0] >= score - 1e-10);
        if (optimal && stop[0] > result[0]) result = stop;
        cached = result;
        return result;
    }
};

int main() {
    // Closed-form suffix checks exercise discarded duplicates and wasted SC.
    {
        Solver solver(27, true, false);
        for (int used : {0, 2}) {
            const auto v = solver.solve(63, 63, solver.sc_index[3][used][1]);
            const int d = 10 - used, n = 73 - used;
            Value numerator{double(d * 60), double(d * 3600),
                            double(d), 0., double(d * 6)};
            for (int i = 6; i <= 12; ++i) {
                const int score = 75 + 2 * i;
                Value terminal{double(score), double(score * score), 1., 1., 7.};
                for (int z = 0; z < 5; ++z) numerator[z] += i * terminal[z];
            }
            for (int z = 0; z < 5; ++z)
                assert(std::abs(v[z] - numerator[z] / n) < 1e-10);
        }
    }
    {
        Solver solver(100, false, false);
        const auto v = solver.solve(63, 63, solver.sc_index[3][2][0]);
        Value numerator{0., 0., 0., 0., 8. * 7.};
        for (int i = 6; i <= 12; ++i) {
            const int score = 75 + 2 * i;
            Value terminal{double(score), double(score * score), 1., 1., 7.};
            for (int z = 0; z < 5; ++z) numerator[z] += i * terminal[z];
        }
        for (int z = 0; z < 5; ++z)
            assert(std::abs(v[z] - numerator[z] / 71) < 1e-10);
    }
    int cutoff, protect, optimal;
    std::cout << std::setprecision(17);
    while (std::cin >> cutoff >> protect >> optimal) {
        Solver solver(cutoff, protect, optimal);
        const auto value = solver.solve(0, 0, 0);
        std::cout << cutoff << " " << protect << " " << optimal;
        for (auto x : value) std::cout << " " << x;
        std::cout << " " << solver.visited << "\n";
    }
}
"""


def calculate(precision_check=False):
    """Keep the 168 MB state table in compiled code, not Python objects."""
    jobs = [(1, 0, 0)]
    jobs += [(c, p, 0) for p in (0, 1) for c in range(24, 33)]
    jobs += [(0, 0, 2), (0, 0, 1)]
    temp_root = Path("/tmp/opencode")
    with tempfile.TemporaryDirectory(
        prefix="flip7-exact-", dir=temp_root if temp_root.is_dir() else None
    ) as directory:
        source = Path(directory) / "exact.cpp"
        binary = Path(directory) / "exact"
        source.write_text(SOURCE)
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-Wall", "-Wextra",
             str(source), "-o", str(binary)], check=True
        )
        output = subprocess.run(
            [str(binary)],
            input="".join(f"{c} {p} {o}\n" for c, p, o in jobs),
            capture_output=True, text=True, check=True
        ).stdout
        precision_difference = None
        if precision_check:
            source.write_text(SOURCE.replace(
                "using Value = std::array<double, 5>",
                "using Value = std::array<long double, 5>"
            ))
            subprocess.run(
                ["g++", "-std=c++17", "-O3", "-Wall", "-Wextra",
                 str(source), "-o", str(binary)], check=True
            )
            precision_jobs = [(27, 0, 0), (27, 1, 0), (0, 0, 2), (0, 0, 1)]
            reference = subprocess.run(
                [str(binary)],
                input="".join(f"{c} {p} {o}\n" for c, p, o in precision_jobs),
                capture_output=True, text=True, check=True
            ).stdout
            regular = {tuple(line.split()[:3]): list(map(float, line.split()[3:8]))
                       for line in output.splitlines()}
            precision_difference = max(
                abs(a - b)
                for line in reference.splitlines()
                for a, b in zip(
                    regular[tuple(line.split()[:3])],
                    map(float, line.split()[3:8])
                )
            )
            assert precision_difference < 1e-10, precision_difference
    rows = []
    for line in output.splitlines():
        c, p, o, mean, second, valid, flip, cards, states = line.split()
        rows.append({
            "cutoff": int(c), "second_chance_override": bool(int(p)),
            "optimal": o == "1", "one_step": o == "2", "avg_score": float(mean),
            "second_moment": float(second), "valid_pct": 100 * float(valid),
            "flip7_pct": 100 * float(flip), "avg_cards": float(cards),
            "states": int(states),
        })
    assert len(rows) == len(jobs)
    return rows, precision_difference


def check(rows):
    """A rational closed form checks weighting, doubling, and terminal moments."""
    # At plain cutoff 1, zero, x2 and SC are initially inert. Among 83 cards
    # that end the hand, 78 are positive numbers and five are additive bonuses.
    # x2 precedes the first such card with probability 1/84; zero does likewise.
    mean = Fraction(680, 83) + Fraction(650, 83 * 84)
    second = Fraction(6084 + 220, 83) + Fraction(3 * 6084, 83 * 84)
    cards = Fraction(78, 83) + Fraction(1, 84)
    first = rows[0]
    for field, expected in (
        ("avg_score", mean), ("second_moment", second), ("avg_cards", cards),
        ("valid_pct", 100), ("flip7_pct", 0)
    ):
        assert math.isclose(first[field], float(expected), abs_tol=1e-11), (
            field, first[field], expected
        )
    for row in rows:
        assert 0 <= row["flip7_pct"] <= row["valid_pct"] <= 100 + 1e-10
        assert row["second_moment"] + 1e-10 >= row["avg_score"] ** 2
    for cutoff in range(24, 33):
        plain, protected = [
            row for row in rows if row["cutoff"] == cutoff and not row["optimal"]
        ]
        assert protected["avg_score"] >= plain["avg_score"]
        assert math.isclose(plain["valid_pct"], protected["valid_pct"],
                            abs_tol=1e-10)
    assert rows[-1]["avg_score"] >= max(row["avg_score"] for row in rows[:-1])
    return {
        "cutoff_1_plain_mean_fraction": str(mean),
        "cutoff_1_plain_second_moment_fraction": str(second),
        "cutoff_1_plain_cards_fraction": str(cards),
        "closed_form_and_probability_checks": "passed",
        "discarded_duplicate_and_wasted_SC_suffix_checks": "passed",
    }


def compare(rows, saved):
    samples = saved["solo"]["rounds"]
    lookup = {row["variant"]: row for row in saved["solo"]["rows"]}
    for row in rows:
        if row["optimal"] or row["cutoff"] == 1:
            continue
        c = row["cutoff"]
        suffix = "+SC" if row["second_chance_override"] else "noSC"
        simulation = lookup["Objective_Gain_Strategy" if row["one_step"]
                            else f"stop@{c} (draw<={c - 1}) {suffix}"]
        variance = row["second_moment"] - row["avg_score"] ** 2
        row["exact_se_at_saved_n"] = math.sqrt(variance / samples)
        row["saved_avg_score"] = simulation["avg_score"]
        row["saved_se"] = simulation["se"]
        row["saved_mean_z"] = (
            simulation["avg_score"] - row["avg_score"]
        ) / row["exact_se_at_saved_n"]
        row["saved_se_relative_error"] = (
            simulation["se"] / row["exact_se_at_saved_n"] - 1
        )
        for field in ("valid_pct", "flip7_pct"):
            probability = row[field] / 100
            se = 100 * math.sqrt(probability * (1 - probability) / samples)
            row[f"saved_{field}"] = simulation[field]
            row[f"saved_{field}_z"] = (simulation[field] - row[field]) / se
        row["saved_avg_cards"] = simulation["avg_cards"]


def validate_notebook(rows, rounds=100000, seed=20261213):
    """Use the actual notebook simulator, without executing its experiments."""
    notebook = json.loads(DEFAULT_NB.read_text())
    namespace = {"random": random.Random(seed), "math": math}
    sources = ["".join(cell.get("source", [])) for cell in notebook["cells"]
               if cell["cell_type"] == "code"]
    with contextlib.redirect_stdout(io.StringIO()):
        for marker in ("all_cards = number_cards", "def keep_drawing(",
                       "class Cutoff_Strategy("):
            source = next(source for source in sources if marker in source)
            exec(compile(source, str(DEFAULT_NB), "exec"), namespace)
    validation = []
    for row in rows:
        if row["optimal"] or row["cutoff"] not in (26, 32):
            continue
        strategy = namespace["Cutoff_Strategy"](
            row["cutoff"], row["second_chance_override"]
        )
        total = squares = valid = flip = cards = 0
        for _ in range(rounds):
            hand, score, success = namespace["keep_drawing"](strategy, debug=False)
            k = namespace["number_card_amount"](hand)
            total += score
            squares += score * score
            valid += success
            flip += success and k == 7
            cards += k
        mean = total / rounds
        se = math.sqrt((squares / rounds - mean * mean) / rounds)
        exact_se = math.sqrt((row["second_moment"] - row["avg_score"] ** 2) / rounds)
        z = (mean - row["avg_score"]) / se
        assert abs(z) < 5, ("Notebook validation outside 5 SE", row, z)
        validation.append({
            "cutoff": row["cutoff"],
            "second_chance_override": row["second_chance_override"],
            "rounds": rounds, "seed": seed, "avg_score": mean, "se": se,
            "mean_z": z, "mean_z_using_exact_variance": (mean - row["avg_score"]) / exact_se,
            "valid_pct": 100 * valid / rounds,
            "flip7_pct": 100 * flip / rounds, "avg_cards": cards / rounds,
        })
    return validation


def write_table(rows):
    lines = [
        r"\begin{tabular}{rrrrrrr}",
        r"\toprule",
        r"Cutoff & \multicolumn{3}{c}{Plain cutoff} & "
        r"\multicolumn{3}{c}{Protection-aware cutoff} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"& Exact mean & MC mean & $z$ & Exact mean & MC mean & $z$ \\",
        r"\midrule",
    ]
    for c in range(24, 33):
        plain, protected = [row for row in rows if row["cutoff"] == c]
        fields = [str(c)]
        for row in (plain, protected):
            fields += [f'{row["avg_score"]:.5f}', f'{row["saved_avg_score"]:.5f}',
                       f'{row["saved_mean_z"]:+.2f}']
        lines.append(" & ".join(fields) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (HERE / "exact_table.tex").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true",
                        help="check numerical precision and simulate four notebook policies with two seeds")
    args = parser.parse_args()
    rows, precision_difference = calculate(precision_check=args.validate)
    checks = check(rows)
    saved = json.loads((HERE / "fixed_results.json").read_text())
    compare(rows, saved)
    if args.validate:
        checks["double_vs_long_double_max_absolute_difference"] = precision_difference
        checks["notebook_monte_carlo"] = validate_notebook(rows)
        checks["notebook_monte_carlo_repeat"] = validate_notebook(rows, seed=2026121401)
    result = {
        "model": "Exact finite-deck keep_drawing solo rules; inert actions removed",
        "arithmetic": "Finite DP evaluated in IEEE double precision, not sampling",
        "effective_deck_size": 88,
        "state_capacity": 4096 * 64 * 16,
        "input_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in (
                (DEFAULT_NB.name, DEFAULT_NB),
                ("fixed_results.json", HERE / "fixed_results.json"),
            )
        },
        "saved_rounds_per_variant": saved["solo"]["rounds"],
        "checks": checks, "rows": rows,
    }
    (HERE / "exact_results.json").write_text(json.dumps(result, indent=2) + "\n")
    with (HERE / "exact_cutoffs.csv").open("w") as stream:
        table_rows = [r for r in rows if r["cutoff"] > 1]
        writer = csv.DictWriter(stream, fieldnames=list(table_rows[0]))
        writer.writeheader()
        writer.writerows(table_rows)
    write_table(rows)
    for row in rows:
        mode = "optimal" if row["optimal"] else "one-step" if row["one_step"] else (
            "+SC" if row["second_chance_override"] else "plain"
        )
        print(f'{row["cutoff"]:2d} {mode:7s} {row["avg_score"]:.9f} '
              f'valid={row["valid_pct"]:.6f}% states={row["states"]}')


if __name__ == "__main__":
    main()
