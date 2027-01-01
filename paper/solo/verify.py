"""Check published full-deck results against the card-by-card simulations."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(name):
    with (ROOT / name).open() as f:
        rows = list(csv.DictReader(f))
    data = {(r["rule"], int(r["cutoff"]), int(r["override"])): r for r in rows}
    assert len(data) == len(rows)
    return data


dp = load("results.csv")
sim = load("simulation.csv")
assert len(dp) == 109 and len(sim) == 23
optimal = dp["optimal", 0, 0]
for row in dp.values():
    assert 0 < float(row["points"]) <= float(optimal["points"])
    if row["survival"]:
        assert 0 <= float(row["seven"]) <= float(row["survival"]) <= 1
        assert 0 <= float(row["protected_stop"] or 0) <= float(row["survival"])
for metric in ("points", "survival", "seven"):
    assert dp["force_sc", 0, 0][metric] == optimal[metric]
    errors = []
    for key, row in sim.items():
        assert int(row["rounds"]) == 2_000_000
        errors.append(abs(float(dp[key][metric]) - float(row[metric])) / float(row[metric + "_se"]))
    print(metric, "max absolute discrepancy in SE:", max(errors))
    assert max(errors) < 5

for rule, sc, best in [("numbers", 1, 24), ("numbers", 0, 25), ("full", 1, 26), ("full", 0, 27)]:
    assert max(range(15, 41), key=lambda c: float(dp[rule, c, sc]["points"])) == best
plain, plus = (dp["numbers", 24, sc] for sc in (0, 1))
used = float(plain["protected_stop"])
risk = (float(plain["survival"]) - float(plus["survival"])) / used
sample = sim["numbers", 24, 1]
assert abs(float(sample["conditional_bust"]) - risk) < 5 * float(sample["conditional_bust_se"])
print("Override frequency and conditional bust probability:", used, risk)

masks = [m for m in range(8192) if m.bit_count() < 7]
with (ROOT / "hands.csv").open() as f:
    hands = {masks[int(row["index"])]: row for row in csv.DictReader(f)}
assert len(hands) == 4095
for ranks, expected in [((1, 11, 12), -0.56), ((7, 8, 9), 0.28)]:
    row = hands[sum(1 << v for v in ranks)]
    assert float(row["one_turn"]) < 0
    assert round(float(row["optimal_draw_gain"]), 2) == expected
