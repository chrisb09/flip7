"""Independent solo check for rules that ignore all modifiers when deciding.

Work on the subsequence of numbers and Second Chances. Average over insertions
of the six modifiers and six inert actions analytically at each terminal node.
"""
import csv
import math
from functools import lru_cache
from pathlib import Path

root = Path(__file__).resolve().parent
copies = (1, *range(1, 13))


def evaluate(cutoff, override):
    @lru_cache(None)
    def value(mask, seen, cancelled, protected):
        k = mask.bit_count()
        raw = sum(v for v in range(13) if mask & (1 << v))
        turns = k + seen + cancelled
        if k == 7 or (raw >= cutoff and not (protected and override)):
            # Each omitted physical card precedes the last relevant draw
            # with probability turns/83, irrespective of how that draw arose.
            score = raw + 15*(k == 7) + (raw + 30)*turns/83
            return score, float(k == 7), turns, k, 1.

        duplicates = raw + (mask & 1) - k - cancelled
        total = [0.] * 5

        def add(weight, rewards):
            for i, x in enumerate(rewards):
                total[i] += weight*x

        for v, count in enumerate(copies):
            if not mask & (1 << v):
                add(count, value(mask | (1 << v), seen, cancelled, protected))
        if seen < 3:
            add(3-seen, value(mask, seen+1, cancelled, True))
        if duplicates:
            add(duplicates, value(mask, seen, cancelled+1, False)
                if protected else (0., 0., turns+1, k, 0.))
        return tuple(x/(82-turns) for x in total)

    points, seven, turns, distinct, survive = value(0, 0, 0, False)
    value.cache_clear()
    return points, seven*100, turns*95/83, distinct, survive*100


if __name__ == "__main__":
    # With no SC available, the first seven numbers must all differ.
    coefficients = [1] + [0]*7
    for w in copies:
        for k in range(7, 0, -1):
            coefficients[k] += w*coefficients[k-1]
    print("Always draw, no SC cards:", coefficients[7]/math.comb(79, 7))
    chase = evaluate(100, False)
    assert chase[1] == chase[4]
    print("Always draw:", chase)
    with (root / "sevens.csv").open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["cutoff", "override", "points", "seven_pct", "draws",
                         "distinct", "survival_pct"])
        writer.writerow(["always", 0, *chase])
        for c in range(1, 58):
            a, b = (evaluate(c, flag) for flag in (False, True))
            assert math.isclose(a[4], b[4]) and a[1] <= b[1] <= chase[1]
            assert a[0] <= b[0] and a[2] <= b[2]
            writer.writerow([c, 0, *a])
            writer.writerow([c, 1, *b])
