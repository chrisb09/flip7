# Exact solo play with all 94 cards

One player maximizes the expected final score of a single round with a
fresh deck. Freeze and Flip Three target that player. Each forced triple
resolves numbers, modifiers and Second Chance (SC) as drawn. Resolve its
other actions in draw order after the triple, completing each nested triple
before the next action. Bust and seven end play immediately. An extra SC
is discarded. There are no opponents, cumulative scores or refills.

## Reproduce

From `paper/solo/` with GCC, Python 3 and assertions enabled:

```sh
work=$(mktemp -d)
g++ -std=c++17 -O3 -march=native -ffp-contract=off solve.cpp -o "$work/solve"
g++ -std=c++17 -O3 -march=native check_sim.cpp -o "$work/sim"
"$work/solve" > results.csv
(cd "$work" && ./solve --check && ./sim > simulation.csv)
cp "$work/simulation.csv" .
python3 verify.py
```

The full run writes `hands.csv` in the working directory. Allow a few
minutes and about 200 MiB of RAM. `--check` tests the reduced deck against
the earlier solver, reports the smallest protected draw advantage and writes
the full-deck decision bits to `optimal.bin`. To repeat the precision check
on x86-64 Linux, use the same `work` directory:

```sh
g++ -std=c++17 -O3 -DEXTENDED solve.cpp -o "$work/extended"
mkdir "$work/precise"
(cd "$work/precise" && ../extended --check)
cmp "$work/optimal.bin" "$work/precise/optimal.bin"
```

The recurrence sums all outcomes without sampling. Values use `double`
by default, with differences within 1e-12 points treated as ties (draw).
The validation harness uses the existing multiplayer engine's per-card
methods, with one active seat and seed 20270102. It checks eight fixed
sequences, runs two million continuations per example hand (stderr), then
two million fresh rounds per policy. The DP policy uses the saved decisions;
the other policies use the engine's own rules. Simulation standard errors
measure sampling variation. They cannot resolve the tiny lead of 24 over 23.

## Computation and files

At a decision all three Freezes remain. Enumerate the order of ordinary
cards (numbers, modifiers, SC), Freeze and Flip Three **by category** for
one draw and all its forced draws. Conditional on the schedule, ordinary
cards occur in uniform order. A schedule with `i` resolved triples and no
Freeze consumes `1 + 2*i` ordinary cards. A Freeze can bank after zero to
six ordinary cards. Absorbing bust and seven payoffs handle earlier endings.
This separates the schedule probabilities from the hand recursion.

For ordinary draw operator `P`, banking score `s` and policy value `V_t`
with `t` triples remaining, the 23 cached entries per hand are `P^i V_t`
for `i=0..2*(3-t)` and `P^i s` for `i=0..6`. Each draw reduces the deck.
The solver processes SC counts in reverse order and reuses completed layers.
Secondary metrics follow the decisions selected for points.

- `results.csv`: points for cutoffs 15–40, both score bases, plain and
  `override=1` (keep drawing with SC). Survival and seven probabilities
  are supplied at 22–29 and for all non-cutoff policies. `protected_stop`
  is the unconditional probability of a voluntary stop with SC for plain
  number-only rules in that range. Blank fields are unevaluated.
- `optimal` maximizes points. `force_sc` also requires a draw with SC.
  `legacy` is the multiplayer one-step hand heuristic; `resolved` evaluates
  the entire forced sequence and then banks. Both replay all actual actions.
  `always` never stops voluntarily. Non-cutoff rows use zero in both
  cutoff and override fields.
- `hands.csv`: nonempty number-only prefixes, with no other cards drawn.
  `index` is the zero-based position of the rank mask (bit `v` for rank
  `v`) among ascending 13-bit masks with at most six set bits, including
  the empty mask. Gains compare drawing to banking now, either stopping
  at the next opportunity (`one_turn`) or continuing optimally.
- `simulation.csv`: independent estimates and standard errors. At number-only
  24 +SC, `overrides` counts rounds that used the override at least once.
  The exact conditional bust probability is the difference in survival
  (plain minus +SC) divided by the plain protected-stop probability.
- `rows.tex` and the three figures are generated as described in the
  [paper build instructions](../README.md#full-deck-solo-results).
