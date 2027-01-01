# When to Stop in Flip 7

[Online edition](https://paper.christian-f-brinkmann.de/flip7/) ·
[Paper (PDF)](flip7.pdf) · [Offline web edition](site/index.html) ·
[Multiplayer data](expanded/data/) · [Results and figures](expanded/results/)

The paper covers 993,183,385 multiplayer games and an exact
[94-card solo model](solo/). Run the commands below from `flip7/paper/`.

## Read or rebuild

Open `site/index.html` directly or copy the entire `site/` directory to a
static host. The site uses system fonts, local figures and local copies of
the paper and flyer PDFs.
Use `\IEEEauthorblockN` for each name and `\IEEEauthorblockA` for the
optional city and country. The website
builder rejects author email addresses before compiling the PDF.
To rebuild both from the supplied tables and
figures, edit `flip7.tex`, `references.tex` or `web/`, then run:

```sh
python3 website.py
```

This requires TeX Live with `IEEEtran`, pdfLaTeX, `latexmk`, Pandoc 3
(tested with 3.1.8), Poppler's `pdftocairo` and Python's `beautifulsoup4`.
The builder checks the sections, equations, figures, table rows, and internal
references. `web/base.css` and `web/theme.js` also style the paper index.
For PDF alone: `latexmk -pdf -interaction=nonstopmode -halt-on-error flip7.tex`.

### German strategy flyer

[Noch eine Karte?](flip7-flyer-de.pdf) is a two-page A4 handout for players.
The website build copies the checked-in PDF. To edit the flyer, update
[`flyer.py`](flyer.py) and run `python3 flyer.py` before `python3 website.py`.
The flyer generator needs Python's `reportlab` and `qrcode`, Fontconfig
(`fc-match`), and the Space Grotesk and Lato TrueType fonts. It reads the
multiplayer rules and strategy comparison from `expanded/results/`.
The solo text and two example hands use `solo/results.csv` and
`solo/hands.csv`; update the rounded labels in `flyer.py` if those change.

## Full-deck solo results

See [solo/README.md](solo/README.md) to recompute the exact values, run
the card-by-card check and compare numerical precision. To verify the
supplied data and regenerate the current table, figures, flyer and site:

```sh
python3 solo/verify.py
python3 bonus.py
python3 weights.py
python3 flyer.py
python3 website.py
```

## Analyze the supplied simulations

Tested with Python 3.12.3, NumPy 1.26.4, pandas 2.2.3, Matplotlib 3.10.0 and
GCC 13.3.0 on an Intel Core i5-8250U. The production builds keep assertions
enabled. Run these commands to regenerate the multiplayer figures, tables and
estimates without simulating games:

```sh
cd expanded
sha256sum --check SHA256SUMS
cd ..
python3 expanded/analyze.py
python3 expanded/controls.py --out-dir expanded/results
python3 website.py
```

`analyze.py` checks the simulation source hashes, sample sizes, complete
block grid, one winner per game, seat and round totals, and affected-game
counts. The two sweeps use independent uniform draws with replacement at
every seat. For each size `N = 3,...,18`:

| Experiment | Policies | Games per size | Base seed | Total games |
|---|---|---:|---:|---:|
| `numbers` | number-only +SC, 15–40 | `ceil(260000000/N)` | 20261227001 | 518,728,105 |
| `families` | both score bases × plain/+SC × 15–40 | `ceil(234000000/N)` | 20261237001 | 466,855,292 |
| Matched | four candidates on 100,000 common lineups | 400,000 | 20261227 | 6,400,000 |

The 12 three-player pairings use 99,999 games each and seed 20261227 with
separate stream identifiers. Matched games
share the focal seat, opponents, and starting random streams; subsequent
deals and action choices can diverge. See the [control experiment notes](expanded/readme-controls.md)
for policy codes, seed assignment and output schemas. The archived controls
also include 100,000 tournaments (700,000 games). The bracket data and
four-panel comparison plot are supplementary and excluded from the paper.

### Cutoffs by table size

A focal player using a rule `c(N)` keeps one number-only +SC cutoff for the
entire game. For each starting player count `N` (including the focal player),
look up the row for `c(N)` and average the 16 size-specific rates equally.
This needs no further simulation. It keeps the original opponent distribution;
it cannot estimate what happens if every player adopts the rule.

`expanded/analyze.py` uses blocks 0–99 of `numbers` to select the fixed,
two-range and per-size cutoffs. It fits an unweighted least-squares line to
the 16 selected cutoffs, rounding predicted cutoffs to the nearest integer.
It also maximizes the mean win rate directly over
`min(m, a + floor(N/d))` with `a=20..28`, `d=1..6`, `m=25..40` (first
maximum in that order). The selected rule is `min(29, 24 + floor(N/2))`.
The comparison includes `22+N` and `24+floor(N/3)`. These candidate forms
were explored after inspecting the full-sample trend.

For both sweeps the same frozen rules are evaluated on blocks 100–199,
using only number-only +SC focal seats. `*_rules_by_size.csv` reports the
chosen cutoffs, player-round bust and seven rates, final scores, reach and
win rates. `*_rules.csv` gives equal-size means and win gaps versus the
fixed rule and the capped rule, with block-based intervals. The four-family
sweep changes the opponent mix. The matched nine-policy experiment lacks
the full set of focal cutoffs needed for this comparison.

### Data and estimates

- `expanded/data/{numbers,families}.csv.gz`: integer totals by player count,
  block (0–199) and policy. Code `c` denotes number-only +SC, `100+c`
  number-only plain, `200+c` full-score +SC, and `300+c` full-score plain.
  `appearances` counts seats, including multiple seats at one table. `wins`,
  `points` and `reach` count wins, sum final scores and count final scores
  of at least 200. `rounds` counts player-rounds, including those with no
  draw (`skipped`). `sevens` and `busts` use that denominator.
  `affected` and `affected_wins` are appearances and wins in games with
  at least one early ending under the conventions below.
- `*_diagnostics.csv` counts games, rounds, refills, tied leads at or above
  200 and early endings by size and block. `exhausted` counts affected
  games; `dry_rounds` includes all three early-ending categories.
  Subtract `inert_rounds` and `capped_rounds` to count empty-pile events.
  `.json` records seeds, compiler, sources, sample size and elapsed
  simulation time including output, excluding compilation and compression.
- `expanded/results/*_cells.csv` gives estimates at each size;
  `*_means.csv` weights sizes equally in each range. `se` is the Monte
  Carlo SE of the win rate in percentage points (pp). `clean` excludes
  affected games; `affected` is the percentage of appearances affected.
  `*_sizes.csv` gives the diagnostics by size. `*_contrasts.csv` reports
  percentage-point differences and pointwise normal 95% intervals.
  Family indices 0–3 follow the policy-code order above.
- For sweep win rates the estimator is total wins divided by total
  appearances. Its linearized residual for a block is
  `(block wins − rate × block appearances) / total appearances`. Sum squared
  residuals over `B` blocks and multiply by `B/(B−1)` for the variance.
  Subtract the two policies' residuals before squaring for a contrast.
  Combine independent size variances with squared weights. Full-sample
  maxima are descriptive. Rows labeled `test` use blocks 0–99 for selection
  and 100–199 for evaluation. Each range gets its own fixed cutoff; the
  size-specific rule selects one cutoff for each size. Ties favor the
  smaller cutoff. The intervals condition on these selections.
- For controls, uncertainty uses matched lineup differences or game-level
  differences against the average of two opponents. The matched summary pools equal numbers of
  lineups per size. `cond_win_ge200_pct` is the ratio of wins to finishes
  at or above 200 across the indicated sizes. All intervals concern
  simulation error under these rules and opponent distributions.

## Reproduce the simulations

Use a fresh output directory to preserve the published files. The commands
below also run the rules tests and cross-language replay checks.

```sh
python3 -m unittest discover -s . -p 'test_interleaved.py'
python3 expanded/parity.py
work=$(mktemp -d)
python3 expanded/run.py --out "$work/data" --threads 8
g++ -std=c++17 -O3 -march=native -Wall -Wextra -pthread expanded/controls.cpp -o "$work/controls"
"$work/controls" --threads 3 --out-dir "$work/data/controls"
python3 expanded/analyze.py --data "$work/data" --out "$work/results"
python3 expanded/controls.py --data-dir "$work/data/controls" --out-dir "$work/results"
```

The simulation drivers use C++17 and the same `expanded/game.hpp`. Each
sweep block uses `base + 200*N + block` as the assignment seed; XOR with
`0x7920b261c45d883f` gives the deck seed. The engine uses xoshiro256++ with
SplitMix64 initialization, bounded draws with rejection, and lazy
Fisher–Yates sampling without replacement. Coin decisions use a separate
stream. Block assignment to threads does not change results. The controls
use a fixed chunk size of 1,000; changing it can change seating. Metadata
contains runtime-dependent fields.

The recorded sweep times were 1,660.49 seconds for `numbers` and 1,422.02
seconds for `families` (51.4 minutes combined). The controls took 171.70
seconds and ran concurrently with the first sweep. These timings depend
on system load. `expanded/SHA256SUMS` covers the simulation sources,
archived raw data and run metadata.

For a quick pipeline test, use separate scratch paths:

```sh
work=$(mktemp -d)
g++ -std=c++17 -O3 -pthread expanded/sweep.cpp -o "$work/sweep"
"$work/sweep" 1 260000 112211 2 "$work/numbers"
"$work/sweep" 4 260000 221122 2 "$work/families"
python3 expanded/analyze.py --pilot --data "$work" --out "$work/results"
```

### Rules and edge cases

We use the publisher's [edition 3.1 rulebook][rules] and [FAQ][faq].
Seat zero opens, then the starting seat rotates each round. The undealt
deck carries over. Only discards can be reshuffled mid-round. Cards in front
of busted players remain unavailable. A spent Second Chance (SC) and the
duplicate it cancels enter the discard pile immediately. Forced Freeze and
Flip Three cards resolve in order after the sequence, provided the drawer
has not busted and the round continues. At a tied lead of at least 200
everyone continues.

Freeze and Flip Three target the active opponent with the highest modified
hand score, otherwise self. Spare SC goes to the lowest-scoring active
unprotected opponent, otherwise to discards. Target ties favor the lower
seat index. Coin flip chooses uniformly among eligible recipients. No
policy uses cumulative scores. One-step gain estimates only the immediate
score change from the next card, using a fresh deck less one's hand.
The engine resolves every action, including nested Flip Threes.

Above 18 players the publisher recommends another deck. Even at smaller
tables a requested draw can leave no legal card or produce a cycle. We
end the round, cancel pending actions and bank surviving hands if:

1. Both piles are empty at a requested draw.
2. A refill contains only SC and all active players already hold SC.
3. The next draw would exceed 512 draws across the whole round. A shared
   duplicate and SC can circulate repeatedly even with a nonempty pile.

These are study conventions. Ordinary refills do not count as interventions.
Removing affected games is a sensitivity check; it changes the population
of games. The 500-round game guard aborts on failure and never assigns a
winner. `expanded/parity.py` subclasses the independent `interleaved.py`
reference for the three conventions and passes recorded shuffles and
choices to C++. It checks mechanics on 2,500 complete games, including 100
18-seat Always draw stress cases. The replay bypasses the production RNG.

## Historical comparison: 88 effective cards

The notebook comparison drops Freeze and Flip Three. The following
commands regenerate historical results in a scratch copy of `paper/`:

```sh
python3 exact.py --validate
python3 hands.py --workers 2
python3 sevens.py
python3 n15_40_figs.py
```

`exact.py` and `hands.py` run C++17. `sevens.py` independently averages over
modifier placement. Compare `hands_cutoffs.csv` and `sevens.csv` on cutoff
and +SC status for the number-only rules. `exact_results.json` includes
two sets of 100,000-round full-score checks with seeds 20261213 and
2026121401. The last command builds the historical `solo_compact_rows.tex`
and older multiplayer exhibits. The paper now reads `solo/rows.tex`.

The exploratory notebook `../flip7.ipynb`, its source-only snapshot
`reference_notebook.ipynb`, older multiplayer drivers, and the 3–8-player
`*_interleaved*` results remain separate from the expanded simulations.

[rules]: https://cdn.shopify.com/s/files/1/0611/3958/3198/files/25_FLIP_7_TB_RULES_C_Rev_9_2_25_ND.pdf
[faq]: https://theop.games/pages/flip-7-faqs
