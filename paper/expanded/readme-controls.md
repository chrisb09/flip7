# Expanded Control Experiments (`controls.cpp` / `controls.py`)

Self-contained C++17 experiments and reproducible analysis for:
1. **Matched-pool paired comparison** (`N = 3..18`, uniform replacement pool `[400,401,325,227,230,25,26,30,402]`, paired focal `[25,26,227,402]`, same lineup, focal seat, and game seed per lineup).
2. **Controlled 3-player matchups** (4 focal `[25,26,227,402]` vs two identical copies of each opponent `[400,326,402]`, seat-balanced across seats `0,1,2`).
3. **Two-stage 36-player elimination brackets** (policies `[402,25,26,227,230,326]`, 6 copies each, random seats, reshuffled finalists, cluster-by-bracket delta method).

Paths here are relative to `flip7/`. The archived control outputs are in
`paper/expanded/data/controls/`. See the [paper README](../README.md) for
the exact build commands used for the paper.

- `exhausted` is `true` for any game affected by one of the three early-ending
  conventions in the paper README. Ordinary reshuffles are excluded.
- Policy codes: number-only `+SC` = `c`, number plain = `100+c`, full `+SC` = `200+c`, full plain = `300+c`, always draw = `400`, coin flip = `401`, one-step gain = `402`.

Labels used in CSV/TeX/PDF:

| Code | Label |
|------|-------|
| `25` | Number-only 25 +SC |
| `26` | Number-only 26 +SC |
| `30` | Number-only 30 +SC |
| `227` | Full 27 +SC |
| `230` | Full 30 +SC |
| `325` | Full 25 plain |
| `326` | Full 26 plain |
| `400` | Always draw |
| `401` | Coin flip |
| `402` | One-step gain |

## Build

```bash
g++ -std=c++17 -O3 -Wall -Wextra -Wpedantic -pthread \
    paper/expanded/controls.cpp -o paper/expanded/controls
```

## CLI (`controls`)

```text
--experiment EXP     all | paired | matchups | bracket  (default: all)
--paired-lineups N   lineups per table size N           (default: 100000)
--n-min N            minimum paired table size (>=3)    (default: 3)
--n-max N            maximum paired table size (<=18)   (default: 18)
--matchup-games N    games per 3-player cell (% 3 == 0) (default: 99999)
--brackets N         36-player brackets                 (default: 100000)
--seed S             uint64 base seed                   (default: 20261227)
--chunk-size C       fixed deterministic chunk size     (default: 1000)
--threads T          worker threads, 0=auto             (default: 0)
--out-dir DIR        CSV output directory               (default: paper/expanded/controls_out)
--help               show help
```

### How to run

**Tiny smoke test** (example, writes to `/tmp/opencode/controls_smoke`):

```bash
./paper/expanded/controls \
    --paired-lineups 120 --matchup-games 120 --brackets 120 \
    --threads 2 --out-dir /tmp/opencode/controls_smoke

python3 paper/expanded/controls.py \
    --data-dir /tmp/opencode/controls_smoke \
    --out-dir /tmp/opencode/controls_smoke
```

**Full production run** (do not confuse with smoke output; adjust `--threads` as desired):

```bash
./paper/expanded/controls \
    --experiment all \
    --paired-lineups 100000 --n-min 3 --n-max 18 \
    --matchup-games 99999 \
    --brackets 100000 \
    --seed 20261227 --chunk-size 1000 --threads 0 \
    --out-dir paper/expanded/controls_out

python3 paper/expanded/controls.py \
    --data-dir paper/expanded/controls_out \
    --out-dir paper/expanded/controls_out
```

## Determinism and seeding

- Assignment RNG (`std::mt19937_64` per fixed-size chunk) is strictly separated from game seeds.
- Every `(is_assign, exp_id, sub_id, stage_id, item_idx)` maps injectively into a 49-bit integer XORed with `base_seed` and passed through bijective `splitmix64`.
- Distinct lineups, matchup games, and bracket games (Stage 1 tables `0..5` and Final `6`) have mathematically unique 64-bit seeds.
- Inside a single paired lineup `(N, lineup_idx)`, all 4 focal policies intentionally share the exact same `game_seed`, lineup, and focal seat.
- Chunks accumulate sufficient statistics via Chan's parallel covariance merge and are merged in chunk-index order. Thread count affects metadata; statistical results are reproducible for a fixed build, chunk size and seed.
- Matchup games are chunked on triples so each triple places the focal policy in seats `{0, 1, 2}` once via Fisher-Yates shuffle on the assignment RNG, guaranteeing exact `games/3` balance per seat.

## Output files and columns

All files are written into `--out-dir` (default `paper/expanded/controls_out/`).

### CSVs emitted by `controls.cpp`

1. **`controls_paired.csv`** — per `(size, focal_code)` for `N = n_min..n_max`
   - `size`, `focal_code`, `policy`, `lineups`, `wins`, `ge200_count`, `loss_ge200_count`, `exhausted_count`
   - `win_pct`, `win_se_pp`, `ge200_pct`, `ge200_se_pp`, `loss_ge200_pct`, `loss_ge200_se_pp`
   - `cond_win_ge200_pct`, `cond_win_ge200_se_pp` (ratio delta-method SE)
   - `mean_score`, `score_se`, `exhausted_pct`, `exhausted_se_pp`, `winner_lt_200`

2. **`controls_paired_contrasts.csv`** — per `(size, contrast)` for all 6 pairs (`26_vs_25`, `26_vs_227`, `26_vs_402`, `25_vs_227`, `25_vs_402`, `227_vs_402`; difference is `policy_a - policy_b`)
   - `size`, `contrast`, `policy_a_code`, `policy_b_code`, `policy_a`, `policy_b`, `lineups`
   - `win_diff_pp`, `win_diff_se_pp`, `win_diff_ci_low`, `win_diff_ci_high`
   - `score_diff`, `score_diff_se`, `score_diff_ci_low`, `score_diff_ci_high`
   - `ge200_diff_pp`, `ge200_diff_se_pp`, `ge200_diff_ci_low`, `ge200_diff_ci_high`
   - `loss_ge200_diff_pp`, `loss_ge200_diff_se_pp`, `loss_ge200_diff_ci_low`, `loss_ge200_diff_ci_high`
   - `cond_win_diff_pp`, `cond_win_diff_se_pp`, `cond_win_diff_ci_low`, `cond_win_diff_ci_high` (paired ratio delta-method SE)

3. **`controls_paired_summary.csv`** — same columns as `controls_paired.csv`, with `size_group` in `{3-8, 9-18, <n_min>-<n_max>}` (exact pooled variance and delta-method SEs).

4. **`controls_paired_summary_contrasts.csv`** — same columns as `controls_paired_contrasts.csv`, with `size_group` in `{3-8, 9-18, <n_min>-<n_max>}` (exact pooled paired SEs and 95% CIs).

5. **`controls_paired_exhaustion.csv`** — per `size` (`n_min..n_max`, plus `3-8`, `9-18`, `<n_min>-<n_max>`)
   - `size`, `lineups`, `games` (`4 * lineups`), `exhausted_games`, `exhausted_pct`, `exhausted_se_pp` (lineup-clustered SE across the 4 paired focal replays)
   - `any_exhausted_lineups`, `any_exhausted_lineup_pct`
   - `exhausted_pct_25`, `exhausted_pct_26`, `exhausted_pct_227`, `exhausted_pct_402`

6. **`controls_matchups.csv`** — 12 cells (4 focal × 3 opponents)
   - `focal_code`, `focal_policy`, `opponent_code`, `opponent_policy`, `games`
   - `focal_win_pct`, `focal_win_se_pp`, `copy_win_pct`
   - `delta_win_pp`, `delta_win_se_pp`, `delta_win_ci_low`, `delta_win_ci_high` (game-level paired `focal - avg(two copies)`)
   - `focal_score`, `copy_score`, `delta_score`, `delta_score_se`, `delta_score_ci_low`, `delta_score_ci_high`
   - `focal_ge200_pct`, `focal_loss_ge200_pct`, `cond_win_ge200_pct`, `cond_win_ge200_se_pp`
   - `seat0_games`, `seat1_games`, `seat2_games`, `seat0_win_pct`, `seat1_win_pct`, `seat2_win_pct`
   - `exhausted_games`, `exhausted_pct`, `winner_lt_200`

7. **`controls_bracket.csv`** — 6 policies sorted by `title_pct` descending (cluster unit = 36-player bracket, matching `paper/bracket.py`)
   - `policy_code`, `policy`, `brackets`, `entrants`, `advance_count`, `title_count`
   - `advance_pct`, `advance_se_pp`, `cond_win_pct`, `cond_win_se_pp`
   - `title_pct`, `title_se_pp`, `naive_sq_pct`, `title_share_pct`, `title_share_se_pp`
   - `selection_gap_pp`, `selection_gap_se_pp` (cluster delta-method SE)
   - `mean_final_copies_if_present`, `final_copies_0`..`final_copies_6`

8. **`controls_bracket_meta.csv`** — single summary row:
   - `brackets`, `total_games`, `stage1_games`, `final_games`
   - `stage1_exhausted_games`, `stage1_exhausted_pct`, `final_exhausted_games`, `final_exhausted_pct`
   - `any_exhausted_brackets`, `any_exhausted_pct`, `mean_champion_score`, `winner_lt_200`
   - `seed`, `chunk_size`, `threads`, `elapsed_s`

9. **`controls_meta.csv`** — run provenance:
   - `experiment`, `seed`, `chunk_size`, `threads`, `paired_lineups`, `n_min`, `n_max`, `matchup_games`, `brackets`, `pool_codes`, `focal_codes`, `opponent_codes`, `bracket_codes`, `elapsed_s`

### LaTeX row snippets and figure emitted by `controls.py`

All `.tex` files contain bare table rows (`col1 & col2 & ... \\`) suitable for `\input{}` inside a `tabular`:

- `controls_paired_rows.tex`: `Window & Policy & Mean points & Reach>=200 (%) & Win (%) & Loss>=200 (%) & Win|>=200 (%)`
- `controls_paired_contrast_rows.tex`: `Window & Contrast & dWin (pp, 95% CI) & dScore (95% CI) & d(Win|>=200) (pp, 95% CI)`
- `controls_matchups_rows.tex`: `Focal & Opponent & Focal win (%) & Copy win (%) & Delta (pp)`
- `controls_bracket_rows.tex`: `Policy & Advance (%) & Final|adv. (%) & Title (%) & Share (%)`
- `controls_comparison.pdf`: single 4-panel figure:
  - **A**: Paired win-rate difference vs Number-only 25 +SC (pp, 95% CI) across `N = 3..18` (dashed divider between `3–8` and `9–18`).
  - **B**: Games affected by the early-ending conventions (%) by table size `N = 3..18` (per game with lineup-clustered 95% CI, plus any-of-4-focal-games line).
  - **C**: Controlled 3-player delta win rate (focal minus copy average, pp, 95% CI).
  - **D**: 36-player bracket observed title rate (%) vs naive $\text{Adv}^2$ (%) with 95% cluster CIs.
