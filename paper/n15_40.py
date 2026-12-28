#!/usr/bin/env python3
"""High-throughput C++17 simulation of number-only +SC cutoffs n15..n40 across 3..8 seats.

All seats at each table are drawn from {n15..n40} using a deterministic
golden-ratio coprime stride over {0..25}^N, recording all N seats per game
for 1,000,000 appearances per (cutoff, players) cell (31,664,287 games total).

Usage:
    python3 paper/n15_40.py --verify          # parity check vs flip7.ipynb on 500 games
    python3 paper/n15_40.py --bench           # compare 4 vs 8 threads on 1,000,000 games
    python3 paper/n15_40.py --threads 8       # full 31,664,287-game run
    python3 paper/n15_40.py --interleaved    # official turn order, distinct outputs
"""

import argparse
import csv
import datetime
import hashlib
import math
import os
import platform
import random
import subprocess
import tempfile
import time
from pathlib import Path

import reproduce

HERE = Path(__file__).resolve().parent
SEED = 2026121399
MIN_CUTOFF = 15
MAX_CUTOFF = 40
N_STRATS = MAX_CUTOFF - MIN_CUTOFF + 1  # 26

# Games per table size N = ceil(26_000_000 / N) -> 31,664,287 total games.
# M_N is near ((sqrt(5)-1)/2) * 26^N and coprime to 26 (hence coprime to 26^N).
SCHEDULE = (
    (3, 8_666_667, 10_863),
    (4, 6_500_000, 282_427),
    (5, 5_200_000, 7_343_095),
    (6, 4_333_334, 190_920_449),
    (7, 3_714_286, 4_963_931_681),
    (8, 3_250_000, 129_062_223_679),
)

CPP_SOURCE = r"""
#include <algorithm>
#include <array>
#include <chrono>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int MIN_CUTOFF = 15;
constexpr int MAX_CUTOFF = 40;
constexpr int N_STRATS = 26;
constexpr int MAX_PLAYERS = 8;
constexpr int MAX_SIM_PLAYERS = 12;
constexpr int DECK_SIZE = 94;

constexpr uint32_t NUM_MASK = 0x1FFFu;   // bits 0..12: number cards 0..12
constexpr uint32_t BONUS_MASK = 0x3Fu;   // bits 13..18: +2,+4,+6,+8,+10,x2
constexpr uint32_t X2_BIT = 1u << 18;
constexpr uint32_t SC_BIT = 1u << 19;

constexpr uint8_t CARD_SC = 19;
constexpr uint8_t CARD_FREEZE = 20;
constexpr uint8_t CARD_FLIP3 = 21;

struct Tables {
    uint8_t num_count[8192]{};
    uint8_t num_sum[8192]{};
    uint8_t bonus_add[32]{};
    uint8_t base_deck[DECK_SIZE]{};
    uint8_t base_counts[20]{};

    constexpr Tables() {
        for (int m = 0; m < 8192; ++m) {
            uint8_t cnt = 0;
            uint8_t sm = 0;
            for (int v = 0; v <= 12; ++v) {
                if (m & (1 << v)) {
                    ++cnt;
                    sm += static_cast<uint8_t>(v);
                }
            }
            num_count[m] = cnt;
            num_sum[m] = sm;
        }
        for (int b = 0; b < 32; ++b) {
            uint8_t add = 0;
            for (int i = 0; i < 5; ++i) {
                if (b & (1 << i)) add += static_cast<uint8_t>(2 * (i + 1));
            }
            bonus_add[b] = add;
        }
        int idx = 0;
        for (int v = 1; v <= 12; ++v) {
            base_counts[v] = static_cast<uint8_t>(v);
            for (int k = 0; k < v; ++k) base_deck[idx++] = static_cast<uint8_t>(v);
        }
        base_deck[idx++] = 0;
        base_counts[0] = 1;
        for (int k = 0; k < 3; ++k) base_deck[idx++] = CARD_FREEZE;
        for (int k = 0; k < 3; ++k) base_deck[idx++] = CARD_SC;
        base_counts[CARD_SC] = 3;
        for (int k = 0; k < 3; ++k) base_deck[idx++] = CARD_FLIP3;
        for (int b = 13; b <= 18; ++b) {
            base_deck[idx++] = static_cast<uint8_t>(b);
            base_counts[b] = 1;
        }
    }
};

constexpr Tables TBL{};

inline int full_score(uint32_t mask) noexcept {
    int s = TBL.num_sum[mask & NUM_MASK];
    if (mask & X2_BIT) s <<= 1;
    s += TBL.bonus_add[(mask >> 13) & 31u];
    return s;
}

inline uint64_t splitmix64(uint64_t &state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

struct Xoshiro256pp {
    uint64_t s[4]{};

    explicit Xoshiro256pp(uint64_t seed) noexcept {
        uint64_t st = seed;
        for (int i = 0; i < 4; ++i) s[i] = splitmix64(st);
    }

    static inline uint64_t rotl(uint64_t x, int k) noexcept {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next_u64() noexcept {
        const uint64_t res = rotl(s[0] + s[3], 23) + s[0];
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return res;
    }

    inline uint32_t bounded(uint32_t range) noexcept {
        uint64_t m = uint64_t(uint32_t(next_u64() >> 32)) * range;
        uint32_t l = uint32_t(m);
        if (l < range) {
            uint32_t t = -range % range;
            while (l < t) {
                m = uint64_t(uint32_t(next_u64() >> 32)) * range;
                l = uint32_t(m);
            }
        }
        return uint32_t(m >> 32);
    }

    inline void shuffle_deck(uint8_t *deck, int len) noexcept {
        for (int i = len - 1; i > 0; --i) {
            uint32_t j = bounded(static_cast<uint32_t>(i + 1));
            uint8_t tmp = deck[i];
            deck[i] = deck[j];
            deck[j] = tmp;
        }
    }
};

struct PlayerState {
    uint32_t hand_mask;
    uint8_t cutoff;
    uint8_t pending_flip3;
    bool round_done;
    bool busted;
    bool frozen;
    bool had_turn;
};

struct alignas(64) CellStats {
    uint64_t games_appeared = 0;
    uint64_t wins_shared = 0;
    uint64_t wins_solo = 0;
    uint64_t wins_tied = 0;
    double win_share_sum = 0.0;
    uint64_t score_sum = 0;
    uint64_t score_sumsq = 0;
    uint64_t rounds_sum = 0;
    uint64_t rounds_sumsq = 0;
    uint64_t ge200_count = 0;
    uint64_t loss_ge200_count = 0;
    uint64_t player_rounds = 0;
    uint64_t busts = 0;
    uint64_t sevens = 0;
    uint64_t draws_sum = 0;
    uint64_t no_turn_count = 0;

    void add(const CellStats &o) noexcept {
        games_appeared += o.games_appeared;
        wins_shared += o.wins_shared;
        wins_solo += o.wins_solo;
        wins_tied += o.wins_tied;
        win_share_sum += o.win_share_sum;
        score_sum += o.score_sum;
        score_sumsq += o.score_sumsq;
        rounds_sum += o.rounds_sum;
        rounds_sumsq += o.rounds_sumsq;
        ge200_count += o.ge200_count;
        loss_ge200_count += o.loss_ge200_count;
        player_rounds += o.player_rounds;
        busts += o.busts;
        sevens += o.sevens;
        draws_sum += o.draws_sum;
        no_turn_count += o.no_turn_count;
    }
};

struct alignas(64) SeatStats {
    uint64_t games_appeared = 0;
    uint64_t wins_shared = 0;
    double win_share_sum = 0.0;
    uint64_t score_sum = 0;
    uint64_t score_sumsq = 0;
    uint64_t ge200_count = 0;
    uint64_t loss_ge200_count = 0;

    void add(const SeatStats &o) noexcept {
        games_appeared += o.games_appeared;
        wins_shared += o.wins_shared;
        win_share_sum += o.win_share_sum;
        score_sum += o.score_sum;
        score_sumsq += o.score_sumsq;
        ge200_count += o.ge200_count;
        loss_ge200_count += o.loss_ge200_count;
    }
};

struct ThreadAcc {
    std::array<std::array<CellStats, N_STRATS>, 6> cells{};
    std::array<std::array<std::array<SeatStats, MAX_PLAYERS>, N_STRATS>, 6> seats{};
    // Whole-game sums: A_c appearances, W_c fractional winner units.
    struct Joint {
        double aa[N_STRATS][N_STRATS]{};
        double aw[N_STRATS][N_STRATS]{};
        double ww[N_STRATS][N_STRATS]{};
    };
    std::array<Joint, 6> joint{};
};

inline void draw_and_resolve(uint8_t card, int pid, PlayerState *players, int n_players) noexcept {
    PlayerState &pl = players[pid];
    if (card <= 12) {
        uint32_t bit = 1u << card;
        if (pl.hand_mask & bit) {
            if (pl.hand_mask & SC_BIT) {
                pl.hand_mask &= ~SC_BIT;
            } else {
                pl.busted = true;
                pl.round_done = true;
            }
        } else {
            pl.hand_mask |= bit;
        }
    } else if (card <= 18) {
        pl.hand_mask |= (1u << card);
    } else if (card == CARD_SC) {
        if (!(pl.hand_mask & SC_BIT)) {
            pl.hand_mask |= SC_BIT;
        } else {
            int best_q = -1;
            int best_val = 1000000;
            for (int q = 0; q < n_players; ++q) {
                if (q == pid || players[q].round_done || (players[q].hand_mask & SC_BIT)) continue;
                int v = full_score(players[q].hand_mask);
                if (v < best_val) {
                    best_val = v;
                    best_q = q;
                }
            }
            if (best_q >= 0) {
                players[best_q].hand_mask |= SC_BIT;
            }
        }
    } else if (card == CARD_FREEZE) {
        int best_q = -1;
        int best_val = -1000000;
        for (int q = 0; q < n_players; ++q) {
            if (q == pid || players[q].round_done) continue;
            int v = full_score(players[q].hand_mask);
            if (v > best_val) {
                best_val = v;
                best_q = q;
            }
        }
        if (best_q >= 0) {
            players[best_q].frozen = true;
            players[best_q].round_done = true;
        } else {
            pl.frozen = true;
            pl.round_done = true;
        }
    } else { // CARD_FLIP3
        int best_q = -1;
        int best_val = -1000000;
        for (int q = 0; q < n_players; ++q) {
            if (q == pid || players[q].round_done) continue;
            int v = full_score(players[q].hand_mask);
            if (v > best_val) {
                best_val = v;
                best_q = q;
            }
        }
        if (best_q >= 0) {
            players[best_q].pending_flip3 += 3;
        } else {
            pl.pending_flip3 += 3;
        }
    }
}

struct DeckSource {
    virtual ~DeckSource() = default;
    virtual int initial_deck(uint8_t *deck) = 0;
    virtual int refill_deck(uint8_t *deck, const PlayerState *players, int n_players) = 0;
};

struct RandomDeckSource final : DeckSource {
    Xoshiro256pp &rng;
    explicit RandomDeckSource(Xoshiro256pp &r) noexcept : rng(r) {}

    int initial_deck(uint8_t *deck) override {
        std::memcpy(deck, TBL.base_deck, DECK_SIZE);
        rng.shuffle_deck(deck, DECK_SIZE);
        return DECK_SIZE;
    }

    int refill_deck(uint8_t *deck, const PlayerState *players, int n_players) override {
        uint8_t used[20]{};
        for (int p = 0; p < n_players; ++p) {
            uint32_t m = players[p].hand_mask;
            while (m) {
                int bit = __builtin_ctz(m);
                ++used[bit];
                m &= (m - 1);
            }
        }
        int len = 0;
        for (int v = 1; v <= 12; ++v) {
            int rem = TBL.base_counts[v] - used[v];
            for (int k = 0; k < rem; ++k) deck[len++] = static_cast<uint8_t>(v);
        }
        if (used[0] == 0) deck[len++] = 0;
        for (int k = 0; k < 3; ++k) deck[len++] = CARD_FREEZE;
        int rem_sc = 3 - used[CARD_SC];
        for (int k = 0; k < rem_sc; ++k) deck[len++] = CARD_SC;
        for (int k = 0; k < 3; ++k) deck[len++] = CARD_FLIP3;
        for (int b = 13; b <= 18; ++b) {
            if (used[b] == 0) deck[len++] = static_cast<uint8_t>(b);
        }
        if (len > 1) rng.shuffle_deck(deck, len);
        return len;
    }
};

struct ReplayDeckSource final : DeckSource {
    const std::vector<std::vector<uint8_t>> &decks;
    size_t &cursor;
    ReplayDeckSource(const std::vector<std::vector<uint8_t>> &d, size_t &c) : decks(d), cursor(c) {}

    int initial_deck(uint8_t *deck) override {
        const auto &src = decks.at(cursor++);
        std::memcpy(deck, src.data(), src.size());
        return static_cast<int>(src.size());
    }

    int refill_deck(uint8_t *deck, const PlayerState *, int) override {
        const auto &src = decks.at(cursor++);
        std::memcpy(deck, src.data(), src.size());
        return static_cast<int>(src.size());
    }
};

inline void simulate_round(
    const uint8_t *cutoffs,
    int n_players,
    DeckSource &src,
    int *out_scores,
    uint64_t *out_draws,
    bool *out_bust,
    bool *out_seven,
    bool *out_had_turn
) {
    assert(n_players >= 1 && n_players <= MAX_SIM_PLAYERS);
    uint8_t deck[DECK_SIZE];
    int deck_len = src.initial_deck(deck);

    PlayerState players[MAX_SIM_PLAYERS];
    for (int i = 0; i < n_players; ++i) {
        players[i] = PlayerState{0u, cutoffs[i], 0, false, false, false, false};
        out_draws[i] = 0;
        out_bust[i] = false;
        out_seven[i] = false;
        out_had_turn[i] = false;
    }

    int flip7_pid = -1;
    int turns_without_progress = 0;
    const int max_turns_without_progress = n_players * 10;
    int deck_refills = 0;
    constexpr int max_deck_refills = 5;

    while (true) {
        bool all_done = true;
        for (int i = 0; i < n_players; ++i) {
            if (!players[i].round_done) {
                all_done = false;
                break;
            }
        }
        if (all_done) break;

        bool any_action_this_turn = false;
        if (deck_len == 0) {
            if (deck_refills >= max_deck_refills) {
                for (int i = 0; i < n_players; ++i) players[i].round_done = true;
                break;
            }
            ++deck_refills;
            deck_len = src.refill_deck(deck, players, n_players);
            if (deck_len == 0) {
                for (int i = 0; i < n_players; ++i) players[i].round_done = true;
                break;
            }
        }

        for (int pid = 0; pid < n_players; ++pid) {
            PlayerState &pl = players[pid];
            if (pl.round_done) continue;
            if (pl.frozen) {
                pl.round_done = true;
                continue;
            }
            pl.had_turn = true;

            int n_forced = pl.pending_flip3;
            pl.pending_flip3 = 0;
            for (int f = 0; f < n_forced; ++f) {
                if (pl.round_done || deck_len == 0) break;
                uint8_t card = deck[--deck_len];
                ++out_draws[pid];
                draw_and_resolve(card, pid, players, n_players);
                any_action_this_turn = true;
                if (TBL.num_count[pl.hand_mask & NUM_MASK] == 7) {
                    flip7_pid = pid;
                    for (int q = 0; q < n_players; ++q) players[q].round_done = true;
                    break;
                }
            }

            while (!pl.round_done && deck_len > 0) {
                while (pl.pending_flip3 > 0 && !pl.round_done && deck_len > 0) {
                    --pl.pending_flip3;
                    uint8_t card = deck[--deck_len];
                    ++out_draws[pid];
                    draw_and_resolve(card, pid, players, n_players);
                    any_action_this_turn = true;
                    if (TBL.num_count[pl.hand_mask & NUM_MASK] == 7) {
                        flip7_pid = pid;
                        for (int q = 0; q < n_players; ++q) players[q].round_done = true;
                        break;
                    }
                }
                if (pl.round_done || deck_len == 0) break;

                bool want_draw = (pl.hand_mask & SC_BIT) ||
                                 (TBL.num_sum[pl.hand_mask & NUM_MASK] < pl.cutoff);
                if (!want_draw) {
                    pl.round_done = true;
                    break;
                }

                uint8_t card = deck[--deck_len];
                ++out_draws[pid];
                draw_and_resolve(card, pid, players, n_players);
                any_action_this_turn = true;

                if (TBL.num_count[pl.hand_mask & NUM_MASK] == 7) {
                    flip7_pid = pid;
                    for (int q = 0; q < n_players; ++q) players[q].round_done = true;
                    break;
                }
                if (pl.busted) break;
            }
        }

        if (!any_action_this_turn) {
            ++turns_without_progress;
            if (turns_without_progress >= max_turns_without_progress) {
                for (int i = 0; i < n_players; ++i) {
                    if (!players[i].round_done) players[i].round_done = true;
                }
                break;
            }
        } else {
            turns_without_progress = 0;
        }
    }

    for (int i = 0; i < n_players; ++i) {
        out_had_turn[i] = players[i].had_turn;
        if (flip7_pid == i) {
            out_scores[i] = full_score(players[i].hand_mask) + 15;
            out_seven[i] = true;
        } else if (players[i].busted) {
            out_scores[i] = 0;
            out_bust[i] = true;
        } else {
            out_scores[i] = full_score(players[i].hand_mask);
        }
    }
}

// Rules edition 3.1 pp.4,6-7,12 and publisher FAQ. Legacy engine above is unchanged.
struct InterleavedGame {
    Xoshiro256pp &rng;
    uint8_t deck[DECK_SIZE]{};
    uint8_t discards[DECK_SIZE]{};
    int table[22]{};
    int deck_len = 0, discard_len = 0;
    PlayerState players[MAX_SIM_PLAYERS]{};
    int n = 0, seven = -1;
    uint64_t *draws = nullptr;
    std::ostream *trace = nullptr;
    const std::vector<std::vector<uint8_t>> *replay = nullptr;
    size_t cursor = 0;

    explicit InterleavedGame(Xoshiro256pp &r) : rng(r) {}

    void shuffled(uint8_t *cards, int &len) {
        if (replay) {
            const auto &given = replay->at(cursor++);
            int expected[22]{}, actual[22]{};
            for (int i = 0; i < len; ++i) ++expected[cards[i]];
            for (auto c : given) { assert(c < 22); ++actual[c]; }
            assert(given.size() == static_cast<size_t>(len));
            for (int c = 0; c < 22; ++c) assert(expected[c] == actual[c]);
            std::memcpy(cards, given.data(), len);
        } else {
            rng.shuffle_deck(cards, len);
        }
    }

    void reset() {
        deck_len = DECK_SIZE;
        discard_len = 0;
        std::fill(std::begin(table), std::end(table), 0);
        std::memcpy(deck, TBL.base_deck, DECK_SIZE);
        shuffled(deck, deck_len);
    }

    void discard(int card) {
        assert(table[card] > 0 && discard_len < DECK_SIZE);
        --table[card];
        discards[discard_len++] = static_cast<uint8_t>(card);
    }

    int target(int pid, bool lowest = false) const {
        int best = -1, value = lowest ? 1000000 : -1;
        for (int q = 0; q < n; ++q) {
            if (q == pid || players[q].round_done ||
                (lowest && (players[q].hand_mask & SC_BIT))) continue;
            int s = full_score(players[q].hand_mask);
            if ((lowest && s < value) || (!lowest && s > value)) {
                best = q;
                value = s;
            }
        }
        if (!lowest && best < 0 && !players[pid].round_done) best = pid;
        return best;
    }

    void action(int card, int pid) {
        int q = target(pid);
        if (trace) *trace << "ACTION " << pid << " " << card << " " << q << "\n";
        if (q < 0) return;
        if (card == CARD_FREEZE) {
            players[q].frozen = true;
            players[q].round_done = true;
            return;
        }
        int deferred[3], count = 0;
        for (int i = 0; i < 3 && !players[q].round_done && seven < 0; ++i) {
            int c = draw(q, true);
            if (c == CARD_FREEZE || c == CARD_FLIP3) deferred[count++] = c;
        }
        // p.7: resolve after all three, "but only if the player hasn't busted".
        for (int i = 0; i < count && !players[q].busted && seven < 0; ++i)
            action(deferred[i], q);
    }

    int draw(int pid, bool defer = false) {
        if (deck_len == 0) {
            assert(discard_len > 0); // 94 cards cannot all be held before a round ends.
            deck_len = discard_len;
            std::memcpy(deck, discards, discard_len);
            discard_len = 0;
            shuffled(deck, deck_len);
            if (trace) *trace << "REFILL " << deck_len << "\n";
        }
        int c = deck[--deck_len];
        ++table[c];
        ++draws[pid];
        auto &p = players[pid];
        p.had_turn = true;
        if (trace) *trace << "DRAW " << pid << " " << c << "\n";
        if (c <= 12) {
            uint32_t bit = 1u << c;
            if (p.hand_mask & bit) {
                if (p.hand_mask & SC_BIT) {
                    p.hand_mask &= ~SC_BIT;
                    discard(CARD_SC);
                    discard(c);
                } else {
                    p.busted = p.round_done = true;
                }
            } else {
                p.hand_mask |= bit;
                if (TBL.num_count[p.hand_mask & NUM_MASK] == 7) seven = pid;
            }
        } else if (c <= 18) {
            p.hand_mask |= 1u << c;
        } else if (c == CARD_SC) {
            if (!(p.hand_mask & SC_BIT)) p.hand_mask |= SC_BIT;
            else {
                int q = target(pid, true);
                if (q < 0) discard(c);
                else players[q].hand_mask |= SC_BIT;
                if (trace) *trace << "SC_TARGET " << pid << " " << q << "\n";
            }
        } else if (!defer) action(c, pid);
        return c;
    }

    void round(const uint8_t *cutoffs, int count, int first, int *scores,
               uint64_t *out_draws, bool *bust, bool *sevens, bool *had_turn) {
        n = count;
        draws = out_draws;
        seven = -1;
        for (int i = 0; i < n; ++i) {
            players[i] = PlayerState{0u, cutoffs[i], 0, false, false, false, false};
            draws[i] = 0;
        }
        for (int k = 0; k < n && seven < 0; ++k) {
            int p = (first + k) % n;
            if (!players[p].round_done) draw(p);
        }
        bool active = true;
        while (active && seven < 0) {
            active = false;
            for (int k = 0; k < n && seven < 0; ++k) {
                int p = (first + k) % n;
                auto &pl = players[p];
                if (pl.round_done) continue;
                active = true;
                if ((pl.hand_mask & SC_BIT) ||
                    TBL.num_sum[pl.hand_mask & NUM_MASK] < cutoffs[p]) draw(p);
                else {
                    pl.round_done = true;
                    if (trace) *trace << "STAY " << p << "\n";
                }
            }
        }
        for (int i = 0; i < n; ++i) {
            bust[i] = players[i].busted;
            sevens[i] = seven == i;
            had_turn[i] = players[i].had_turn;
            scores[i] = bust[i] ? 0 : full_score(players[i].hand_mask) + (sevens[i] ? 15 : 0);
        }
        for (int c = 0; c < 22; ++c) {
            while (table[c]) discard(c);
        }
        assert(deck_len + discard_len == DECK_SIZE);
    }
};

struct SizeSpec {
    int n_players;
    uint64_t games;
    uint64_t stride;
    uint64_t modulus;
};

std::vector<SizeSpec> build_specs(double scale) {
    const struct { int n; uint64_t g; uint64_t m; } raw[6] = {
        {3, 8666667ULL, 10863ULL},
        {4, 6500000ULL, 282427ULL},
        {5, 5200000ULL, 7343095ULL},
        {6, 4333334ULL, 190920449ULL},
        {7, 3714286ULL, 4963931681ULL},
        {8, 3250000ULL, 129062223679ULL},
    };
    std::vector<SizeSpec> out;
    for (const auto &r : raw) {
        uint64_t mod = 1;
        for (int k = 0; k < r.n; ++k) mod *= 26ULL;
        uint64_t g = static_cast<uint64_t>(r.g * scale + 0.5);
        if (g < 1) g = 1;
        out.push_back({r.n, g, r.m, mod});
    }
    return out;
}

void run_worker(
    int tid,
    int n_threads,
    uint64_t base_seed,
    const std::vector<SizeSpec> &specs,
    ThreadAcc &acc,
    bool interleaved
) {
    Xoshiro256pp rng(base_seed + static_cast<uint64_t>(tid) * 0x9e3779b97f4a7c15ULL);
    RandomDeckSource src(rng);
    InterleavedGame inter(rng);

    int r_scores[MAX_PLAYERS];
    uint64_t r_draws[MAX_PLAYERS];
    bool r_bust[MAX_PLAYERS];
    bool r_seven[MAX_PLAYERS];
    bool r_had_turn[MAX_PLAYERS];

    for (size_t s_idx = 0; s_idx < specs.size(); ++s_idx) {
        const auto &sp = specs[s_idx];
        const int n = sp.n_players;
        const uint64_t begin = (sp.games * tid) / n_threads;
        const uint64_t end = (sp.games * (tid + 1)) / n_threads;

        for (uint64_t g = begin; g < end; ++g) {
            uint64_t x = static_cast<uint64_t>(
                (static_cast<__uint128_t>(g) * sp.stride) % sp.modulus
            );
            uint8_t strat_ids[MAX_PLAYERS];
            uint8_t cutoffs[MAX_PLAYERS];
            for (int k = 0; k < n; ++k) {
                uint8_t sid = static_cast<uint8_t>(x % 26ULL);
                x /= 26ULL;
                strat_ids[k] = sid;
                cutoffs[k] = static_cast<uint8_t>(MIN_CUTOFF + sid);
            }

            int totals[MAX_PLAYERS]{};
            int rounds = 0;
            uint64_t g_draws[MAX_PLAYERS]{};
            uint64_t g_busts[MAX_PLAYERS]{};
            uint64_t g_sevens[MAX_PLAYERS]{};
            uint64_t g_no_turns[MAX_PLAYERS]{};

            int max_total = 0;
            int leaders = n;
            if (interleaved) inter.reset();
            while ((max_total < 200 || (interleaved && leaders > 1)) && rounds < 500) {
                if (interleaved)
                    inter.round(cutoffs, n, rounds % n, r_scores, r_draws, r_bust, r_seven, r_had_turn);
                else
                    simulate_round(cutoffs, n, src, r_scores, r_draws, r_bust, r_seven, r_had_turn);
                ++rounds;
                max_total = 0;
                for (int k = 0; k < n; ++k) {
                    totals[k] += r_scores[k];
                    if (totals[k] > max_total) max_total = totals[k];
                    g_draws[k] += r_draws[k];
                    g_busts[k] += r_bust[k] ? 1 : 0;
                    g_sevens[k] += r_seven[k] ? 1 : 0;
                    g_no_turns[k] += r_had_turn[k] ? 0 : 1;
                }
                leaders = 0;
                for (int k = 0; k < n; ++k) leaders += totals[k] == max_total;
            }
            assert(rounds < 500);

            int n_winners = 0;
            for (int k = 0; k < n; ++k) {
                if (totals[k] == max_total) ++n_winners;
            }
            const double w_share = 1.0 / static_cast<double>(n_winners);
            const uint64_t r64 = static_cast<uint64_t>(rounds);
            double appearances[N_STRATS]{}, wins[N_STRATS]{};
            int present[MAX_PLAYERS], present_count = 0;
            for (int k = 0; k < n; ++k) {
                int c = strat_ids[k];
                if (appearances[c] == 0) present[present_count++] = c;
                ++appearances[c];
                if (totals[k] == max_total) wins[c] += w_share;
            }
            auto &joint = acc.joint[s_idx];
            for (int i = 0; i < present_count; ++i) {
                int c = present[i];
                for (int j = 0; j < present_count; ++j) {
                    int d = present[j];
                    joint.aa[c][d] += appearances[c] * appearances[d];
                    joint.aw[c][d] += appearances[c] * wins[d];
                    joint.ww[c][d] += wins[c] * wins[d];
                }
            }

            for (int k = 0; k < n; ++k) {
                const uint8_t sid = strat_ids[k];
                const bool won = (totals[k] == max_total);
                const bool ge200 = (totals[k] >= 200);
                const uint64_t sc = static_cast<uint64_t>(totals[k]);

                CellStats &cs = acc.cells[s_idx][sid];
                ++cs.games_appeared;
                if (won) {
                    ++cs.wins_shared;
                    if (n_winners == 1) ++cs.wins_solo;
                    else ++cs.wins_tied;
                    cs.win_share_sum += w_share;
                }
                cs.score_sum += sc;
                cs.score_sumsq += sc * sc;
                cs.rounds_sum += r64;
                cs.rounds_sumsq += r64 * r64;
                if (ge200) {
                    ++cs.ge200_count;
                    if (!won) ++cs.loss_ge200_count;
                }
                cs.player_rounds += r64;
                cs.busts += g_busts[k];
                cs.sevens += g_sevens[k];
                cs.draws_sum += g_draws[k];
                cs.no_turn_count += g_no_turns[k];

                SeatStats &ss = acc.seats[s_idx][sid][k];
                ++ss.games_appeared;
                if (won) {
                    ++ss.wins_shared;
                    ss.win_share_sum += w_share;
                }
                ss.score_sum += sc;
                ss.score_sumsq += sc * sc;
                if (ge200) {
                    ++ss.ge200_count;
                    if (!won) ++ss.loss_ge200_count;
                }
            }
        }
    }
}

int run_replay_verify() {
    // Unit-check RandomDeckSource::refill_deck multiset counts
    {
        Xoshiro256pp rng(42);
        RandomDeckSource rsrc(rng);
        PlayerState ps[3]{};
        ps[0].hand_mask = (1u << 0) | (1u << 5) | (1u << 12) | (1u << 13) | SC_BIT; // 0,5,12,+2,SC
        ps[1].hand_mask = (1u << 5) | (1u << 18) | SC_BIT;                         // 5,x2,SC
        ps[2].hand_mask = (1u << 1) | (1u << 12);                                  // 1,12
        uint8_t rdeck[DECK_SIZE];
        int rlen = rsrc.refill_deck(rdeck, ps, 3);
        // 10 cards held -> 84 cards left
        if (rlen != 84) return 3;
        int cnt[22]{};
        for (int i = 0; i < rlen; ++i) ++cnt[rdeck[i]];
        if (cnt[0] != 0 || cnt[1] != 0 || cnt[5] != 3 || cnt[12] != 10 ||
            cnt[13] != 0 || cnt[18] != 0 || cnt[CARD_SC] != 1 ||
            cnt[CARD_FREEZE] != 3 || cnt[CARD_FLIP3] != 3) return 4;
    }
    int n_games = 0;
    if (!(std::cin >> n_games)) return 1;
    int r_scores[MAX_SIM_PLAYERS];
    uint64_t r_draws[MAX_SIM_PLAYERS];
    bool r_bust[MAX_SIM_PLAYERS];
    bool r_seven[MAX_SIM_PLAYERS];
    bool r_had_turn[MAX_SIM_PLAYERS];

    for (int g = 0; g < n_games; ++g) {
        int n = 0, n_decks = 0;
        std::cin >> n >> n_decks;
        uint8_t cutoffs[MAX_SIM_PLAYERS];
        for (int k = 0; k < n; ++k) {
            int c = 0;
            std::cin >> c;
            cutoffs[k] = static_cast<uint8_t>(c);
        }
        std::vector<std::vector<uint8_t>> decks(n_decks);
        for (int d = 0; d < n_decks; ++d) {
            int len = 0;
            std::cin >> len;
            decks[d].resize(len);
            for (int j = 0; j < len; ++j) {
                int c = 0;
                std::cin >> c;
                decks[d][j] = static_cast<uint8_t>(c);
            }
        }
        size_t cursor = 0;
        ReplayDeckSource src(decks, cursor);
        int totals[MAX_SIM_PLAYERS]{};
        int rounds = 0;
        int max_total = 0;
        while (max_total < 200 && rounds < 500) {
            simulate_round(cutoffs, n, src, r_scores, r_draws, r_bust, r_seven, r_had_turn);
            ++rounds;
            max_total = 0;
            for (int k = 0; k < n; ++k) {
                totals[k] += r_scores[k];
                if (totals[k] > max_total) max_total = totals[k];
            }
        }
        if (cursor != decks.size()) {
            std::cerr << "Cursor mismatch on game " << g << ": " << cursor << " vs " << decks.size() << "\n";
            return 2;
        }
        std::cout << rounds;
        for (int k = 0; k < n; ++k) std::cout << " " << totals[k];
        std::cout << "\n";
    }
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    if (argc >= 2 && std::string(argv[1]) == "--replay-verify") {
        return run_replay_verify();
    }
    if (argc >= 2 && (std::string(argv[1]) == "--interleaved-round" ||
                      std::string(argv[1]) == "--interleaved-replay")) {
        bool single_round = std::string(argv[1]) == "--interleaved-round";
        int games = 1;
        if (!single_round) std::cin >> games;
        Xoshiro256pp rng(0);
        for (int g = 0; g < games; ++g) {
            int n, n_decks;
            std::cin >> n >> n_decks;
            assert(n >= 1 && n <= MAX_SIM_PLAYERS);
            uint8_t cutoffs[MAX_SIM_PLAYERS];
            for (int i = 0, c; i < n; ++i) { std::cin >> c; cutoffs[i] = c; }
            std::vector<std::vector<uint8_t>> decks(n_decks);
            for (auto &deck : decks) {
                int len; std::cin >> len;
                assert(len > 0 && len <= DECK_SIZE);
                deck.resize(len);
                for (auto &c : deck) { int value; std::cin >> value; c = value; }
            }
            InterleavedGame inter(rng);
            inter.replay = &decks;
            if (single_round) inter.trace = &std::cout;
            inter.reset();
            int scores[MAX_SIM_PLAYERS], totals[MAX_SIM_PLAYERS]{};
            uint64_t draws[MAX_SIM_PLAYERS];
            bool bust[MAX_SIM_PLAYERS], seven[MAX_SIM_PLAYERS], had[MAX_SIM_PLAYERS];
            int rounds = 0, maximum = 0, leaders = n;
            while (single_round ? rounds == 0 : (maximum < 200 || leaders > 1)) {
                assert(rounds < 500);
                int first = single_round && argc > 2 ? std::stoi(argv[2]) : rounds % n;
                inter.round(cutoffs, n, first, scores, draws, bust, seven, had);
                ++rounds;
                maximum = 0;
                for (int i = 0; i < n; ++i) {
                    totals[i] += scores[i];
                    maximum = std::max(maximum, totals[i]);
                    if (single_round)
                        std::cout << "RESULT " << i << " " << scores[i] << " " << draws[i]
                                  << " " << bust[i] << " " << seven[i] << " " << had[i] << "\n";
                }
                leaders = 0;
                for (int i = 0; i < n; ++i) leaders += totals[i] == maximum;
            }
            assert(inter.cursor == decks.size());
            if (single_round)
                std::cout << "PILES " << inter.deck_len << " " << inter.discard_len << "\n";
            else {
                std::cout << rounds;
                for (int i = 0; i < n; ++i) std::cout << " " << totals[i];
                std::cout << "\n";
            }
        }
        return 0;
    }
    int n_threads = 8;
    double scale = 1.0;
    bool interleaved = false;
    uint64_t seed = 2026121399ULL;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--threads" && i + 1 < argc) n_threads = std::stoi(argv[++i]);
        else if (arg == "--scale" && i + 1 < argc) scale = std::stod(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (arg == "--interleaved") interleaved = true;
    }
    if (n_threads < 1) n_threads = 1;

    const auto specs = build_specs(scale);
    std::vector<ThreadAcc> accs(n_threads);

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        workers.emplace_back(run_worker, t, n_threads, seed, std::cref(specs), std::ref(accs[t]), interleaved);
    }
    for (auto &w : workers) w.join();
    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    ThreadAcc merged;
    for (const auto &a : accs) {
        for (size_t s = 0; s < specs.size(); ++s) {
            for (int sid = 0; sid < N_STRATS; ++sid) {
                merged.cells[s][sid].add(a.cells[s][sid]);
                for (int d = 0; d < N_STRATS; ++d) {
                    merged.joint[s].aa[sid][d] += a.joint[s].aa[sid][d];
                    merged.joint[s].aw[sid][d] += a.joint[s].aw[sid][d];
                    merged.joint[s].ww[sid][d] += a.joint[s].ww[sid][d];
                }
                for (int k = 0; k < specs[s].n_players; ++k) {
                    merged.seats[s][sid][k].add(a.seats[s][sid][k]);
                }
            }
        }
    }

    uint64_t total_games = 0;
    for (const auto &sp : specs) total_games += sp.games;
    std::cout << "META " << n_threads << " " << total_games << " "
              << std::fixed << std::setprecision(4) << elapsed << "\n";

    std::cout << std::setprecision(12);
    for (size_t s = 0; s < specs.size(); ++s)
        for (int c = 0; c < N_STRATS; ++c)
            for (int d = 0; d < N_STRATS; ++d)
                std::cout << "JOINT " << specs[s].n_players << " "
                          << MIN_CUTOFF + c << " " << MIN_CUTOFF + d << " "
                          << specs[s].games << " " << merged.joint[s].aa[c][d] << " "
                          << merged.joint[s].aw[c][d] << " " << merged.joint[s].ww[c][d] << "\n";
    for (size_t s = 0; s < specs.size(); ++s) {
        const int n = specs[s].n_players;
        for (int sid = 0; sid < N_STRATS; ++sid) {
            const CellStats &c = merged.cells[s][sid];
            std::cout << "CELL " << n << " " << (MIN_CUTOFF + sid) << " "
                      << c.games_appeared << " " << c.wins_shared << " "
                      << c.wins_solo << " " << c.wins_tied << " "
                      << c.win_share_sum << " " << c.score_sum << " "
                      << c.score_sumsq << " " << c.rounds_sum << " "
                      << c.rounds_sumsq << " " << c.ge200_count << " "
                      << c.loss_ge200_count << " " << c.player_rounds << " "
                      << c.busts << " " << c.sevens << " "
                      << c.draws_sum << " " << c.no_turn_count << "\n";
        }
    }
    for (size_t s = 0; s < specs.size(); ++s) {
        const int n = specs[s].n_players;
        for (int sid = 0; sid < N_STRATS; ++sid) {
            for (int k = 0; k < n; ++k) {
                const SeatStats &ss = merged.seats[s][sid][k];
                std::cout << "SEAT " << n << " " << (MIN_CUTOFF + sid) << " " << k << " "
                          << ss.games_appeared << " " << ss.wins_shared << " "
                          << ss.win_share_sum << " " << ss.score_sum << " "
                          << ss.score_sumsq << " " << ss.ge200_count << " "
                          << ss.loss_ge200_count << "\n";
            }
        }
    }
    return 0;
}
"""

CARD_TO_ID = {v: v for v in range(13)}
CARD_TO_ID.update({"+2": 13, "+4": 14, "+6": 15, "+8": 16, "+10": 17, "x2": 18,
                  "Second Chance": 19, "Freeze": 20, "Flip Three": 21})


def compile_binary(tmpdir):
    src = Path(tmpdir) / "n15_40.cpp"
    exe = Path(tmpdir) / "n15_40"
    src.write_text(CPP_SOURCE)
    subprocess.run(
        ["g++", "-std=c++17", "-O3", "-march=native", "-flto", "-pthread",
         "-Wall", "-Wextra", str(src), "-o", str(exe)],
        check=True,
    )
    return exe


def verify_against_notebook(exe, n_games=800):
    ns = reproduce.load_notebook_namespace(reproduce.DEFAULT_NB)

    class NumberOnlyCutoff(ns["Cutoff_Strategy"]):
        def _draw_card(self, hand):
            if self.use_second_chance and "Second Chance" in hand:
                return True
            return sum(v for v in hand if isinstance(v, int)) < self.cutoff

    orig_shuffle = random.shuffle
    recorded_decks = []

    def logging_shuffle(seq):
        orig_shuffle(seq)
        recorded_decks.append([CARD_TO_ID[c] for c in seq])

    rng = random.Random(123456)
    py_results = []
    payload = [f"{n_games}\n"]
    random.seed(987654)
    random.shuffle = logging_shuffle
    refills_seen = 0
    try:
        for g in range(n_games):
            n = 3 + (g % 6)
            cutoffs = [rng.randint(MIN_CUTOFF, MAX_CUTOFF) for _ in range(n)]
            strats = [NumberOnlyCutoff(c, True) for c in cutoffs]
            recorded_decks.clear()
            res = ns["simulate_game"](strats)
            if len(recorded_decks) > res["rounds_played"]:
                refills_seen += len(recorded_decks) - res["rounds_played"]
            py_results.append((res["rounds_played"], res["scores"]))
            payload.append(f"{n} {len(recorded_decks)} " + " ".join(map(str, cutoffs)) + "\n")
            for d in recorded_decks:
                payload.append(f"{len(d)} " + " ".join(map(str, d)) + "\n")
    finally:
        random.shuffle = orig_shuffle

    proc = subprocess.run(
        [str(exe), "--replay-verify"],
        input="".join(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    lines = proc.stdout.splitlines()
    assert len(lines) == n_games, (len(lines), n_games)
    for g, (line, (py_rounds, py_scores)) in enumerate(zip(lines, py_results)):
        vals = [int(x) for x in line.split()]
        cpp_rounds, cpp_scores = vals[0], vals[1:]
        assert cpp_rounds == py_rounds and cpp_scores == py_scores, (
            g, py_rounds, cpp_rounds, py_scores, cpp_scores
        )
    print(f"Parity verified: {n_games}/{n_games} games (refills={refills_seen}; "
          f"refill unit-check passed) match flip7.ipynb bit-for-bit.")
    return n_games, refills_seen


def verify_interleaved(exe):
    """Deterministic round fixtures; --interleaved-replay also accepts full-game tapes.

    Round hook stdin: N number_of_shuffles, N cutoffs, then (length, bottom-to-top
    card IDs) per shuffle. Optional argv[2] is first seat. Full-game hook uses the
    legacy replay format (game count first) and returns rounds and final scores.
    Every replay shuffle is checked against the actual available-card multiset.
    """
    from collections import Counter

    base = [v for v in range(1, 13) for _ in range(v)] + [0]
    base += [20] * 3 + [19] * 3 + [21] * 3 + list(range(13, 19))
    checks = 0

    def fixture(top, cutoffs, scores, first=0, draws=None):
        nonlocal checks
        remaining = Counter(base)
        remaining.subtract(top)
        assert min(remaining.values()) >= 0
        deck = list(remaining.elements()) + top[::-1]
        payload = (f"{len(cutoffs)} 1 " + " ".join(map(str, cutoffs)) + "\n"
                   + f"94 " + " ".join(map(str, deck)) + "\n")
        out = subprocess.run(
            [str(exe), "--interleaved-round", str(first)], input=payload,
            text=True, capture_output=True, check=True,
        ).stdout
        results = [list(map(int, line.split()[1:])) for line in out.splitlines()
                   if line.startswith("RESULT ")]
        assert [r[1] for r in results] == scores, out
        if draws is not None:
            assert [r[2] for r in results] == draws, out
        assert out.splitlines()[-1].startswith("PILES ")
        checks += 1
        return out

    # Opening actions interrupt the deal; inactive seats are skipped.
    fixture([20, 10, 9], [1, 1, 1], [9, 0, 10], draws=[2, 0, 1])
    fixture([21, 5, 6, 7, 8, 9, 10], [1, 1, 1], [10, 26, 9], draws=[2, 4, 1])
    # Non-SC actions count among the three but resolve only afterwards.
    out = fixture([21, 20, 5, 6, 8, 9], [1, 1, 1], [0, 19, 9], draws=[1, 4, 1])
    assert "DRAW 1 6\nACTION 1 20 0\nDRAW 1 8" in out
    out = fixture([21, 20, 5, 5, 9, 10], [1, 1, 1], [10, 0, 9], draws=[2, 3, 1])
    assert "ACTION 1 20" not in out
    # A nested Flip Three can bust the original drawer before its next deferred card.
    out = fixture([21, 21, 20, 12, 21, 5, 6, 12, 8, 9], [15, 1, 1],
                  [20, 0, 8], draws=[5, 4, 1])
    assert "ACTION 1 20" not in out
    fixture([21, 19, 5, 5, 8, 9, 10], [1, 1, 1], [10, 13, 9], draws=[2, 4, 1])
    # One hit per pass (not a complete hand), including after SC cancellation.
    out = fixture([5, 6, 7, 8, 9, 10], [13, 13, 13], [13, 15, 17], draws=[2, 2, 2])
    assert "DRAW 0 8\nDRAW 1 9\nDRAW 2 10" in out
    fixture([5, 6, 7], [1, 1, 1], [7, 5, 6], first=1, draws=[1, 1, 1])
    # Immediate Flip 7 stops the table before any remaining forced/pass draws.
    out = fixture([1, 2, 3, 4, 5, 6, 7], [40], [43], draws=[7])
    assert "RESULT 0 43 7 0 1 1" in out
    # A sole active player must target themself; SC is consumed immediately.
    fixture([21, 19, 5, 5], [1], [5], draws=[4])
    # Extra SC targets lowest active unprotected opponent with seat-index ties.
    out = fixture([19, 5, 6, 19, 5, 9, 10, 9], [1, 1, 1], [19, 5, 6])
    assert "SC_TARGET 0 1" in out
    print(f"Interleaved deterministic fixtures passed: {checks}; "
          "full-game replay hook validates every shuffle multiset.")
    return checks


def write_outputs(stdout_text, n_threads, parity_games, parity_refills,
                  prefix="n15_40", interleaved=False, fixture_checks=0):
    cell_rows = []
    seat_rows = []
    joint_rows = []
    meta = {}
    for line in stdout_text.splitlines():
        parts = line.split()
        tag = parts[0]
        if tag == "META":
            meta = dict(threads=int(parts[1]), total_games=int(parts[2]),
                        cpp_seconds=float(parts[3]))
        elif tag == "CELL":
            n = int(parts[1])
            c = int(parts[2])
            g = int(parts[3])
            w_shared = int(parts[4])
            w_solo = int(parts[5])
            w_tied = int(parts[6])
            w_share = float(parts[7])
            s_sum = int(parts[8])
            s_sumsq = int(parts[9])
            r_sum = int(parts[10])
            r_sumsq = int(parts[11])
            ge200 = int(parts[12])
            loss_ge200 = int(parts[13])
            p_rounds = int(parts[14])
            busts = int(parts[15])
            sevens = int(parts[16])
            draws = int(parts[17])
            no_turns = int(parts[18])

            p_win = w_shared / g
            w_se_pp = 100.0 * math.sqrt(p_win * (1.0 - p_win) / g)
            s_mean = s_sum / g
            s_se = math.sqrt(max(0.0, s_sumsq - s_sum * s_sum / g) / (g * (g - 1)))
            r_mean = r_sum / g
            r_se = math.sqrt(max(0.0, r_sumsq - r_sum * r_sum / g) / (g * (g - 1)))
            cell_rows.append(dict(
                players=n,
                cutoff=c,
                games_appeared=g,
                wins_shared=w_shared,
                wins_solo=w_solo,
                wins_tied=w_tied,
                win_share_sum=round(w_share, 6),
                win_pct=round(100.0 * p_win, 6),
                win_se_pp=round(w_se_pp, 6),
                win_solo_pct=round(100.0 * w_solo / g, 6),
                win_share_pct=round(100.0 * w_share / g, 6),
                score_sum=s_sum,
                score_sumsq=s_sumsq,
                score_mean=round(s_mean, 6),
                score_se=round(s_se, 6),
                rounds_sum=r_sum,
                rounds_sumsq=r_sumsq,
                rounds_mean=round(r_mean, 6),
                rounds_se=round(r_se, 6),
                ge200_count=ge200,
                ge200_pct=round(100.0 * ge200 / g, 6),
                loss_ge200_count=loss_ge200,
                loss_ge200_pct=round(100.0 * loss_ge200 / g, 6),
                cond_win_ge200_pct=round(100.0 * w_shared / ge200, 6),
                player_rounds=p_rounds,
                busts=busts,
                bust_per_round_pct=round(100.0 * busts / p_rounds, 6),
                sevens=sevens,
                seven_per_round_pct=round(100.0 * sevens / p_rounds, 6),
                draws_sum=draws,
                draws_per_round=round(draws / p_rounds, 6),
                no_turn_count=no_turns,
                no_turn_per_round_pct=round(100.0 * no_turns / p_rounds, 6),
            ))
        elif tag == "SEAT":
            n = int(parts[1])
            c = int(parts[2])
            seat = int(parts[3])
            g = int(parts[4])
            w_shared = int(parts[5])
            w_share = float(parts[6])
            s_sum = int(parts[7])
            s_sumsq = int(parts[8])
            ge200 = int(parts[9])
            loss_ge200 = int(parts[10])
            seat_rows.append(dict(
                players=n,
                cutoff=c,
                seat=seat,
                games_appeared=g,
                wins_shared=w_shared,
                win_share_sum=round(w_share, 6),
                win_pct=round(100.0 * w_shared / g, 6),
                score_mean=round(s_sum / g, 6),
                score_se=round(math.sqrt(max(0.0, s_sumsq - s_sum * s_sum / g) / (g * (g - 1))), 6),
                ge200_pct=round(100.0 * ge200 / g, 6),
                loss_ge200_pct=round(100.0 * loss_ge200 / g, 6),
            ))
        elif tag == "JOINT":
            joint_rows.append(dict(
                players=int(parts[1]), cutoff=int(parts[2]), other_cutoff=int(parts[3]),
                games=int(parts[4]), sum_AA=float(parts[5]), sum_AW=float(parts[6]),
                sum_WW=float(parts[7]),
            ))

    assert len(cell_rows) == 156, len(cell_rows)
    assert len(seat_rows) == 26 * sum(range(3, 9)), len(seat_rows)

    # Ratio sandwich covariance, with each complete game as one independent cluster.
    # W is fractional winner units (not wins_shared in legacy tied games).
    cells = {(r["players"], r["cutoff"]): r for r in cell_rows}
    joint = {(r["players"], r["cutoff"], r["other_cutoff"]): r for r in joint_rows}
    assert len(joint_rows) == 6 * N_STRATS ** 2
    for r in joint_rows:
        n, c, d = r["players"], r["cutoff"], r["other_cutoff"]
        left, right = cells[n, c], cells[n, d]
        ac, ad = left["games_appeared"], right["games_appeared"]
        pc, pd = left["win_share_sum"] / ac, right["win_share_sum"] / ad
        residual = (r["sum_WW"] - pc * r["sum_AW"]
                    - pd * joint[n, d, c]["sum_AW"] + pc * pd * r["sum_AA"])
        r["win_share_ratio_cov"] = residual * r["games"] / (r["games"] - 1) / (ac * ad)
        if c == d:
            left["win_share_cluster_se_pp"] = 100 * math.sqrt(max(0, r["win_share_ratio_cov"]))

    with (HERE / f"{prefix}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cell_rows[0]))
        w.writeheader()
        w.writerows(cell_rows)

    with (HERE / f"{prefix}_seats.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(seat_rows[0]))
        w.writeheader()
        w.writerows(seat_rows)
    with (HERE / f"{prefix}_joint.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(joint_rows[0]))
        w.writeheader()
        w.writerows(joint_rows)

    nb_sha = hashlib.sha256(reproduce.DEFAULT_NB.read_bytes()).hexdigest()
    self_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    meta_row = dict(
        timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        seed=SEED,
        threads=n_threads,
        total_games=meta["total_games"],
        cpp_seconds=round(meta["cpp_seconds"], 4),
        games_per_sec=round(meta["total_games"] / meta["cpp_seconds"], 1),
        parity_games=parity_games,
        parity_refills=parity_refills,
        platform=platform.platform(),
        compiler="g++ -std=c++17 -O3 -march=native -flto -pthread",
        sha256_notebook=nb_sha,
        sha256_script=self_sha,
        mechanics="interleaved-ed3.1-FAQ" if interleaved else "legacy-sequential",
        uncertainty="whole-game A/W cross-products; W=fractional win units",
        tie_at_200="continue all players at tied lead >=200" if interleaved else "stop; share win",
        first_seat="0 then rotate each round" if interleaved else "0 every round",
        rng_pairing="shared seed; correlated streams; cross-mode differences descriptive, no paired CI",
        interleaved_fixture_checks=fixture_checks,
    )
    with (HERE / f"{prefix}_meta.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta_row))
        w.writeheader()
        w.writerow(meta_row)

    print(f"Finished {meta['total_games']:,} games in {meta['cpp_seconds']:.2f}s "
          f"({meta['total_games']/meta['cpp_seconds']:,.0f} games/s) using {n_threads} threads.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--verify", action="store_true", help="only run parity check")
    ap.add_argument("--bench", action="store_true", help="benchmark 4 vs 8 threads on ~1M games")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--interleaved", action="store_true",
                    help="official interleaved rounds, persistent deck, FAQ tiebreak")
    ap.add_argument("--output-prefix", help="distinct CSV basename (without extension)")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="flip7-n15-40-", dir="/tmp/opencode") as tmp:
        exe = compile_binary(tmp)
        parity_games = 0
        parity_refills = 0
        fixture_checks = 0
        if not args.skip_verify:
            if args.interleaved:
                fixture_checks = verify_interleaved(exe)
            else:
                parity_games, parity_refills = verify_against_notebook(exe)
        if args.verify:
            return
        if args.bench:
            for th in (4, 8):
                out = subprocess.run(
                    [str(exe), "--threads", str(th), "--scale", "0.03158132", "--seed", str(SEED)]
                    + (["--interleaved"] if args.interleaved else []),
                    capture_output=True, text=True, check=True,
                ).stdout
                meta = [l for l in out.splitlines() if l.startswith("META ")][0].split()
                tg, sec = int(meta[2]), float(meta[3])
                print(f"Bench threads={th}: {tg:,} games in {sec:.3f}s -> {tg/sec:,.0f} games/s")
            return

        prefix = args.output_prefix or ("n15_40_interleaved" if args.interleaved else "n15_40")
        if Path(prefix).name != prefix:
            ap.error("--output-prefix must be a basename")
        if prefix != "n15_40" and any(HERE.glob(f"{prefix}*.csv")):
            ap.error(f"output prefix already exists: {prefix}")
        proc = subprocess.run(
            [str(exe), "--threads", str(args.threads), "--seed", str(SEED)]
            + (["--interleaved"] if args.interleaved else []),
            capture_output=True, text=True, check=True,
        )
        write_outputs(proc.stdout, args.threads, parity_games, parity_refills,
                      prefix, args.interleaved, fixture_checks)


if __name__ == "__main__":
    main()
