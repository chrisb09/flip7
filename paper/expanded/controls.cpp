// C++17 control experiments for expanded Flip 7 simulations.
// Requires game.hpp exposing:
//   struct Game {
//       Game(uint64_t seed);
//       int play(int n, const int *policies);
//       int scores[18];
//       bool exhausted;
//   };
//
// Policy codes:
//   number-only +SC = c, number plain = 100+c, full +SC = 200+c, full plain = 300+c,
//   always = 400, coin = 401, one-step = 402.
//
// Build:
//   g++ -std=c++17 -O3 -pthread paper/expanded/controls.cpp -o paper/expanded/controls
//
// Determinism:
//   All experiments use fixed-size chunks with separate assignment RNGs and
//   mathematically unique 64-bit game seeds from a bijective SplitMix64 mapping.
//   Merging chunk sufficient statistics in chunk-index order yields bit-for-bit
//   identical CSV output regardless of --threads.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "game.hpp"

namespace fs = std::filesystem;

namespace {

constexpr double Z95 = 1.959963984540054;  // 95% two-sided normal quantile

// Experimental rosters (no AI-named strategies).
constexpr std::array<int, 9> POOL_CODES = {400, 401, 325, 227, 230, 25, 26, 30, 402};
constexpr std::array<int, 4> FOCAL_CODES = {25, 26, 227, 402};
constexpr std::array<int, 3> OPPONENT_CODES = {400, 326, 402};
constexpr std::array<int, 6> BRACKET_CODES = {402, 25, 26, 227, 230, 326};
constexpr int BRACKET_COPIES = 6;
constexpr int BRACKET_TABLES = 6;
constexpr int BRACKET_SEATS = 6;
constexpr int BRACKET_ENTRANTS = BRACKET_COPIES * static_cast<int>(BRACKET_CODES.size());

// Pairwise contrast index pairs into FOCAL_CODES = {25, 26, 227, 402}.
// Ordered so all requested 26 comparisons lead (26 vs 25, 26 vs 227, 26 vs 402),
// followed by remaining pairs for completeness.
struct ContrastSpec {
    int a;  // index in FOCAL_CODES
    int b;  // index in FOCAL_CODES
    const char* name;
};
constexpr std::array<ContrastSpec, 6> CONTRASTS = {{
    {1, 0, "26_vs_25"},
    {1, 2, "26_vs_227"},
    {1, 3, "26_vs_402"},
    {0, 2, "25_vs_227"},
    {0, 3, "25_vs_402"},
    {2, 3, "227_vs_402"},
}};

const char* policy_label(int code) {
    switch (code) {
        case 25:  return "Number-only 25 +SC";
        case 26:  return "Number-only 26 +SC";
        case 30:  return "Number-only 30 +SC";
        case 227: return "Full 27 +SC";
        case 230: return "Full 30 +SC";
        case 325: return "Full 25 plain";
        case 326: return "Full 26 plain";
        case 400: return "Always draw";
        case 401: return "Coin flip";
        case 402: return "One-step gain";
        default:  throw std::invalid_argument("Unknown policy code: " + std::to_string(code));
    }
}

// Bijective 64-bit mixing function.
constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Strictly injective 49-bit identifier mapped through bijective splitmix64:
//   bits  0..35: item_idx   (up to 2^36 - 1 per sub_id / stage)
//   bits 36..39: stage_id   (0..15; bracket Stage 1 tables = 0..5, Final = 6)
//   bits 40..45: sub_id     (0..63; paired N-3 in 0..15, matchup cell 0..11, bracket 0)
//   bits 46..47: exp_id     (1 = paired, 2 = matchups, 3 = bracket)
//   bit  48:     is_assign  (0 = game seed, 1 = assignment RNG seed)
inline uint64_t make_seed(uint64_t base_seed, uint64_t is_assign,
                          uint64_t exp_id, uint64_t sub_id,
                          uint64_t stage_id, uint64_t item_idx) {
    if (item_idx >= (1ULL << 36) || stage_id >= 16 || sub_id >= 64 || exp_id >= 4 || is_assign >= 2) {
        throw std::out_of_range("Seed coordinate out of bijective bit range");
    }
    const uint64_t key = item_idx
                       | (stage_id << 36)
                       | (sub_id << 40)
                       | (exp_id << 46)
                       | (is_assign << 48);
    return splitmix64(base_seed ^ key);
}

// Portable unbiased bounded integer draw in [0, bound).
inline uint64_t uniform_below(std::mt19937_64& rng, uint64_t bound) {
    const uint64_t threshold = (uint64_t{0} - bound) % bound;
    while (true) {
        const uint64_t r = rng();
        if (r >= threshold) return r % bound;
    }
}

template <size_t N>
inline void fisher_yates(std::array<int, N>& arr, std::mt19937_64& rng) {
    for (size_t i = N - 1; i > 0; --i) {
        const size_t j = static_cast<size_t>(uniform_below(rng, i + 1));
        std::swap(arr[i], arr[j]);
    }
}

// Numerically stable parallel covariance accumulator (Chan's merge algorithm).
// Stores symmetric M2 = sum (x - mean)(x - mean)^T in upper triangle (i <= j).
template <int D>
struct CovAccum {
    uint64_t n = 0;
    std::array<double, D> mean{};
    std::array<std::array<double, D>, D> m2{};

    void add(const std::array<double, D>& x) noexcept {
        ++n;
        const double inv_n = 1.0 / static_cast<double>(n);
        std::array<double, D> d1{};
        std::array<double, D> d2{};
        for (int i = 0; i < D; ++i) {
            d1[i] = x[i] - mean[i];
            mean[i] += d1[i] * inv_n;
            d2[i] = x[i] - mean[i];
        }
        for (int i = 0; i < D; ++i) {
            for (int j = i; j < D; ++j) {
                m2[i][j] += d1[i] * d2[j];
            }
        }
    }

    void merge(const CovAccum<D>& other) noexcept {
        if (other.n == 0) return;
        if (n == 0) {
            *this = other;
            return;
        }
        const double na = static_cast<double>(n);
        const double nb = static_cast<double>(other.n);
        const double nt = na + nb;
        const double scale = (na * nb) / nt;
        std::array<double, D> delta{};
        for (int i = 0; i < D; ++i) delta[i] = other.mean[i] - mean[i];
        for (int i = 0; i < D; ++i) {
            for (int j = i; j < D; ++j) {
                m2[i][j] += other.m2[i][j] + delta[i] * delta[j] * scale;
            }
        }
        const double wb = nb / nt;
        for (int i = 0; i < D; ++i) mean[i] += delta[i] * wb;
        n += other.n;
    }

    double sym_m2(int i, int j) const noexcept {
        return (i <= j) ? m2[i][j] : m2[j][i];
    }

    double se_var(int i) const noexcept {
        if (n < 2) return 0.0;
        const double dn = static_cast<double>(n);
        const double v = sym_m2(i, i) / (dn * (dn - 1.0));
        return std::sqrt(std::max(0.0, v));
    }

    double se_diff(int i, int j) const noexcept {
        if (n < 2) return 0.0;
        const double dn = static_cast<double>(n);
        const double m = sym_m2(i, i) - 2.0 * sym_m2(i, j) + sym_m2(j, j);
        return std::sqrt(std::max(0.0, m / (dn * (dn - 1.0))));
    }

    // Standard error of ratio r = E[X_w] / E[X_g] via delta method.
    double se_ratio(int iw, int ig) const noexcept {
        if (n < 2 || mean[ig] <= 0.0) return std::numeric_limits<double>::quiet_NaN();
        const double r = mean[iw] / mean[ig];
        const double inv_g = 1.0 / mean[ig];
        const double aw = inv_g;
        const double ag = -r * inv_g;
        const double m = aw * aw * sym_m2(iw, iw)
                       + 2.0 * aw * ag * sym_m2(iw, ig)
                       + ag * ag * sym_m2(ig, ig);
        const double dn = static_cast<double>(n);
        return std::sqrt(std::max(0.0, m / (dn * (dn - 1.0))));
    }

    // Standard error of difference of ratios (w_a/g_a) - (w_b/g_b) via delta method.
    double se_ratio_diff(int wa, int ga, int wb, int gb) const noexcept {
        if (n < 2 || mean[ga] <= 0.0 || mean[gb] <= 0.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double ra = mean[wa] / mean[ga];
        const double rb = mean[wb] / mean[gb];
        const std::array<int, 4> idx = {wa, ga, wb, gb};
        const std::array<double, 4> grad = {
            1.0 / mean[ga],
            -ra / mean[ga],
            -1.0 / mean[gb],
            rb / mean[gb],
        };
        double m = 0.0;
        for (int p = 0; p < 4; ++p) {
            for (int q = 0; q < 4; ++q) {
                m += grad[p] * grad[q] * sym_m2(idx[p], idx[q]);
            }
        }
        const double dn = static_cast<double>(n);
        return std::sqrt(std::max(0.0, m / (dn * (dn - 1.0))));
    }
};

std::string csv_escape(const std::string& s) {
    if (s.find_first_of(",\"\n\r") == std::string::npos) return s;
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\"\"";
        else out += c;
    }
    out += '"';
    return out;
}

std::string fmt(double v, int prec = 6) {
    if (!std::isfinite(v)) return "";
    std::ostringstream os;
    os << std::fixed << std::setprecision(prec) << v;
    return os.str();
}

std::string join_codes(const int* codes, size_t n) {
    std::ostringstream os;
    for (size_t i = 0; i < n; ++i) {
        if (i) os << ';';
        os << codes[i];
    }
    return os.str();
}

void write_csv_row(std::ofstream& out, const std::vector<std::string>& cols) {
    for (size_t i = 0; i < cols.size(); ++i) {
        if (i) out << ',';
        out << csv_escape(cols[i]);
    }
    out << '\n';
}

struct Config {
    std::string experiment = "all";  // all | paired | matchups | bracket
    uint64_t paired_lineups = 100000;
    int n_min = 3;
    int n_max = 18;
    uint64_t matchup_games = 99999;
    uint64_t brackets = 100000;
    uint64_t seed = 20261227ULL;
    uint64_t chunk_size = 1000;
    int threads = 0;  // 0 -> hardware_concurrency
    fs::path out_dir = "paper/expanded/controls_out";
};

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --experiment EXP     all | paired | matchups | bracket (default: all)\n"
        << "  --paired-lineups N   lineups per table size N (default: 100000)\n"
        << "  --n-min N            minimum table size for paired (default: 3, >=3)\n"
        << "  --n-max N            maximum table size for paired (default: 18, <=18)\n"
        << "  --matchup-games N    games per 3-player cell, multiple of 3 (default: 99999)\n"
        << "  --brackets N         36-player brackets (default: 100000)\n"
        << "  --seed S             uint64 base seed (default: 20261227)\n"
        << "  --chunk-size C       fixed deterministic chunk size (default: 1000)\n"
        << "  --threads T          worker threads, 0=auto (default: 0)\n"
        << "  --out-dir DIR        output directory (default: paper/expanded/controls_out)\n"
        << "  --help               show this help\n";
}

uint64_t parse_u64(const std::string& val, const char* flag) {
    size_t pos = 0;
    unsigned long long parsed = 0;
    try {
        parsed = std::stoull(val, &pos, 10);
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string("Invalid integer for ") + flag + ": " + val);
    }
    if (pos != val.size()) {
        throw std::invalid_argument(std::string("Trailing chars for ") + flag + ": " + val);
    }
    return static_cast<uint64_t>(parsed);
}

int parse_int(const std::string& val, const char* flag) {
    const uint64_t v = parse_u64(val, flag);
    if (v > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("Integer overflow for ") + flag + ": " + val);
    }
    return static_cast<int>(v);
}

Config parse_args(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + flag);
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--experiment") {
            cfg.experiment = need_val("--experiment");
        } else if (arg == "--paired-lineups") {
            cfg.paired_lineups = parse_u64(need_val("--paired-lineups"), "--paired-lineups");
        } else if (arg == "--n-min") {
            cfg.n_min = parse_int(need_val("--n-min"), "--n-min");
        } else if (arg == "--n-max") {
            cfg.n_max = parse_int(need_val("--n-max"), "--n-max");
        } else if (arg == "--matchup-games") {
            cfg.matchup_games = parse_u64(need_val("--matchup-games"), "--matchup-games");
        } else if (arg == "--brackets") {
            cfg.brackets = parse_u64(need_val("--brackets"), "--brackets");
        } else if (arg == "--seed") {
            cfg.seed = parse_u64(need_val("--seed"), "--seed");
        } else if (arg == "--chunk-size") {
            cfg.chunk_size = parse_u64(need_val("--chunk-size"), "--chunk-size");
        } else if (arg == "--threads") {
            cfg.threads = parse_int(need_val("--threads"), "--threads");
        } else if (arg == "--out-dir") {
            cfg.out_dir = need_val("--out-dir");
        } else {
            throw std::invalid_argument("Unknown option: " + arg);
        }
    }

    if (cfg.experiment != "all" && cfg.experiment != "paired" &&
        cfg.experiment != "matchups" && cfg.experiment != "bracket") {
        throw std::invalid_argument("Invalid --experiment: " + cfg.experiment);
    }
    if (cfg.chunk_size == 0) {
        throw std::invalid_argument("--chunk-size must be > 0");
    }
    if (cfg.n_min < 3 || cfg.n_max > 18 || cfg.n_min > cfg.n_max) {
        throw std::invalid_argument("Require 3 <= --n-min <= --n-max <= 18");
    }
    if (cfg.experiment == "all" || cfg.experiment == "paired") {
        if (cfg.paired_lineups == 0) throw std::invalid_argument("--paired-lineups must be > 0");
    }
    if (cfg.experiment == "all" || cfg.experiment == "matchups") {
        if (cfg.matchup_games == 0 || cfg.matchup_games % 3 != 0) {
            throw std::invalid_argument("--matchup-games must be > 0 and divisible by 3");
        }
    }
    if (cfg.experiment == "all" || cfg.experiment == "bracket") {
        if (cfg.brackets == 0) throw std::invalid_argument("--brackets must be > 0");
    }
    if (cfg.threads < 0) {
        throw std::invalid_argument("--threads must be >= 0");
    }
    if (cfg.threads == 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        cfg.threads = hw > 0 ? static_cast<int>(hw) : 1;
    }
    return cfg;
}

template <typename Fn>
void run_chunks(uint64_t total_chunks, int n_threads, Fn&& fn) {
    const uint64_t workers = std::min<uint64_t>(total_chunks, static_cast<uint64_t>(std::max(1, n_threads)));
    if (workers <= 1) {
        for (uint64_t c = 0; c < total_chunks; ++c) fn(c);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(workers));
    for (uint64_t tid = 0; tid < workers; ++tid) {
        threads.emplace_back([tid, workers, total_chunks, &fn]() {
            for (uint64_t c = tid; c < total_chunks; c += workers) {
                fn(c);
            }
        });
    }
    for (auto& t : threads) t.join();
}

// ---------------------------------------------------------------------------
// Experiment 1: Paired matched-pool comparison (N = n_min..n_max)
// Per-lineup 20-dimensional vector:
//   [0..3]   won[f]        (0/1)
//   [4..7]   ge200[f]      (0/1)
//   [8..11]  loss_ge200[f] (0/1, ge200 && !won)
//   [12..15] score[f]
//   [16..19] exhausted[f]  (0/1)
// ---------------------------------------------------------------------------
constexpr int NF = static_cast<int>(FOCAL_CODES.size());
constexpr int PDIM = 5 * NF;
constexpr int P_WON = 0;
constexpr int P_GE200 = NF;
constexpr int P_LOSS200 = 2 * NF;
constexpr int P_SCORE = 3 * NF;
constexpr int P_EXH = 4 * NF;

struct PairedStats {
    CovAccum<PDIM> cov;
    std::array<uint64_t, NF> wins{};
    std::array<uint64_t, NF> ge200{};
    std::array<uint64_t, NF> loss_ge200{};
    std::array<uint64_t, NF> exhausted{};
    uint64_t any_exhausted_lineups = 0;
    uint64_t winner_lt_200 = 0;

    void merge(const PairedStats& o) noexcept {
        cov.merge(o.cov);
        for (int f = 0; f < NF; ++f) {
            wins[f] += o.wins[f];
            ge200[f] += o.ge200[f];
            loss_ge200[f] += o.loss_ge200[f];
            exhausted[f] += o.exhausted[f];
        }
        any_exhausted_lineups += o.any_exhausted_lineups;
        winner_lt_200 += o.winner_lt_200;
    }
};

void write_paired_policy_rows(std::ofstream& out, const std::string& scope,
                              const PairedStats& st) {
    const double n = static_cast<double>(st.cov.n);
    for (int f = 0; f < NF; ++f) {
        const int code = FOCAL_CODES[f];
        const double win_pct = 100.0 * st.cov.mean[P_WON + f];
        const double win_se_pp = 100.0 * st.cov.se_var(P_WON + f);
        const double ge200_pct = 100.0 * st.cov.mean[P_GE200 + f];
        const double ge200_se_pp = 100.0 * st.cov.se_var(P_GE200 + f);
        const double loss_pct = 100.0 * st.cov.mean[P_LOSS200 + f];
        const double loss_se_pp = 100.0 * st.cov.se_var(P_LOSS200 + f);
        const double cond_pct = (st.ge200[f] > 0)
            ? 100.0 * static_cast<double>(st.wins[f]) / static_cast<double>(st.ge200[f])
            : std::numeric_limits<double>::quiet_NaN();
        const double cond_se_pp = 100.0 * st.cov.se_ratio(P_WON + f, P_GE200 + f);
        const double mean_score = st.cov.mean[P_SCORE + f];
        const double score_se = st.cov.se_var(P_SCORE + f);
        const double exh_pct = 100.0 * static_cast<double>(st.exhausted[f]) / n;
        const double exh_se_pp = 100.0 * st.cov.se_var(P_EXH + f);
        write_csv_row(out, {
            scope, std::to_string(code), policy_label(code), std::to_string(st.cov.n),
            std::to_string(st.wins[f]), std::to_string(st.ge200[f]),
            std::to_string(st.loss_ge200[f]), std::to_string(st.exhausted[f]),
            fmt(win_pct, 6), fmt(win_se_pp, 6),
            fmt(ge200_pct, 6), fmt(ge200_se_pp, 6),
            fmt(loss_pct, 6), fmt(loss_se_pp, 6),
            fmt(cond_pct, 6), fmt(cond_se_pp, 6),
            fmt(mean_score, 6), fmt(score_se, 6),
            fmt(exh_pct, 6), fmt(exh_se_pp, 6),
            std::to_string(st.winner_lt_200),
        });
    }
}

void write_paired_contrast_rows(std::ofstream& out, const std::string& scope,
                                const PairedStats& st) {
    for (const auto& c : CONTRASTS) {
        const int ca = FOCAL_CODES[c.a];
        const int cb = FOCAL_CODES[c.b];
        const double win_diff = 100.0 * (st.cov.mean[P_WON + c.a] - st.cov.mean[P_WON + c.b]);
        const double win_se = 100.0 * st.cov.se_diff(P_WON + c.a, P_WON + c.b);
        const double score_diff = st.cov.mean[P_SCORE + c.a] - st.cov.mean[P_SCORE + c.b];
        const double score_se = st.cov.se_diff(P_SCORE + c.a, P_SCORE + c.b);
        const double ge200_diff = 100.0 * (st.cov.mean[P_GE200 + c.a] - st.cov.mean[P_GE200 + c.b]);
        const double ge200_se = 100.0 * st.cov.se_diff(P_GE200 + c.a, P_GE200 + c.b);
        const double loss_diff = 100.0 * (st.cov.mean[P_LOSS200 + c.a] - st.cov.mean[P_LOSS200 + c.b]);
        const double loss_se = 100.0 * st.cov.se_diff(P_LOSS200 + c.a, P_LOSS200 + c.b);
        const double cond_a = (st.ge200[c.a] > 0)
            ? static_cast<double>(st.wins[c.a]) / static_cast<double>(st.ge200[c.a])
            : std::numeric_limits<double>::quiet_NaN();
        const double cond_b = (st.ge200[c.b] > 0)
            ? static_cast<double>(st.wins[c.b]) / static_cast<double>(st.ge200[c.b])
            : std::numeric_limits<double>::quiet_NaN();
        const double cond_diff = 100.0 * (cond_a - cond_b);
        const double cond_se = 100.0 * st.cov.se_ratio_diff(
            P_WON + c.a, P_GE200 + c.a, P_WON + c.b, P_GE200 + c.b);
        write_csv_row(out, {
            scope, c.name, std::to_string(ca), std::to_string(cb),
            policy_label(ca), policy_label(cb), std::to_string(st.cov.n),
            fmt(win_diff, 6), fmt(win_se, 6),
            fmt(win_diff - Z95 * win_se, 6), fmt(win_diff + Z95 * win_se, 6),
            fmt(score_diff, 6), fmt(score_se, 6),
            fmt(score_diff - Z95 * score_se, 6), fmt(score_diff + Z95 * score_se, 6),
            fmt(ge200_diff, 6), fmt(ge200_se, 6),
            fmt(ge200_diff - Z95 * ge200_se, 6), fmt(ge200_diff + Z95 * ge200_se, 6),
            fmt(loss_diff, 6), fmt(loss_se, 6),
            fmt(loss_diff - Z95 * loss_se, 6), fmt(loss_diff + Z95 * loss_se, 6),
            fmt(cond_diff, 6), fmt(cond_se, 6),
            fmt(cond_diff - Z95 * cond_se, 6), fmt(cond_diff + Z95 * cond_se, 6),
        });
    }
}

void write_paired_exhaustion_row(std::ofstream& out, const std::string& scope,
                                 const PairedStats& st) {
    uint64_t total_exh_games = 0;
    for (int f = 0; f < NF; ++f) total_exh_games += st.exhausted[f];
    const uint64_t total_games = st.cov.n * static_cast<uint64_t>(NF);
    const double exh_pct = 100.0 * static_cast<double>(total_exh_games) / static_cast<double>(total_games);
    double exh_se = 0.0;
    if (st.cov.n >= 2) {
        // Lineup-clustered SE for mean exhaustion across the 4 paired focal replays.
        double m_sum = 0.0;
        for (int f = 0; f < NF; ++f) {
            for (int g = 0; g < NF; ++g) {
                m_sum += st.cov.sym_m2(P_EXH + f, P_EXH + g);
            }
        }
        const double dn = static_cast<double>(st.cov.n);
        const double inv_nf = 1.0 / static_cast<double>(NF);
        exh_se = 100.0 * std::sqrt(std::max(0.0, (m_sum * inv_nf * inv_nf) / (dn * (dn - 1.0))));
    }
    const double any_pct = 100.0 * static_cast<double>(st.any_exhausted_lineups) / static_cast<double>(st.cov.n);
    std::vector<std::string> row = {
        scope, std::to_string(st.cov.n), std::to_string(total_games),
        std::to_string(total_exh_games), fmt(exh_pct, 6), fmt(exh_se, 6),
        std::to_string(st.any_exhausted_lineups), fmt(any_pct, 6),
    };
    for (int f = 0; f < NF; ++f) {
        const double p = 100.0 * static_cast<double>(st.exhausted[f]) / static_cast<double>(st.cov.n);
        row.push_back(fmt(p, 6));
    }
    write_csv_row(out, row);
}

void run_paired(const Config& cfg) {
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t n_sizes = static_cast<uint64_t>(cfg.n_max - cfg.n_min + 1);
    const uint64_t chunks_per_size = (cfg.paired_lineups + cfg.chunk_size - 1) / cfg.chunk_size;
    const uint64_t total_chunks = n_sizes * chunks_per_size;
    std::vector<PairedStats> chunk_stats(static_cast<size_t>(total_chunks));

    run_chunks(total_chunks, cfg.threads, [&](uint64_t cid) {
        const uint64_t size_idx = cid / chunks_per_size;
        const uint64_t local_chunk = cid % chunks_per_size;
        const int n = cfg.n_min + static_cast<int>(size_idx);
        const uint64_t start = local_chunk * cfg.chunk_size;
        const uint64_t end = std::min(cfg.paired_lineups, start + cfg.chunk_size);
        std::mt19937_64 assign_rng(make_seed(cfg.seed, 1, 1, static_cast<uint64_t>(n - 3), 0, local_chunk));

        PairedStats st;
        int lineup[18];
        for (uint64_t i = start; i < end; ++i) {
            for (int s = 0; s < n; ++s) {
                lineup[s] = POOL_CODES[static_cast<size_t>(uniform_below(assign_rng, POOL_CODES.size()))];
            }
            const int focal_seat = static_cast<int>(uniform_below(assign_rng, static_cast<uint64_t>(n)));
            const uint64_t game_seed = make_seed(cfg.seed, 0, 1, static_cast<uint64_t>(n - 3), 0, i);

            std::array<double, PDIM> x{};
            bool any_exh = false;
            for (int f = 0; f < NF; ++f) {
                lineup[focal_seat] = FOCAL_CODES[f];
                Game g(game_seed);
                const int winner = g.play(n, lineup);
                if (winner < 0 || winner >= n) {
                    throw std::runtime_error("Game::play returned invalid winner index in paired run");
                }
                const int w = (winner == focal_seat) ? 1 : 0;
                const int score = g.scores[focal_seat];
                const int ge = (score >= 200) ? 1 : 0;
                const int lg = (ge && !w) ? 1 : 0;
                const int ex = g.exhausted ? 1 : 0;
                if (g.scores[winner] < 200) ++st.winner_lt_200;

                x[P_WON + f] = static_cast<double>(w);
                x[P_GE200 + f] = static_cast<double>(ge);
                x[P_LOSS200 + f] = static_cast<double>(lg);
                x[P_SCORE + f] = static_cast<double>(score);
                x[P_EXH + f] = static_cast<double>(ex);

                st.wins[f] += static_cast<uint64_t>(w);
                st.ge200[f] += static_cast<uint64_t>(ge);
                st.loss_ge200[f] += static_cast<uint64_t>(lg);
                st.exhausted[f] += static_cast<uint64_t>(ex);
                any_exh = any_exh || g.exhausted;
            }
            if (any_exh) ++st.any_exhausted_lineups;
            st.cov.add(x);
        }
        chunk_stats[static_cast<size_t>(cid)] = std::move(st);
    });

    std::vector<PairedStats> by_size(static_cast<size_t>(n_sizes));
    PairedStats agg_3_8, agg_9_18, agg_all;
    for (uint64_t si = 0; si < n_sizes; ++si) {
        const int n = cfg.n_min + static_cast<int>(si);
        for (uint64_t lc = 0; lc < chunks_per_size; ++lc) {
            by_size[static_cast<size_t>(si)].merge(chunk_stats[static_cast<size_t>(si * chunks_per_size + lc)]);
        }
        if (n >= 3 && n <= 8) agg_3_8.merge(by_size[static_cast<size_t>(si)]);
        if (n >= 9 && n <= 18) agg_9_18.merge(by_size[static_cast<size_t>(si)]);
        agg_all.merge(by_size[static_cast<size_t>(si)]);
    }

    // Write per-size policy stats
    {
        std::ofstream out(cfg.out_dir / "controls_paired.csv");
        write_csv_row(out, {
            "size", "focal_code", "policy", "lineups", "wins", "ge200_count",
            "loss_ge200_count", "exhausted_count",
            "win_pct", "win_se_pp", "ge200_pct", "ge200_se_pp",
            "loss_ge200_pct", "loss_ge200_se_pp", "cond_win_ge200_pct", "cond_win_ge200_se_pp",
            "mean_score", "score_se", "exhausted_pct", "exhausted_se_pp", "winner_lt_200"
        });
        for (uint64_t si = 0; si < n_sizes; ++si) {
            write_paired_policy_rows(out, std::to_string(cfg.n_min + static_cast<int>(si)),
                                     by_size[static_cast<size_t>(si)]);
        }
    }

    // Write per-size paired contrasts
    {
        std::ofstream out(cfg.out_dir / "controls_paired_contrasts.csv");
        write_csv_row(out, {
            "size", "contrast", "policy_a_code", "policy_b_code", "policy_a", "policy_b", "lineups",
            "win_diff_pp", "win_diff_se_pp", "win_diff_ci_low", "win_diff_ci_high",
            "score_diff", "score_diff_se", "score_diff_ci_low", "score_diff_ci_high",
            "ge200_diff_pp", "ge200_diff_se_pp", "ge200_diff_ci_low", "ge200_diff_ci_high",
            "loss_ge200_diff_pp", "loss_ge200_diff_se_pp", "loss_ge200_diff_ci_low", "loss_ge200_diff_ci_high",
            "cond_win_diff_pp", "cond_win_diff_se_pp", "cond_win_diff_ci_low", "cond_win_diff_ci_high"
        });
        for (uint64_t si = 0; si < n_sizes; ++si) {
            write_paired_contrast_rows(out, std::to_string(cfg.n_min + static_cast<int>(si)),
                                       by_size[static_cast<size_t>(si)]);
        }
    }

    // Write pooled summaries (3-8, 9-18, 3-18 or present subset)
    {
        std::ofstream out_p(cfg.out_dir / "controls_paired_summary.csv");
        write_csv_row(out_p, {
            "size_group", "focal_code", "policy", "lineups", "wins", "ge200_count",
            "loss_ge200_count", "exhausted_count",
            "win_pct", "win_se_pp", "ge200_pct", "ge200_se_pp",
            "loss_ge200_pct", "loss_ge200_se_pp", "cond_win_ge200_pct", "cond_win_ge200_se_pp",
            "mean_score", "score_se", "exhausted_pct", "exhausted_se_pp", "winner_lt_200"
        });
        std::ofstream out_c(cfg.out_dir / "controls_paired_summary_contrasts.csv");
        write_csv_row(out_c, {
            "size_group", "contrast", "policy_a_code", "policy_b_code", "policy_a", "policy_b", "lineups",
            "win_diff_pp", "win_diff_se_pp", "win_diff_ci_low", "win_diff_ci_high",
            "score_diff", "score_diff_se", "score_diff_ci_low", "score_diff_ci_high",
            "ge200_diff_pp", "ge200_diff_se_pp", "ge200_diff_ci_low", "ge200_diff_ci_high",
            "loss_ge200_diff_pp", "loss_ge200_diff_se_pp", "loss_ge200_diff_ci_low", "loss_ge200_diff_ci_high",
            "cond_win_diff_pp", "cond_win_diff_se_pp", "cond_win_diff_ci_low", "cond_win_diff_ci_high"
        });
        if (agg_3_8.cov.n > 0) {
            write_paired_policy_rows(out_p, "3-8", agg_3_8);
            write_paired_contrast_rows(out_c, "3-8", agg_3_8);
        }
        if (agg_9_18.cov.n > 0) {
            write_paired_policy_rows(out_p, "9-18", agg_9_18);
            write_paired_contrast_rows(out_c, "9-18", agg_9_18);
        }
        if (agg_all.cov.n > 0) {
            const std::string all_label = std::to_string(cfg.n_min) + "-" + std::to_string(cfg.n_max);
            write_paired_policy_rows(out_p, all_label, agg_all);
            write_paired_contrast_rows(out_c, all_label, agg_all);
        }
    }

    // Write exhaustion table by size + pooled windows
    {
        std::ofstream out(cfg.out_dir / "controls_paired_exhaustion.csv");
        std::vector<std::string> hdr = {
            "size", "lineups", "games", "exhausted_games", "exhausted_pct",
            "exhausted_se_pp", "any_exhausted_lineups", "any_exhausted_lineup_pct"
        };
        for (int code : FOCAL_CODES) {
            hdr.push_back("exhausted_pct_" + std::to_string(code));
        }
        write_csv_row(out, hdr);
        for (uint64_t si = 0; si < n_sizes; ++si) {
            write_paired_exhaustion_row(out, std::to_string(cfg.n_min + static_cast<int>(si)),
                                        by_size[static_cast<size_t>(si)]);
        }
        if (agg_3_8.cov.n > 0) write_paired_exhaustion_row(out, "3-8", agg_3_8);
        if (agg_9_18.cov.n > 0) write_paired_exhaustion_row(out, "9-18", agg_9_18);
        if (agg_all.cov.n > 0) {
            write_paired_exhaustion_row(out, std::to_string(cfg.n_min) + "-" + std::to_string(cfg.n_max), agg_all);
        }
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[paired] sizes=" << cfg.n_min << ".." << cfg.n_max
              << " lineups/N=" << cfg.paired_lineups
              << " games=" << (n_sizes * cfg.paired_lineups * NF)
              << " elapsed=" << fmt(secs, 3) << "s\n";
}

// ---------------------------------------------------------------------------
// Experiment 2: Controlled 3-player matchups (4 focal x 3 opponents)
// Per-game vector (dim 6):
//   0: focal win (0/1)
//   1: copy avg win (0 or 0.5)
//   2: focal score
//   3: copy avg score
//   4: focal ge200 (0/1)
//   5: focal loss_ge200 (0/1)
// ---------------------------------------------------------------------------
struct MatchupStats {
    CovAccum<6> cov;
    uint64_t focal_wins = 0;
    uint64_t focal_ge200 = 0;
    uint64_t focal_loss_ge200 = 0;
    uint64_t exhausted = 0;
    uint64_t winner_lt_200 = 0;
    std::array<uint64_t, 3> seat_games{};
    std::array<uint64_t, 3> seat_wins{};

    void merge(const MatchupStats& o) noexcept {
        cov.merge(o.cov);
        focal_wins += o.focal_wins;
        focal_ge200 += o.focal_ge200;
        focal_loss_ge200 += o.focal_loss_ge200;
        exhausted += o.exhausted;
        winner_lt_200 += o.winner_lt_200;
        for (int s = 0; s < 3; ++s) {
            seat_games[s] += o.seat_games[s];
            seat_wins[s] += o.seat_wins[s];
        }
    }
};

void run_matchups(const Config& cfg) {
    const auto t0 = std::chrono::steady_clock::now();
    constexpr uint64_t N_CELLS = FOCAL_CODES.size() * OPPONENT_CODES.size();
    const uint64_t triples_per_cell = cfg.matchup_games / 3;
    // Chunk on triples so every chunk preserves exact 1/3 seat balance.
    const uint64_t triples_per_chunk = std::max<uint64_t>(1, cfg.chunk_size / 3);
    const uint64_t chunks_per_cell = (triples_per_cell + triples_per_chunk - 1) / triples_per_chunk;
    const uint64_t total_chunks = N_CELLS * chunks_per_cell;
    std::vector<MatchupStats> chunk_stats(static_cast<size_t>(total_chunks));

    run_chunks(total_chunks, cfg.threads, [&](uint64_t cid) {
        const uint64_t cell_idx = cid / chunks_per_cell;
        const uint64_t local_chunk = cid % chunks_per_cell;
        const int oi = static_cast<int>(cell_idx / FOCAL_CODES.size());
        const int fi = static_cast<int>(cell_idx % FOCAL_CODES.size());
        const int focal_code = FOCAL_CODES[fi];
        const int opp_code = OPPONENT_CODES[oi];

        const uint64_t t_start = local_chunk * triples_per_chunk;
        const uint64_t t_end = std::min(triples_per_cell, t_start + triples_per_chunk);
        std::mt19937_64 assign_rng(make_seed(cfg.seed, 1, 2, cell_idx, 0, local_chunk));

        MatchupStats st;
        for (uint64_t tr = t_start; tr < t_end; ++tr) {
            std::array<int, 3> seats = {0, 1, 2};
            fisher_yates(seats, assign_rng);
            for (int k = 0; k < 3; ++k) {
                const uint64_t gidx = tr * 3 + static_cast<uint64_t>(k);
                const int focal_seat = seats[k];
                int policies[3] = {opp_code, opp_code, opp_code};
                policies[focal_seat] = focal_code;
                const uint64_t game_seed = make_seed(cfg.seed, 0, 2, cell_idx, 0, gidx);
                Game g(game_seed);
                const int winner = g.play(3, policies);
                if (winner < 0 || winner >= 3) {
                    throw std::runtime_error("Game::play returned invalid winner index in matchup run");
                }
                const int w_f = (winner == focal_seat) ? 1 : 0;
                const double w_c = w_f ? 0.0 : 0.5;
                const double s_f = static_cast<double>(g.scores[focal_seat]);
                const double s_sum = static_cast<double>(g.scores[0] + g.scores[1] + g.scores[2]);
                const double s_c = 0.5 * (s_sum - s_f);
                const int ge = (g.scores[focal_seat] >= 200) ? 1 : 0;
                const int lg = (ge && !w_f) ? 1 : 0;
                if (g.scores[winner] < 200) ++st.winner_lt_200;

                st.cov.add({static_cast<double>(w_f), w_c, s_f, s_c,
                            static_cast<double>(ge), static_cast<double>(lg)});
                st.focal_wins += static_cast<uint64_t>(w_f);
                st.focal_ge200 += static_cast<uint64_t>(ge);
                st.focal_loss_ge200 += static_cast<uint64_t>(lg);
                st.exhausted += g.exhausted ? 1ULL : 0ULL;
                ++st.seat_games[focal_seat];
                st.seat_wins[focal_seat] += static_cast<uint64_t>(w_f);
            }
        }
        chunk_stats[static_cast<size_t>(cid)] = std::move(st);
    });

    std::ofstream out(cfg.out_dir / "controls_matchups.csv");
    write_csv_row(out, {
        "focal_code", "focal_policy", "opponent_code", "opponent_policy", "games",
        "focal_win_pct", "focal_win_se_pp", "copy_win_pct",
        "delta_win_pp", "delta_win_se_pp", "delta_win_ci_low", "delta_win_ci_high",
        "focal_score", "copy_score",
        "delta_score", "delta_score_se", "delta_score_ci_low", "delta_score_ci_high",
        "focal_ge200_pct", "focal_loss_ge200_pct", "cond_win_ge200_pct", "cond_win_ge200_se_pp",
        "seat0_games", "seat1_games", "seat2_games",
        "seat0_win_pct", "seat1_win_pct", "seat2_win_pct",
        "exhausted_games", "exhausted_pct", "winner_lt_200"
    });

    for (uint64_t cell = 0; cell < N_CELLS; ++cell) {
        MatchupStats st;
        for (uint64_t lc = 0; lc < chunks_per_cell; ++lc) {
            st.merge(chunk_stats[static_cast<size_t>(cell * chunks_per_cell + lc)]);
        }
        const int oi = static_cast<int>(cell / FOCAL_CODES.size());
        const int fi = static_cast<int>(cell % FOCAL_CODES.size());
        const int focal_code = FOCAL_CODES[fi];
        const int opp_code = OPPONENT_CODES[oi];
        const double games = static_cast<double>(st.cov.n);

        const double f_win = 100.0 * st.cov.mean[0];
        const double f_win_se = 100.0 * st.cov.se_var(0);
        const double c_win = 100.0 * st.cov.mean[1];
        const double d_win = 100.0 * (st.cov.mean[0] - st.cov.mean[1]);
        const double d_win_se = 100.0 * st.cov.se_diff(0, 1);

        const double f_sc = st.cov.mean[2];
        const double c_sc = st.cov.mean[3];
        const double d_sc = f_sc - c_sc;
        const double d_sc_se = st.cov.se_diff(2, 3);

        const double ge200 = 100.0 * st.cov.mean[4];
        const double loss200 = 100.0 * st.cov.mean[5];
        const double cond = (st.focal_ge200 > 0)
            ? 100.0 * static_cast<double>(st.focal_wins) / static_cast<double>(st.focal_ge200)
            : std::numeric_limits<double>::quiet_NaN();
        const double cond_se = 100.0 * st.cov.se_ratio(0, 4);
        const double exh_pct = 100.0 * static_cast<double>(st.exhausted) / games;

        write_csv_row(out, {
            std::to_string(focal_code), policy_label(focal_code),
            std::to_string(opp_code), policy_label(opp_code),
            std::to_string(st.cov.n),
            fmt(f_win, 6), fmt(f_win_se, 6), fmt(c_win, 6),
            fmt(d_win, 6), fmt(d_win_se, 6),
            fmt(d_win - Z95 * d_win_se, 6), fmt(d_win + Z95 * d_win_se, 6),
            fmt(f_sc, 6), fmt(c_sc, 6),
            fmt(d_sc, 6), fmt(d_sc_se, 6),
            fmt(d_sc - Z95 * d_sc_se, 6), fmt(d_sc + Z95 * d_sc_se, 6),
            fmt(ge200, 6), fmt(loss200, 6), fmt(cond, 6), fmt(cond_se, 6),
            std::to_string(st.seat_games[0]), std::to_string(st.seat_games[1]), std::to_string(st.seat_games[2]),
            fmt(100.0 * static_cast<double>(st.seat_wins[0]) / static_cast<double>(st.seat_games[0]), 6),
            fmt(100.0 * static_cast<double>(st.seat_wins[1]) / static_cast<double>(st.seat_games[1]), 6),
            fmt(100.0 * static_cast<double>(st.seat_wins[2]) / static_cast<double>(st.seat_games[2]), 6),
            std::to_string(st.exhausted), fmt(exh_pct, 6), std::to_string(st.winner_lt_200),
        });
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[matchups] cells=" << N_CELLS
              << " games/cell=" << cfg.matchup_games
              << " total_games=" << (N_CELLS * cfg.matchup_games)
              << " elapsed=" << fmt(secs, 3) << "s\n";
}

// ---------------------------------------------------------------------------
// Experiment 3: 36-player two-stage elimination bracket
// Policies: [402, 25, 26, 227, 230, 326], 6 copies each.
// Cluster unit = 1 full 36-player bracket (delta method matching paper/bracket.py).
// ---------------------------------------------------------------------------
constexpr int NB = static_cast<int>(BRACKET_CODES.size());

struct BracketStats {
    std::array<CovAccum<2>, NB> policy_cov;  // (advance_count in 0..6, win_flag in 0..1)
    std::array<uint64_t, NB> adv_sum{};
    std::array<uint64_t, NB> win_sum{};
    std::array<std::array<uint64_t, BRACKET_COPIES + 1>, NB> copy_hist{};
    uint64_t brackets = 0;
    uint64_t stage1_exhausted_games = 0;
    uint64_t final_exhausted_games = 0;
    uint64_t any_exhausted_brackets = 0;
    uint64_t winner_lt_200 = 0;
    double champion_score_sum = 0.0;

    void merge(const BracketStats& o) noexcept {
        for (int p = 0; p < NB; ++p) {
            policy_cov[p].merge(o.policy_cov[p]);
            adv_sum[p] += o.adv_sum[p];
            win_sum[p] += o.win_sum[p];
            for (int k = 0; k <= BRACKET_COPIES; ++k) copy_hist[p][k] += o.copy_hist[p][k];
        }
        brackets += o.brackets;
        stage1_exhausted_games += o.stage1_exhausted_games;
        final_exhausted_games += o.final_exhausted_games;
        any_exhausted_brackets += o.any_exhausted_brackets;
        winner_lt_200 += o.winner_lt_200;
        champion_score_sum += o.champion_score_sum;
    }
};

void run_bracket(const Config& cfg, double* out_elapsed_s) {
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t total_chunks = (cfg.brackets + cfg.chunk_size - 1) / cfg.chunk_size;
    std::vector<BracketStats> chunk_stats(static_cast<size_t>(total_chunks));

    run_chunks(total_chunks, cfg.threads, [&](uint64_t cid) {
        const uint64_t start = cid * cfg.chunk_size;
        const uint64_t end = std::min(cfg.brackets, start + cfg.chunk_size);
        std::mt19937_64 assign_rng(make_seed(cfg.seed, 1, 3, 0, 0, cid));

        BracketStats st;
        std::array<int, BRACKET_ENTRANTS> entrants{};
        std::array<int, BRACKET_SEATS> finalists{};
        int table_policies[BRACKET_SEATS];

        for (uint64_t b = start; b < end; ++b) {
            for (int p = 0; p < NB; ++p) {
                for (int c = 0; c < BRACKET_COPIES; ++c) {
                    entrants[static_cast<size_t>(p * BRACKET_COPIES + c)] = p;
                }
            }
            fisher_yates(entrants, assign_rng);

            std::array<int, NB> adv{};
            bool any_exh = false;

            for (int t = 0; t < BRACKET_TABLES; ++t) {
                for (int s = 0; s < BRACKET_SEATS; ++s) {
                    table_policies[s] = BRACKET_CODES[static_cast<size_t>(
                        entrants[static_cast<size_t>(t * BRACKET_SEATS + s)])];
                }
                const uint64_t gseed = make_seed(cfg.seed, 0, 3, 0, static_cast<uint64_t>(t), b);
                Game g(gseed);
                const int wseat = g.play(BRACKET_SEATS, table_policies);
                if (wseat < 0 || wseat >= BRACKET_SEATS) {
                    throw std::runtime_error("Game::play returned invalid winner index in bracket Stage 1");
                }
                if (g.scores[wseat] < 200) ++st.winner_lt_200;
                const int wp = entrants[static_cast<size_t>(t * BRACKET_SEATS + wseat)];
                ++adv[static_cast<size_t>(wp)];
                finalists[static_cast<size_t>(t)] = wp;
                if (g.exhausted) {
                    ++st.stage1_exhausted_games;
                    any_exh = true;
                }
            }

            fisher_yates(finalists, assign_rng);
            for (int s = 0; s < BRACKET_SEATS; ++s) {
                table_policies[s] = BRACKET_CODES[static_cast<size_t>(finalists[static_cast<size_t>(s)])];
            }
            const uint64_t fseed = make_seed(cfg.seed, 0, 3, 0, 6, b);
            Game fg(fseed);
            const int fseat = fg.play(BRACKET_SEATS, table_policies);
            if (fseat < 0 || fseat >= BRACKET_SEATS) {
                throw std::runtime_error("Game::play returned invalid winner index in bracket Final");
            }
            if (fg.scores[fseat] < 200) ++st.winner_lt_200;
            const int champ = finalists[static_cast<size_t>(fseat)];
            if (fg.exhausted) {
                ++st.final_exhausted_games;
                any_exh = true;
            }
            if (any_exh) ++st.any_exhausted_brackets;
            st.champion_score_sum += static_cast<double>(fg.scores[fseat]);
            ++st.brackets;

            for (int p = 0; p < NB; ++p) {
                const int a = adv[static_cast<size_t>(p)];
                const int w = (champ == p) ? 1 : 0;
                st.policy_cov[static_cast<size_t>(p)].add({static_cast<double>(a), static_cast<double>(w)});
                st.adv_sum[static_cast<size_t>(p)] += static_cast<uint64_t>(a);
                st.win_sum[static_cast<size_t>(p)] += static_cast<uint64_t>(w);
                ++st.copy_hist[static_cast<size_t>(p)][static_cast<size_t>(a)];
            }
        }
        chunk_stats[static_cast<size_t>(cid)] = std::move(st);
    });

    BracketStats st;
    for (uint64_t cid = 0; cid < total_chunks; ++cid) st.merge(chunk_stats[static_cast<size_t>(cid)]);

    struct Row {
        double title_pct;
        std::vector<std::string> cols;
    };
    std::vector<Row> rows;
    rows.reserve(NB);

    const double n = static_cast<double>(st.brackets);
    const double copies = static_cast<double>(BRACKET_COPIES);
    uint64_t total_adv = 0, total_win = 0;

    for (int p = 0; p < NB; ++p) {
        const auto& cov = st.policy_cov[static_cast<size_t>(p)];
        const uint64_t sa = st.adv_sum[static_cast<size_t>(p)];
        const uint64_t sw = st.win_sum[static_cast<size_t>(p)];
        total_adv += sa;
        total_win += sw;

        const double a_bar = static_cast<double>(sa) / n;
        const double w_bar = static_cast<double>(sw) / n;  // title share
        const double p_adv = a_bar / copies;
        const double p_title = w_bar / copies;
        const double p_cond = (sa > 0) ? (static_cast<double>(sw) / static_cast<double>(sa))
                                       : std::numeric_limits<double>::quiet_NaN();

        const double se_adv = cov.se_var(0) / copies;
        const double se_title = cov.se_var(1) / copies;
        const double se_share = cov.se_var(1);

        // Conditional win rate cluster delta-method SE:
        //   SE(p_cond) = sqrt((n/(n-1)) * sum (w_b - p_cond * a_b)^2) / sum(a_b)
        double se_cond = std::numeric_limits<double>::quiet_NaN();
        double se_sel = std::numeric_limits<double>::quiet_NaN();
        double sel_gap = std::numeric_limits<double>::quiet_NaN();
        if (sa > 0) {
            sel_gap = p_cond - p_adv;
            if (st.brackets >= 2) {
                const double m_aa = cov.sym_m2(0, 0);
                const double m_aw = cov.sym_m2(0, 1);
                const double m_ww = cov.sym_m2(1, 1);
                const double m_cond = std::max(0.0, m_ww - 2.0 * p_cond * m_aw + p_cond * p_cond * m_aa);
                se_cond = std::sqrt((n / (n - 1.0)) * m_cond) / static_cast<double>(sa);

                // Selection gap: P(win final | advance) - P(advance)
                // grad wrt (a_b, w_b): d/da = -p_cond / a_bar - 1/COPIES, d/dw = 1/a_bar
                const double ga = -p_cond / a_bar - 1.0 / copies;
                const double gw = 1.0 / a_bar;
                const double m_sel = std::max(0.0, ga * ga * m_aa + 2.0 * ga * gw * m_aw + gw * gw * m_ww);
                se_sel = std::sqrt(m_sel / (n * (n - 1.0)));
            } else {
                se_cond = 0.0;
                se_sel = 0.0;
            }
        }

        uint64_t present = 0;
        for (int k = 1; k <= BRACKET_COPIES; ++k) present += st.copy_hist[static_cast<size_t>(p)][static_cast<size_t>(k)];
        const double mean_if_present = (present > 0)
            ? static_cast<double>(sa) / static_cast<double>(present)
            : std::numeric_limits<double>::quiet_NaN();

        const int code = BRACKET_CODES[static_cast<size_t>(p)];
        std::vector<std::string> cols = {
            std::to_string(code), policy_label(code),
            std::to_string(st.brackets), std::to_string(BRACKET_COPIES * st.brackets),
            std::to_string(sa), std::to_string(sw),
            fmt(100.0 * p_adv, 6), fmt(100.0 * se_adv, 6),
            fmt(100.0 * p_cond, 6), fmt(100.0 * se_cond, 6),
            fmt(100.0 * p_title, 6), fmt(100.0 * se_title, 6),
            fmt(100.0 * p_adv * p_adv, 6),
            fmt(100.0 * w_bar, 6), fmt(100.0 * se_share, 6),
            fmt(100.0 * sel_gap, 6), fmt(100.0 * se_sel, 6),
            fmt(mean_if_present, 6),
        };
        for (int k = 0; k <= BRACKET_COPIES; ++k) {
            cols.push_back(std::to_string(st.copy_hist[static_cast<size_t>(p)][static_cast<size_t>(k)]));
        }
        rows.push_back({100.0 * p_title, std::move(cols)});
    }

    if (total_adv != static_cast<uint64_t>(BRACKET_TABLES) * st.brackets) {
        throw std::runtime_error("Bracket invariant failed: total_adv != 6 * brackets");
    }
    if (total_win != st.brackets) {
        throw std::runtime_error("Bracket invariant failed: total_win != brackets");
    }

    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
        return a.title_pct > b.title_pct;
    });

    {
        std::ofstream out(cfg.out_dir / "controls_bracket.csv");
        write_csv_row(out, {
            "policy_code", "policy", "brackets", "entrants", "advance_count", "title_count",
            "advance_pct", "advance_se_pp", "cond_win_pct", "cond_win_se_pp",
            "title_pct", "title_se_pp", "naive_sq_pct",
            "title_share_pct", "title_share_se_pp",
            "selection_gap_pp", "selection_gap_se_pp",
            "mean_final_copies_if_present",
            "final_copies_0", "final_copies_1", "final_copies_2",
            "final_copies_3", "final_copies_4", "final_copies_5", "final_copies_6"
        });
        for (const auto& r : rows) write_csv_row(out, r.cols);
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (out_elapsed_s) *out_elapsed_s = secs;

    const uint64_t s1_games = static_cast<uint64_t>(BRACKET_TABLES) * st.brackets;
    const uint64_t f_games = st.brackets;
    {
        std::ofstream out(cfg.out_dir / "controls_bracket_meta.csv");
        write_csv_row(out, {
            "brackets", "total_games", "stage1_games", "final_games",
            "stage1_exhausted_games", "stage1_exhausted_pct",
            "final_exhausted_games", "final_exhausted_pct",
            "any_exhausted_brackets", "any_exhausted_pct",
            "mean_champion_score", "winner_lt_200",
            "seed", "chunk_size", "threads", "elapsed_s"
        });
        write_csv_row(out, {
            std::to_string(st.brackets), std::to_string(s1_games + f_games),
            std::to_string(s1_games), std::to_string(f_games),
            std::to_string(st.stage1_exhausted_games),
            fmt(100.0 * static_cast<double>(st.stage1_exhausted_games) / static_cast<double>(s1_games), 6),
            std::to_string(st.final_exhausted_games),
            fmt(100.0 * static_cast<double>(st.final_exhausted_games) / static_cast<double>(f_games), 6),
            std::to_string(st.any_exhausted_brackets),
            fmt(100.0 * static_cast<double>(st.any_exhausted_brackets) / n, 6),
            fmt(st.champion_score_sum / n, 6),
            std::to_string(st.winner_lt_200),
            std::to_string(cfg.seed), std::to_string(cfg.chunk_size),
            std::to_string(cfg.threads), fmt(secs, 4),
        });
    }

    std::cout << "[bracket] brackets=" << st.brackets
              << " total_games=" << (s1_games + f_games)
              << " stage1_exh=" << fmt(100.0 * static_cast<double>(st.stage1_exhausted_games) / static_cast<double>(s1_games), 3) << "%"
              << " final_exh=" << fmt(100.0 * static_cast<double>(st.final_exhausted_games) / static_cast<double>(f_games), 3) << "%"
              << " elapsed=" << fmt(secs, 3) << "s\n";
}

void write_run_meta(const Config& cfg, double total_elapsed_s) {
    std::ofstream out(cfg.out_dir / "controls_meta.csv");
    write_csv_row(out, {
        "experiment", "seed", "chunk_size", "threads",
        "paired_lineups", "n_min", "n_max",
        "matchup_games", "brackets",
        "pool_codes", "focal_codes", "opponent_codes", "bracket_codes",
        "elapsed_s"
    });
    write_csv_row(out, {
        cfg.experiment, std::to_string(cfg.seed), std::to_string(cfg.chunk_size),
        std::to_string(cfg.threads),
        std::to_string(cfg.paired_lineups), std::to_string(cfg.n_min), std::to_string(cfg.n_max),
        std::to_string(cfg.matchup_games), std::to_string(cfg.brackets),
        join_codes(POOL_CODES.data(), POOL_CODES.size()),
        join_codes(FOCAL_CODES.data(), FOCAL_CODES.size()),
        join_codes(OPPONENT_CODES.data(), OPPONENT_CODES.size()),
        join_codes(BRACKET_CODES.data(), BRACKET_CODES.size()),
        fmt(total_elapsed_s, 4),
    });
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Config cfg = parse_args(argc, argv);
        fs::create_directories(cfg.out_dir);

        const auto t0 = std::chrono::steady_clock::now();
        if (cfg.experiment == "all" || cfg.experiment == "paired") {
            run_paired(cfg);
        }
        if (cfg.experiment == "all" || cfg.experiment == "matchups") {
            run_matchups(cfg);
        }
        if (cfg.experiment == "all" || cfg.experiment == "bracket") {
            double bsecs = 0.0;
            run_bracket(cfg, &bsecs);
        }
        const double total_secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        write_run_meta(cfg, total_secs);
        std::cout << "[done] out_dir=" << cfg.out_dir.string()
                  << " total_elapsed=" << fmt(total_secs, 3) << "s\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
