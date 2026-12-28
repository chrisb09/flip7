// Rows are whole-game independent blocks, retaining dependence between seats.
#include "game.hpp"
#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>
#include <thread>

namespace {
constexpr int blocks = 200, sizes = 16;
using Count = uint64_t;
struct Cell {
    Count appearances=0, wins=0, points=0, reach=0, rounds=0, busts=0, sevens=0, skipped=0;
    Count affected=0, affected_wins=0;
};
struct Block {
    Cell cells[104];
    Count games=0, exhausted=0, dry_rounds=0, inert_rounds=0, capped=0, rounds=0, refills=0, ties=0;
};
Block results[sizes][blocks];

void run(Block &b, int n, int families, Count games, Count seed) {
    Stream seats(seed);
    Game game(seed ^ 0x7920b261c45d883fULL);
    b.games = games;
    int ids[18], policies[18];
    for (Count i=0; i<games; ++i) {
        for (int j=0; j<n; ++j) {
            int id = seats.bounded(26*families);
            ids[j] = id;
            policies[j] = 100*(id/26) + 15 + id%26;
        }
        int winner = game.play(n, policies);
        b.exhausted += game.exhausted;
        b.dry_rounds += game.exhausted_rounds;
        b.inert_rounds += game.inert_rounds;
        b.capped += game.capped_rounds;
        assert(game.scores[winner]>=200);
        b.refills += game.refills;
        b.ties += game.ties;
        b.rounds += game.rounds;
        for (int j=0; j<n; ++j) {
            auto &c = b.cells[ids[j]];
            ++c.appearances;
            c.wins += j==winner;
            c.points += game.scores[j];
            c.reach += game.scores[j]>=200;
            c.rounds += game.rounds;
            c.busts += game.busts[j];
            c.sevens += game.sevens[j];
            c.skipped += game.no_turn[j];
            c.affected += game.exhausted;
            c.affected_wins += game.exhausted && j==winner;
        }
    }
}
}

int main(int argc, char **argv) {
    if (argc != 6) {
        std::cerr << "usage: sweep FAMILIES(1|4) SEATS_PER_SIZE SEED THREADS OUTPUT_PREFIX\n";
        return 2;
    }
    int families=std::stoi(argv[1]), threads=std::stoi(argv[4]);
    Count total=std::stoull(argv[2]), seed=std::stoull(argv[3]);
    assert((families==1 || families==4) && total>=18*blocks && threads>=1 && threads<=128);
    std::string prefix=argv[5];
    std::ofstream out(prefix+".csv"), diag(prefix+"_diagnostics.csv");
    out.exceptions(std::ios::badbit | std::ios::failbit);
    diag.exceptions(std::ios::badbit | std::ios::failbit);
    out << "players,block,policy,appearances,wins,points,reach,rounds,busts,sevens,skipped,affected,affected_wins\n";
    diag << "players,block,games,exhausted,dry_rounds,inert_rounds,capped_rounds,rounds,refills,ties\n";
    auto start = std::chrono::steady_clock::now();
    Count played = 0;
    for (int n=3; n<=18; ++n) {
        Count games = (total+n-1)/n;
        played += games;
        std::atomic<int> next{0};
        std::vector<std::thread> pool;
        for (int t=0; t<threads; ++t) pool.emplace_back([&]{
            for (int k; (k=next++)<blocks;) {
                Count g = games*(k+1)/blocks-games*k/blocks;
                run(results[n-3][k],n,families,g,seed+n*blocks+k);
            }
        });
        for (auto &t:pool) t.join();
        Count dry=0;
        for (int k=0; k<blocks; ++k) {
            auto &b = results[n-3][k];
            dry += b.exhausted;
            Count apps=0, wins=0;
            for (int j=0; j<families*26; ++j) {
                const auto &c=b.cells[j];
                apps+=c.appearances; wins+=c.wins;
                out << n << ',' << k << ',' << 100*(j/26)+15+j%26 << ',' << c.appearances
                    << ',' << c.wins << ',' << c.points << ',' << c.reach << ',' << c.rounds
                    << ',' << c.busts << ',' << c.sevens << ',' << c.skipped << ',' << c.affected
                    << ',' << c.affected_wins << '\n';
            }
            assert(apps==b.games*n && wins==b.games);
            diag << n << ',' << k << ',' << b.games << ',' << b.exhausted << ',' << b.dry_rounds
                 << ',' << b.inert_rounds << ',' << b.capped << ',' << b.rounds << ',' << b.refills << ',' << b.ties << '\n';
        }
        out.flush(); diag.flush();
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        std::cout << n << " players: " << games << " games, " << dry
                  << " exhausted, cumulative " << played << " games in " << sec << "s\n" << std::flush;
    }
}
