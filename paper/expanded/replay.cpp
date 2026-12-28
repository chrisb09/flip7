#include "game.hpp"
#include <iostream>

int main() {
    int n, count;
    while (std::cin >> n >> count) {
        Game g(0);
        int codes[18];
        assert(n>=3 && n<=18);
        for (int i=0; i<n; ++i) std::cin >> codes[i];
        g.shuffles.resize(count);
        for (auto &deck : g.shuffles) {
            int size;
            std::cin >> size;
            deck.resize(size);
            for (auto &v : deck) std::cin >> v;
        }
        std::cin >> count;
        g.choices.resize(count);
        for (int &v : g.choices) std::cin >> v;
        int winner = g.play(n,codes);
        assert(g.used_shuffles == int(g.shuffles.size()) && g.used_choices == count);
        std::cout << winner << ' ' << g.rounds << ' ' << g.ties << ' ' << g.refills
                  << ' ' << g.exhausted_rounds << ' ' << g.inert_rounds << ' ' << g.capped_rounds;
        for (int i=0; i<n; ++i)
            std::cout << ' ' << g.scores[i] << ' ' << g.sevens[i] << ' ' << g.busts[i] << ' ' << g.no_turn[i];
        std::cout << '\n';
    }
}
