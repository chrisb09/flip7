#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <vector>

// xoshiro256++ with SplitMix64 initialization and unbiased bounded draws.
struct Stream {
    uint64_t s[4];
    explicit Stream(uint64_t seed) {
        for (auto &v : s) {
            uint64_t z = (seed += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            v = z ^ (z >> 31);
        }
    }
    static uint64_t rot(uint64_t x, int n) { return x << n | x >> (64-n); }
    uint64_t next() {
        auto value = rot(s[0] + s[3], 23) + s[0];
        auto t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rot(s[3], 45);
        return value;
    }
    unsigned bounded(unsigned n) {
        assert(n);
        uint64_t m = (next() >> 32) * n;
        if (unsigned(m) < n)
            while (unsigned(m) < -n % n) m = (next() >> 32) * n;
        return m >> 32;
    }
};

struct Game {
    static constexpr int SC = 19, FREEZE = 20, THREE = 21;
    static constexpr int ALWAYS = 400, COIN = 401, GAIN = 402;
    // c: numbers +SC; 100+c: numbers plain; 200+c: full +SC; 300+c: full plain.
    struct Hand {
        unsigned ranks;
        int sum, add, count;
        bool twice, sc, done, bust, displayed;
        int score() const { return sum * (1 + twice) + add; }
        bool gain() const {
            if (sc) return true;
            int dup = sum + (ranks & 1) - count;
            int safe = 650;
            for (unsigned m = ranks; m; m &= m - 1) {
                int v = __builtin_ctz(m);
                safe -= v*v;
            }
            return (1 + twice)*safe + 30-add + (twice ? 0 : sum)
                + (count == 6 ? 15*(79-count-dup) : 0) >= score()*dup;
        }
    };
    Hand hands[18];
    Stream deck_rng, coin_rng;
    int scores[18], rounds, refills, ties, sevens[18], busts[18], no_turn[18];
    bool exhausted;
    int exhausted_rounds, inert_rounds, capped_rounds;
    // Optional Python fixtures: exact deals and bounded Coin flip choices.
    std::vector<std::vector<int>> shuffles;
    std::vector<int> choices;
    int used_shuffles, used_choices;
    explicit Game(uint64_t seed) : deck_rng(seed), coin_rng(seed ^ 0x8e4516daca652af3ULL) {}

    int play(int count, const int *policies) {
        assert(count >= 3 && count <= 18);
        n = count; policy = policies;
        refills = ties = rounds = exhausted_rounds = inert_rounds = capped_rounds = 0;
        used_shuffles = used_choices = 0;
        exhausted = false;
        for (int i=0; i<n; ++i) {
            scores[i] = sevens[i] = busts[i] = no_turn[i] = 0;
            int code = policy[i];
            assert((code >= ALWAYS && code <= GAIN) || (code >= 1 && code < 400 && code%100));
        }
        left = discarded = 0;
        deck[left++] = 0;
        for (int i=1; i<=21; ++i)
            for (int j=0; j<(i<=12 ? i : i<=18 ? 1 : 3); ++j) deck[left++] = i;
        fixture();
        int first = 0;
        while (++rounds <= 500) {
            seven = -1;
            shown = draws = 0;
            std::fill_n(hands, n, Hand{});
            std::fill_n(dealt, n, false);
            try {
                for (int p=first, k=0; k<n && seven<0; ++k, p=(p+1==n ? 0 : p+1))
                    if (!hands[p].done) draw(p);
                bool more = true;
                while (more && seven<0) {
                    more = false;
                    for (int p=first, k=0; k<n && seven<0; ++k, p=(p+1==n ? 0 : p+1)) {
                        auto &h = hands[p];
                        if (h.done) continue;
                        if (hit(h, policy[p])) {
                            draw(p);
                            more = true;
                        } else h.done = true;
                    }
                }
            } catch (EmptyDeck) {
                // Study convention for the unspecified case: end the round now.
                exhausted = true;
                ++exhausted_rounds;
            }
            assert(left + discarded + shown == 94);
            std::copy_n(table, shown, pile+discarded);
            discarded += shown;
            int top = -1, winner = -1;
            for (int i=0; i<n; ++i) {
                const auto &h = hands[i];
                sevens[i] += (seven == i);
                busts[i] += h.bust;
                no_turn[i] += !dealt[i];
                if (!h.bust) scores[i] += h.score() + 15*(seven == i);
                if (scores[i] > top) { top = scores[i]; winner = i; }
                else if (scores[i] == top) winner = -1;
            }
            if (top >= 200) {
                if (winner >= 0) return winner;
                ++ties;
            }
            first = first+1 == n ? 0 : first+1;
        }
        throw std::runtime_error("500-round game limit");
    }

private:
    struct EmptyDeck {};
    int n, seven, left, discarded, shown, draws;
    const int *policy;
    uint8_t deck[94], pile[94], table[94];
    bool dealt[18];

    void fixture() {
        if (shuffles.empty()) return;
        auto &order = shuffles.at(used_shuffles++);
        assert(int(order.size()) == left);
        int counts[22]{};
        for (int i=0; i<left; ++i) ++counts[deck[i]];
        for (int c : order) {
            assert(c>=0 && c<=21 && counts[c]>0);
            --counts[c];
        }
        std::reverse_copy(order.begin(), order.end(), deck);
    }
    int choose(int count) {
        if (shuffles.empty()) return coin_rng.bounded(count);
        int choice = choices.at(used_choices++);
        assert(choice >= 0 && choice < count);
        return choice;
    }
    bool hit(const Hand &h, int code) {
        if (code < ALWAYS)
            return (h.sc && (code < 100 || (code >= 200 && code < 300))) ||
                   (code < 200 ? h.sum : h.score()) < code%100;
        if (code == COIN)
            return (!h.displayed && !h.ranks && !h.add && !h.twice && !h.sc) || choose(2);
        return code == ALWAYS || h.gain();
    }
    int target(int p, bool spare) {
        int options[18], count = 0, best = -1, value = spare ? 1000 : -1;
        for (int q=0; q<n; ++q) {
            auto &h = hands[q];
            if (q==p || h.done || (spare && h.sc)) continue;
            options[count++] = q;
            int points = h.score();
            if (spare ? points < value : points > value) {
                best = q;
                value = points;
            }
        }
        if (!spare && !hands[p].done) {
            options[count++] = p;
            if (best < 0) best = p;
        }
        return policy[p]==COIN && count ? options[choose(count)] : best;
    }
    void action(int p, int c) {
        int q = target(p, false);
        if (q < 0) return;
        auto &h = hands[q];
        h.displayed = true;
        if (c == FREEZE) { h.done = true; return; }
        int pending[3], cnt=0;
        for (int i=0; i<3 && !h.done && seven<0; ++i) {
            int card = draw(q, true);
            if (card >= FREEZE) pending[cnt++] = card;
        }
        for (int i=0; i<cnt && !h.bust && seven<0; ++i) action(q,pending[i]);
    }
    int draw(int p, bool defer=false) {
        // A shared duplicate can also cycle through repeated SC cancellations.
        // Guard even these nonempty refills, recording the intervention separately.
        if (++draws > 512) {
            ++capped_rounds;
            throw EmptyDeck{};
        }
        if (!left) {
            if (!discarded) throw EmptyDeck{};
            // With only spare SCs and no legal recipient, a refill can loop
            // forever. No further draw can change any player's points.
            if (discarded<=3 && std::all_of(pile,pile+discarded,[](int v){return v==SC;})
                && std::all_of(hands,hands+n,[](const Hand &h){return h.done || h.sc;})) {
                ++inert_rounds;
                throw EmptyDeck{};
            }
            std::copy_n(pile, discarded, deck);
            left = discarded;
            discarded = 0;
            ++refills;
            fixture();
        }
        // Lazy Fisher-Yates: the undealt suffix stays random across rounds.
        int j = shuffles.empty() ? int(deck_rng.bounded(left)) : left-1;
        int c = deck[j];
        deck[j] = deck[--left];
        dealt[p] = true;
        auto &h = hands[p];
        table[shown++] = c;
        if (c<=12) {
            unsigned bit = 1u << c;
            if (!(h.ranks & bit)) {
                h.ranks |= bit;
                h.sum += c;
                if (++h.count == 7) seven = p;
            } else if (h.sc) {
                h.sc = false;
                --shown;
                auto slot = std::find(table,table+shown,SC);
                assert(slot != table+shown);
                *slot = table[--shown];
                pile[discarded++] = SC;
                pile[discarded++] = c;
            } else h.done = h.bust = true;
        } else if (c<18) h.add += (c-12)*2;
        else if (c==18) h.twice = true;
        else if (c==SC) {
            int q = h.sc ? target(p,true) : p;
            if (q<0) pile[discarded++] = table[--shown];
            else hands[q].sc = true;
        } else if (!defer) action(p,c);
        return c;
    }
};
