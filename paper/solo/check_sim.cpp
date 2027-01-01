// Independent check: draw actual cards with the existing multiplayer engine.
// Access only its per-card mechanics; Game::play requires 3 or more players.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#define private public
#include "../expanded/game.hpp"
#undef private

namespace {
constexpr int N=2000000;
const int seat=24;
using Deck=std::vector<int>;
std::vector<uint8_t> policy(16*4096*64);
int rank_index[8192];

void fresh(Game &g,const Deck &d) {
    g.n=1; g.policy=&seat; g.hands[0]={}; g.seven=-1;
    g.discarded=g.shown=g.draws=0;
    g.left=d.size();
    std::copy(d.begin(),d.end(),g.deck);
}
int score(const Game &g) {
    return g.hands[0].bust ? 0 : g.hands[0].score()+15*(g.seven==0);
}
bool optimal_hit(const Game &g) {
    const auto &h=g.hands[0];
    int b=0,t=3,u=0;
    for (int i=0;i<g.shown;++i) {
        int c=g.table[i];
        if (c>=13 && c<=18) b|=1<<(c-13);
        if (c==Game::THREE) --t;
    }
    for (int i=0;i<g.discarded;++i) u+=g.pile[i]<=12;
    int j=g.discarded-u+h.sc;
    int state=(j*j+2*u+h.sc)*4096+rank_index[h.ranks];
    return policy.at(state*64+b)&(1<<t);
}

void fixtures() {
    Game g(1);
    g.shuffles.resize(1); // deterministic top-of-stack draws
    const int T=Game::THREE,F=Game::FREEZE,S=Game::SC;
    auto verify=[&](Deck order,int draws,int points,bool frozen,bool bust) {
        std::reverse(order.begin(),order.end());
        fresh(g,order);
        do g.draw(0); while (!g.hands[0].done && g.seven<0 && g.left);
        assert(g.draws==draws && score(g)==points && g.hands[0].bust==bust);
        assert((g.hands[0].done && !g.hands[0].bust)==frozen);
    };
    verify({10,F,2},2,10,true,false);
    verify({10,T,F,10,2},4,0,false,true);
    verify({10,T,F,2,3},5,15,true,false);
    verify({10,T,F,T,2,3},5,12,true,false);
    verify({10,T,T,F,2,T,3,4,5,6,13},11,32,true,false);
    verify({10,S,T,10,10,2},5,0,false,true);
    verify({10,S,T,S,10,2},6,12,false,false);
    verify({1,2,3,4,5,6,T,T,7,9},9,43,false,false);
}

struct Stats {
    double sum=0,sq=0,n=0;
    void add(double d) { sum+=d; sq+=d*d; ++n; }
    void print() const {
        assert(n>1);
        std::cout<<','<<sum/n<<','<<std::sqrt((sq-sum*sum/n)/(n-1)/n);
    }
};
} // namespace

int main() {
    fixtures();
    std::ifstream input("optimal.bin",std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(policy.data()),policy.size()))
        throw std::runtime_error("Run solve --check first");
    int idx=0;
    for (int m=0;m<8192;m++) if (__builtin_popcount(m)<7) rank_index[m]=idx++;
    Game g(20270102);
    Deck deck;
    for (int i=0;i<=21;++i)
        deck.insert(deck.end(),i==0 ? 1 : i<=12 ? i : i<=18 ? 1 : 3,i);
    assert(deck.size()==94);
    // On each three-card prefix, force the next decision to draw.
    // Compare stopping after this cascade with optimal play thereafter.
    for (Deck prefix:{Deck{1,11,12},Deck{7,8,9},Deck{1,10,12},Deck{6,8,9}}) {
        auto d=deck;
        Game::Hand initial{};
        for (int n:prefix) {
            d.erase(std::find(d.begin(),d.end(),n));
            initial.ranks|=1u<<n; initial.sum+=n; ++initial.count;
        }
        Stats one,optimal;
        for (int i=0;i<N;++i) {
            fresh(g,d); g.hands[0]=initial;
            g.draw(0);
            one.add(score(g)-initial.sum);
            while (!g.hands[0].done && g.seven<0 && optimal_hit(g)) g.draw(0);
            optimal.add(score(g)-initial.sum);
        }
        std::cerr<<prefix[0]<<'/'<<prefix[1]<<'/'<<prefix[2]<<" one turn "
                 <<one.sum/N<<" optimal continuation "<<optimal.sum/N<<'\n';
    }
    std::cout<<std::setprecision(12)
             <<"rule,cutoff,override,rounds,points,points_se,survival,survival_se,seven,seven_se,"
               "overrides,conditional_bust,conditional_bust_se\n";
    for (int code:{-1,Game::ALWAYS,Game::GAIN,23,24,25,26,27,123,124,125,126,127,
                   223,224,225,226,227,323,324,325,326,327}) {
        Stats points,valid,seven,risk;
        const auto &h=g.hands[0];
        for (int i=0;i<N;++i) {
            fresh(g,deck);
            bool override_used=false;
            while (!h.done && g.seven<0 && (code==-1 ? optimal_hit(g) : g.hit(h,code))) {
                if (code==24 && h.sc && h.sum>=24) override_used=true;
                g.draw(0);
            }
            if (override_used) risk.add(h.bust);
            points.add(score(g)); valid.add(!h.bust); seven.add(g.seven==0);
            assert(g.left+g.shown+g.discarded==94 && g.draws<=25);
        }
        bool fixed=code>0 && code<Game::ALWAYS;
        std::cout<<(code==-1?"optimal":code==Game::ALWAYS?"always":code==Game::GAIN?"legacy":
                   code<200?"numbers":"full")<<','<<(fixed?code%100:0)<<','
                 <<(fixed && code%200<100)<<','<<N;
        points.print(); valid.print(); seven.print();
        std::cout<<','<<risk.n;
        if (risk.n) risk.print(); else std::cout<<",,";
        std::cout<<'\n';
    }
}
