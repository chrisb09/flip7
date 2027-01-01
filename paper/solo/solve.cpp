// One fresh deck, one active player. See README.md for the factorization.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {
#ifdef EXTENDED
using Real = long double;
#else
using Real = double;
#endif

// Expose only the category of each card first. A group draws its entire
// quota before resolving its own actions, ahead of any older siblings.
// The unrevealed order of the 88 ordinary cards stays uniform.
struct Schedule {
    Real freeze[8]{}, free[4][8]{};
    void visit(int n, int f, int t, int quota, std::string group,
               std::string pending, int k, Real p) {
        if (!quota) {
            pending = group + pending;
            if (pending.empty()) { free[t][k] += p; return; }
            if (pending.front() == 'F') { freeze[k] += p; return; }
            pending.erase(0, 1);
            group.clear();
            quota = 3;
        }
        const Real unit = p / (n + f + t);
        visit(n-1, f, t, quota-1, group, pending, k+1, n*unit);
        if (f) visit(n, f-1, t, quota-1, group+'F', pending, k, f*unit);
        if (t) visit(n, f, t-1, quota-1, group+'T', pending, k, t*unit);
    }
};

// For t remaining triples, one decision uses at most 1+2t ordinary
// cards. Cache P^i V_t for 0 <= i <= 2t, and P^i S for i=0,...,6.
// P is a single *ordinary* draw with bust and seven absorbing.
constexpr int at[] = {0, 7, 12, 15, 16};
using Row = std::array<Real, 23>;
struct Mix {
    Real freeze[8]{}, resume[4]{};
};
Mix weights[89][4];
void setup(int freezes=3) {
    for (int n=70; n<=88; ++n) for (int t=0; t<=3; ++t) {
        Schedule s;
        s.visit(n, freezes, t, 1, "", "", 0, 1);
        auto &w = weights[n][t];
        Real total=0;
        for (int i=0; i<=7; ++i) {
            total += w.freeze[i] = s.freeze[i];
            for (int r=0; r<=t; ++r) {
                if (i==1+2*(t-r)) total += w.resume[r] = s.free[r][i];
                else assert(s.free[r][i]==0);
            }
        }
        assert(std::abs(total-1)<1e-12 && w.freeze[7]==0);
    }
}

struct Numbers {
    int count=0, sum=0, squares=0, dup=0;
    std::vector<std::pair<int,int>> next; // mask index (or -1 for seven), multiplicity
};
struct Bonus {
    int count=0, add=0, mult=1;
    std::vector<int> next;
};
enum Metric { Points, Survive, Seven, ProtectedStop };
enum Rule { NumbersOnly, Full, Always, LegacyGain, ResolvedGain, Optimal, ForceSC };

struct Solver {
    std::array<Numbers,4096> numbers;
    std::array<Bonus,64> bonus;
    int index[8192]{};
    // A bit per remaining triple count records the score-maximizing
    // action for the later evaluations of other metrics under that policy.
    static constexpr int size = 4096*64;
    std::vector<uint8_t> choices = std::vector<uint8_t>(16*size);
    Rule rule;
    int cutoff;
    bool protect;
    std::ofstream hands;
    Real worst_gain=1000;
    int start_triples=3;

    Solver() {
        int idx=0;
        for (int m=0; m<8192; ++m)
            if (__builtin_popcount(m)<7) index[m]=idx++;
        assert(idx==4096);
        for (int m=0; m<8192; ++m) {
            if (__builtin_popcount(m)>=7) continue;
            auto &a=numbers[index[m]];
            a.count=__builtin_popcount(m);
            for (int v=0; v<=12; ++v) {
                int w=std::max(v,1);
                if (m & (1<<v)) {
                    a.sum+=v; a.squares+=v*v; a.dup+=w-1;
                } else a.next.emplace_back(a.count==6 ? -1 : index[m|(1<<v)],w);
            }
        }
        for (int b=0; b<64; ++b) {
            auto &a=bonus[b];
            a.count=__builtin_popcount(b);
            a.mult=1+(b>>5);
            for (int i=0; i<6; ++i) {
                if (!(b & (1<<i))) a.next.push_back(b|(1<<i));
                else if (i<5) a.add+=2*(i+1);
            }
        }
    }

    using Layer = std::unique_ptr<Row[]>;
    Real evaluate(Metric metric) {
        // Descending j and u: only the next SC layer and the just
        // computed unprotected layer at u+1 can still be needed.
        Layer shield[4], used;
        for (int j=3; j>=0; --j) {
            for (int u=j; u>=0; --u) {
                Layer incoming=std::move(shield[u]);
                for (int h=(u<j); h>=0; --h) {
                    // The preceding unprotected row is read only when h=1.
                    Layer layer=(!h && used) ? std::move(used) : Layer(new Row[size]);
                    int scslot=j*j+2*u+h;
                    assert(scslot<16 && (j==3 || incoming) && (!h || used));
                    for (int mi=4095; mi>=0; --mi) {
                        const auto &a=numbers[mi];
                        if (a.dup<u) continue;
                        for (int b=63; b>=0; --b) {
                            const auto &z=bonus[b];
                            int id=mi*64+b;
                            int score=a.sum*z.mult+z.add;
                            int n=88-a.count-z.count-j-u;
                            int dup=a.dup-u;
                            assert(n>=70 && n<=88);
                            Row next{};
                            auto add=[&](const Row &values,int weight) {
                                for (int i=0;i<23;++i) next[i]+=weight*values[i];
                            };
                            if (a.count==6) {
                                int safe=79-a.count-a.dup;
                                int reward=metric==Points ? safe*(score+15)+z.mult*(650-a.squares)
                                                        : metric==ProtectedStop ? 0 : safe;
                                next.fill(reward);
                            } else {
                                for (auto [rank,w]:a.next) add(layer[rank*64+b],w);
                            }
                            for (int mod:z.next) add(layer[mi*64+mod],1);
                            if (j<3) add(incoming[id],3-j);
                            if (dup && h) add(used[id],dup);
                            // Unprotected bust has zero value for all metrics.
                            for (auto &v:next) v*=Real(1)/n;
                            auto &row=layer[id];
                            for (int i=0;i<5;++i)
                                for (int r=1;r<(i==4 ? 7 : at[i+1]-at[i]);++r)
                                    row[at[i]+r]=next[at[i]+r-1];
                            Real stop=metric==Points ? score : metric==Survive ? 1 :
                                      metric==ProtectedStop ? h : 0;
                            // A forced Freeze is not a voluntary protected stop.
                            row[16]=metric==ProtectedStop ? 0 : stop;
                            auto &bits=choices[scslot*size+id];
                            if (metric==Points) bits=0;
                            for (int t=0;t<=3;++t) {
                                const auto &w=weights[n][t];
                                Real draw=w.freeze[0]*row[16];
                                for (int k=1;k<=2*t;++k) draw+=w.freeze[k]*next[16+k-1];
                                Real once=draw;
                                for (int r=0;r<=t;++r) {
                                    draw+=w.resume[r]*next[at[r]+2*(t-r)];
                                    once+=w.resume[r]*next[16+2*(t-r)];
                                }
                                if (metric==Points) {
                                    bool hit=false;
                                    switch (rule) {
                                        case Always: hit=true; break;
                                        case NumbersOnly: hit=a.sum<cutoff || (protect && h); break;
                                        case Full: hit=score<cutoff || (protect && h); break;
                                        case LegacyGain:
                                            hit=h || z.mult*(650-a.squares)+30-z.add+
                                                (z.mult==1 ? a.sum : 0)+
                                                (a.count==6 ? 15*(79-a.count-a.dup) : 0)>=score*a.dup;
                                            break;
                                        // Treat roundoff-sized differences as ties and draw.
                                        case ResolvedGain: hit=once-stop>=-1e-12; break;
                                        case ForceSC: hit=h || draw-stop>=-1e-12; break;
                                        case Optimal: hit=draw-stop>=-1e-12; break;
                                    }
                                    if (hit) bits|=1<<t;
                                    if (rule==Optimal) {
                                        if (h) worst_gain=std::min(worst_gain,draw-stop);
                                        if (t==3 && !j && !b && mi && hands.is_open())
                                            hands<<mi<<','<<once-stop<<','<<draw-stop<<'\n';
                                    }
                                }
                                row[at[t]]=(bits & (1<<t)) ? draw : stop;
                            }
                        }
                    }
                    if (h) shield[u]=std::move(layer);
                    else used=std::move(layer);
                }
            }
        }
        return used[0][at[start_triples]];
    }
};
} // namespace

int main(int argc,char **argv) {
    Solver s;
    if (argc==2 && std::string(argv[1])=="--check") {
        setup(0);
        s.start_triples=0;
        s.rule=Optimal;
        auto base=s.evaluate(Points);
        assert(std::abs(base-22.250403414)<1e-9);
        s.rule=NumbersOnly; s.cutoff=25; s.protect=true;
        assert(std::abs(s.evaluate(Points)-22.15287)<0.000005);
        setup();
        s.start_triples=3;
        s.rule=Optimal;
        s.worst_gain=1000;
        auto full=s.evaluate(Points);
        std::cout<<std::setprecision(16)<<"Reduced "<<base<<" full "<<full
                 <<" minimum protected draw advantage "<<s.worst_gain<<'\n';
        std::ofstream out("optimal.bin",std::ios::binary);
        out.write(reinterpret_cast<const char*>(s.choices.data()),s.choices.size());
        out.close();
        return out ? 0 : 1;
    }
    if (argc!=1) return 1;
    setup();
    s.hands.open("hands.csv");
    if (!s.hands) return 1;
    s.hands<<"index,one_turn,optimal_draw_gain\n"<<std::setprecision(15);
    std::cout<<"rule,cutoff,override,points,survival,seven,protected_stop\n"<<std::setprecision(15);
    auto run=[&](Rule rule,const char *label,int cutoff=0,bool protect=false) {
        s.rule=rule; s.cutoff=cutoff; s.protect=protect;
        auto score=s.evaluate(Points);
        std::cout<<label<<','<<cutoff<<','<<protect<<','<<score;
        if (!cutoff || (cutoff>=22 && cutoff<=29)) {
            std::cout<<','<<s.evaluate(Survive)<<','<<s.evaluate(Seven)<<',';
            if (rule==NumbersOnly && !protect) std::cout<<s.evaluate(ProtectedStop);
        } else std::cout<<",,,";
        std::cout<<std::endl;
    };
    run(Optimal,"optimal");
    s.hands.close();
    if (!s.hands) return 1;
    std::cerr<<"Minimum protected draw advantage: "<<s.worst_gain<<'\n';
    run(ForceSC,"force_sc");
    run(ResolvedGain,"resolved");
    run(LegacyGain,"legacy");
    run(Always,"always");
    for (int i=15;i<=40;++i) for (bool sc:{true,false}) {
        run(NumbersOnly,"numbers",i,sc);
        run(Full,"full",i,sc);
    }
    return std::cout ? 0 : 1;
}
