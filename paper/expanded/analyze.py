"""Check block counts, estimate win-rate contrasts, and build paper exhibits."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run import EXPERIMENTS, ROOT


N = np.arange(3, 19)
C = np.arange(15, 41)
GROUPS = {"3-8": N <= 8, "9-18": N > 8, "3-18": N >= 3}
LABELS = ["Number-only +SC", "Number-only plain", "Full +SC", "Full plain"]
INK, SEA, RUST, SLATE = "#17344a", "#006e77", "#b7471c", "#697b89"


def load(folder, name, pilot):
    families, seats, seed = EXPERIMENTS[name]
    codes = np.concatenate([C+100*i for i in range(families)])
    diag = pd.read_csv(folder / f"{name}_diagnostics.csv").set_index(["players", "block"])
    cells = pd.read_csv(folder / (name + (".csv" if pilot else ".csv.gz")))
    cells = cells.set_index(["players", "block", "policy"])
    assert diag.index.equals(pd.MultiIndex.from_product([N, range(200)]))
    assert cells.index.equals(pd.MultiIndex.from_product([N, range(200), codes]))
    if not pilot:
        meta = json.loads((folder / f"{name}.json").read_text())
        assert meta["seed"] == seed and meta["games"] == diag.games.sum()
        for file, digest in meta["sha256"].items():
            assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest() == digest
        assert np.array_equal(diag.games.groupby(level=0).sum(), (seats+N-1)//N)
    sums = cells.groupby(level=[0, 1]).sum()
    sizes = sums.index.get_level_values(0)
    for metric, expected in {
        "appearances": diag.games*sizes, "wins": diag.games, "rounds": diag.rounds*sizes,
        "affected": diag.exhausted*sizes, "affected_wins": diag.exhausted,
    }.items():
        assert sums[metric].equals(expected), metric
    assert (cells.wins <= cells.reach).all() and (cells.reach <= cells.appearances).all()
    assert (sums.sevens <= diag.rounds).all()
    assert (diag.dry_rounds >= diag.inert_rounds+diag.capped_rounds).all()
    diag = diag.groupby(level=0).sum()
    diag["empty_rounds"] = diag.dry_rounds-diag.inert_rounds-diag.capped_rounds
    diag["affected_pct"] = 100*diag.exhausted/diag.games
    data = {col: arr.to_numpy().reshape(len(N), 200, -1) for col, arr in cells.items()}
    return data, diag


def summarize(data, blocks):
    a = {key: values[:, blocks, :].sum(axis=1) for key, values in data.items()}
    x = a["appearances"]
    win = 100*a["wins"]/x
    # Linearize each ratio within size. Subtract paired residuals before
    # squaring, retaining covariance among the policies in each block.
    r = (100*data["wins"][:, blocks, :] - win[:, None, :]*data["appearances"][:, blocks, :])
    r = r / x[:, None, :] * np.sqrt(r.shape[1]/(r.shape[1]-1))
    stats = dict(appearances=x, win=win, se=np.sqrt((r*r).sum(axis=1)),
                 points=a["points"]/x, reach=100*a["reach"]/x,
                 loss=100*(a["reach"]-a["wins"])/x,
                 seven=100*a["sevens"]/a["rounds"], bust=100*a["busts"]/a["rounds"],
                 clean=100*(a["wins"]-a["affected_wins"])/(x-a["affected"]),
                 affected=100*a["affected"]/x)
    return stats, r


def contrast(label, group, stats, residuals, left, right):
    mask = GROUPS[group]
    def select(metric, index):
        return metric[np.arange(len(N)), ..., index][mask]
    delta = select(residuals, left)-select(residuals, right)
    se = np.sqrt((delta**2).sum())/mask.sum()
    a, b = [select(stats["win"], v).mean() for v in (left, right)]
    clean = (select(stats["clean"], left)-select(stats["clean"], right)).mean()
    return dict(sample=label, sizes=group, win=a, reference=b, gap=a-b, se=se,
                lo=a-b-1.96*se, hi=a-b+1.96*se, clean_gap=clean)


def rows(path, lines):
    path.write_text("".join(" & ".join(line)+r" \\"+"\n" for line in lines))


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", pad_inches=.04,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def fit_rules(train, fixed, split, chosen):
    """Fit on number-only blocks 0–99, then freeze the rules for both sweeps."""
    slope, intercept = np.polyfit(N, C[chosen], 1)
    print(f"Cutoff regression: {intercept:.8f} + {slope:.8f} N")
    # Score the actual integer decisions. Ties keep the first (a,d,cap).
    candidates = ((a, d, cap) for a in range(20, 29) for d in range(1, 7)
                  for cap in range(25, 41))

    def score(params):
        a, d, cap = params
        indices = np.minimum(cap, a+N//d) - C[0]
        return train["win"][np.arange(len(N)), indices].mean()

    a, d, cap = max(candidates, key=score)
    print(f"Capped rule: min({cap}, {a} + floor(N/{d}))")
    return {
        f"Fixed {C[fixed]}": np.full_like(N, C[fixed]),
        r"$22+N$": 22+N,
        r"$24+\lfloor N/3\rfloor$": 24+N//3,
        "Two ranges": C[split],
        "Rounded regression": np.floor(intercept+slope*N+.5).astype(int),
        "Capped rule": np.minimum(cap, a+N//d),
        "By size": C[chosen],
    }


def evaluate_rules(out, name, test, test_r, rules):
    # A size-dependent policy uses one existing cutoff at each N. Only the
    # focal decision varies; the other seats still sample the original pool.
    fixed = next(iter(rules.values()))
    lines, estimates, details = [], [], []
    for label, cutoffs in rules.items():
        assert np.isin(cutoffs, C).all()
        idx = cutoffs-C[0]
        d = contrast(label, "3-18", test, test_r, idx, fixed-C[0])
        vs_capped = contrast(label, "3-18", test, test_r, idx, rules["Capped rule"]-C[0])
        sizes = pd.DataFrame(dict(players=N, rule=label, cutoff=cutoffs))
        for key in ("win", "bust", "points", "reach", "seven"):
            sizes[key] = test[key][np.arange(len(N)), idx]
        assert np.isclose(sizes.win.mean(), d["win"])
        details.append(sizes)
        estimates.append(dict(**d, bust=sizes.bust.mean(), points=sizes.points.mean(),
                              vs_capped=vs_capped["gap"], vs_capped_lo=vs_capped["lo"],
                              vs_capped_hi=vs_capped["hi"]))
        lines.append([label, f'{sizes.bust.mean():.2f}', f'{d["win"]:.3f}',
                      f'${d["gap"]:+.3f}\\pm{1.96*d["se"]:.3f}$' if d["se"] else "---"])
    pd.DataFrame(estimates).to_csv(out/f"{name}_rules.csv", index=False, float_format="%.8f")
    curves = pd.concat(details)
    curves.to_csv(out/f"{name}_rules_by_size.csv", index=False, float_format="%.8f")
    if name != "numbers":
        return
    rows(out/"rules_rows.tex", lines)
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 2.95), sharex=True, layout="constrained")
    for label, color, style in [(r"$22+N$", RUST, ":"), (r"$24+\lfloor N/3\rfloor$", INK, "--"),
                                ("Capped rule", SEA, "-")]:
        values = curves[curves.rule == label]
        axes[0].plot(N, values.win-details[0].win, style, color=color, label=label)
        axes[1].plot(N, values.bust, style, color=color)
    axes[0].axhline(0, color=SLATE, lw=.7, zorder=0)
    axes[0].legend(loc="lower center", bbox_to_anchor=(.5, 1), frameon=False,
                   ncol=3, fontsize=7, columnspacing=1.1)
    axes[0].set_ylabel(f"Win vs. {fixed[0]} (pp)")
    axes[1].set(xticks=N, xlabel="Players at start of game", ylabel="Busts (%)")
    axes[1].tick_params(labelsize=7)
    save(fig, out/"risk.pdf")


def plots(out, name, stats):
    if name == "families":
        fig, ax = plt.subplots(figsize=(3.45, 2.45), layout="constrained")
        for i, color in enumerate([SEA, SEA, RUST, RUST]):
            ax.plot(C, stats["win"].mean(axis=0).reshape(4,26)[i], color=color,
                    ls="--" if i%2 else "-", label=LABELS[i])
        ax.legend(ncol=2, loc="lower center", frameon=False, fontsize=6.7,
                  bbox_to_anchor=(.5, 1), columnspacing=1.2)
        ax.set(xlabel="Cutoff", ylabel="Win rate (%)", xticks=C[::5])
        save(fig, out/"families.pdf")
        return
    fig, axes = plt.subplots(3, 1, figsize=(3.45, 3.2), sharex=True, layout="constrained")
    for ax, key, label in zip(axes, ["points", "reach", "win"], ["Points", "Reach 200 (%)", "Win (%)"]):
        for group, color, style in [("3-8", INK, "--"), ("3-18", SEA, "-"), ("9-18", RUST, ":")]:
            curve = stats[key][GROUPS[group]].mean(axis=0)
            ax.plot(C, curve, color=color, ls=style, label=group.replace("-", "–"))
            i = curve.argmax()
            ax.plot(C[i], curve[i], "o", ms=4, color=color)
        ax.set_ylabel(label)
    axes[0].legend(ncol=3, loc="lower center", frameon=False, bbox_to_anchor=(.5, 1))
    axes[-1].set(xlabel="Number-only cutoff (+SC)", xticks=C[::5])
    save(fig, out/"objectives.pdf")

    fig, ax = plt.subplots(figsize=(3.45, 3.25), layout="constrained")
    ax.grid(False)
    gap = stats["win"].max(axis=1)[:,None]-stats["win"]
    im = ax.imshow(gap.T, origin="lower", aspect="auto", interpolation="nearest",
                   extent=(2.5,18.5,14.5,40.5), cmap="viridis_r", vmin=0, vmax=2)
    ax.plot(N, C[gap.argmin(axis=1)], "o", color=INK, ms=3, label="Observed maximum")
    ax.set(xticks=N, yticks=C[::5], xlabel="Players", ylabel="Number-only cutoff (+SC)")
    ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=ax, location="top", shrink=.92, extend="max",
                 label="Win-rate shortfall from size maximum (pp)")
    save(fig, out/"by_size.pdf")


def study(folder, out, name, pilot=False, rules=None):
    data, diag = load(folder, name, pilot)
    stats, residuals = summarize(data, slice(None))
    train, _ = summarize(data, slice(100))
    test, test_r = summarize(data, slice(100, 200))
    nf = EXPERIMENTS[name][0]
    index = pd.MultiIndex.from_product([N, LABELS[:nf], C], names=["players","family","cutoff"])
    df = pd.DataFrame({k: v.ravel() for k,v in stats.items()}, index=index)
    df.to_csv(out/f"{name}_cells.csv", float_format="%.8f")
    diag.to_csv(out/f"{name}_sizes.csv", float_format="%.8f")
    print(name, "exposure range", df.appearances.min(), df.appearances.max(),
          "largest change without affected games (pp)", abs(df.win-df.clean).max())
    print(diag.loc[diag.exhausted > 0].to_string())
    print("Totals:", diag.sum().drop("affected_pct").to_dict())
    plots(out, name, stats)
    comparisons, lines, averages = [], [], []
    selected = {}
    for group, mask in GROUPS.items():
        means = {k:v[mask].mean(axis=0) for k,v in stats.items()}
        means["se"] = np.sqrt((stats["se"][mask]**2).sum(axis=0))/mask.sum()
        means["conditional"] = 100*means["win"]/means["reach"]
        frame = pd.DataFrame(means, index=index.droplevel(0).unique())
        frame.insert(0, "sizes", group)
        averages.append(frame)
        print(group, "observed leaders", {k:frame[k].idxmax() for k in ("points","reach","win")})
        fixed = [i*26+train["win"][mask,i*26:(i+1)*26].mean(axis=0).argmax() for i in range(nf)]
        if nf == 1:
            selected[group] = fixed[0]
            for a,b in [(26,25),(26,27),(27,28),(28,29)]:
                comparisons.append(contrast(f"all {a}-{b}", group, stats, residuals, a-15, b-15))
            chosen = train["win"].argmax(axis=1)
            print("Training cutoffs:", C[chosen[mask]])
            for label, candidate in [(str(C[fixed[0]]),fixed[0]), ("By size",chosen)]:
                ref = 26-15 if label != "By size" else fixed[0]
                d = contrast("test "+label, group, test, test_r, candidate, ref)
                comparisons.append(d)
            lines.append([group.replace("-","--"),str(C[fixed[0]]),f'{d["reference"]:.3f}',
                          f'{d["win"]:.3f}',f'${d["gap"]:+.3f}\\pm{1.96*d["se"]:.3f}$'])
        else:
            for i, v in enumerate(fixed):
                d = contrast(f"test {LABELS[i]} {C[v%26]}", group, test, test_r, v, fixed[0])
                comparisons.append(d)
                if group == "3-18":
                    lines.append([LABELS[i], str(C[v%26]), f'{d["win"]:.3f}',
                                  f'${d["gap"]:+.3f}\\pm{1.96*d["se"]:.3f}$' if i else "---"])
            for i, j in [(0,1),(2,3),(0,2),(1,3)]:
                comparisons.append(contrast(f"test {i}-{j}",group,test,test_r,fixed[i],fixed[j]))
    if nf == 1:
        split = np.where(N <= 8, selected["3-8"], selected["9-18"])
        comparisons.append(contrast("test two ranges vs fixed", "3-18", test, test_r,
                                    split, selected["3-18"]))
        comparisons.append(contrast("test by size vs two ranges", "3-18", test, test_r,
                                    chosen, split))
        rules = fit_rules(train, selected["3-18"], split, chosen)
    if rules is not None:
        evaluate_rules(out, name, test, test_r, rules)
    pd.concat(averages).to_csv(out/f"{name}_means.csv", float_format="%.8f")
    contrasts = pd.DataFrame(comparisons)
    contrasts.to_csv(out/f"{name}_contrasts.csv",index=False,float_format="%.8f")
    print(contrasts.round(5).to_string(index=False))
    rows(out/f"{name}_rows.tex",lines)
    if nf == 1:
        pd.DataFrame(dict(players=N, selected=C[chosen],
                          held_out_win=test["win"][np.arange(len(N)),chosen])).to_csv(
                              out/"numbers_by_size.csv", index=False, float_format="%.8f")
        matrix = []
        for i, n in enumerate(N):
            c = rules["Capped rule"][i]
            row = [str(n), str(C[stats["win"][i].argmax()]), str(c)]
            for key, digits in (("win", 3), ("bust", 2)):
                rate = test[key][i,c-C[0]]
                gap = rate-test[key][i,selected["3-18"]]
                row.extend([f"{rate:.{digits}f}", f"${gap:+.{digits}f}$" if gap else "0"])
            matrix.append(row + [f"{diag.loc[n,'exhausted']:,}"])
        rows(out/"matrix_rows.tex",matrix)
    return rules


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"data")
    parser.add_argument("--out", type=Path, default=ROOT/"results")
    parser.add_argument("--pilot", action="store_true", help="read uncompressed small test samples")
    args = parser.parse_args()
    if args.pilot and args.out.resolve() == ROOT/"results":
        parser.error("Use a separate --out directory for pilot results")
    args.out.mkdir(exist_ok=True, parents=True)
    mpl.rcParams.update({"font.size":8, "pdf.fonttype":42, "text.color":INK, "axes.labelcolor":INK,
                         "axes.spines.right":False, "axes.spines.top":False, "axes.grid":True,
                         "axes.axisbelow":True, "grid.color":"#dce6ea", "grid.linewidth":.5})
    rules = study(args.data, args.out, "numbers", args.pilot)
    study(args.data, args.out, "families", args.pilot, rules)
