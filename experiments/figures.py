"""
Figures of the paper, in two steps: `data` computes the plotted values from the results of the experiments and writes
them to results/figures/<name>.txt; `plot` draws <name>.pdf and <name>.png from that text file only.

  locations      positions of the servers and devices of one instance          (needs no experiment)
  dispatching    deadline satisfaction of the dispatching rules                (experiments.dispatching)
  hypervolume    hypervolume as one factor is varied                           (experiments.optimizers, scenarios)
  fronts         example fronts of one instance                                (experiments.optimizers, scenarios)
  convergence    hypervolume against the number of decoded profiles            (experiments.convergence)
  igd            IGD+ in the 16 scenarios                                      (experiments.optimizers, scenarios)

Usage: python -m experiments.figures data|plot|all [name ...]
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymoo.indicators.hv import HV

from dagmec.baselines import OPTIMIZERS
from dagmec.metrics import REFERENCE, bootstrap_ci, nondominated
from experiments import convergence as conv
from experiments.dispatching import APPS, RULES, SERVERS, rates
from experiments.optimizers import cases, quality
from experiments.runner import RESULTS, load
from experiments.scenarios import CENTRE, SEEDS, instance

OUT = RESULTS / "figures"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "xtick.major.size": 3, "ytick.major.size": 3, "axes.grid": True, "grid.color": "#bbbbbb",
    "grid.linestyle": ":", "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.edgecolor": "black",
    "legend.fancybox": False, "legend.framealpha": 1.0, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42})
# colour, marker and line style of every method
STYLE = {"DSMA": ("#D55E00", "s", "-"), "NSGA-II": ("#0072B2", "v", "--"), "NSGA-III": ("#009E73", "^", "-."),
         "hybod": ("#D55E00", "o", "-"), "LSF": ("#009E73", "^", "--"), "EDF": ("#0072B2", "v", "-."),
         "HEFT": ("#CC79A7", "s", ":"), "Sequential": ("#8C6D1F", "D", (0, (5, 1, 1, 1, 1, 1)))}
OURS = ("DSMA", "hybod")


def _fill(method):
    return STYLE[method][0] if method in OURS else "white"


def write(name, comments, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [f"# {c}" for c in comments] + ["# " + " ".join(header)]
    lines += [" ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in row) for row in rows]
    (OUT / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT / f"{name}.txt")


def read(name):
    """Rows of a data file; numbers are converted from the third column on."""
    path = OUT / f"{name}.txt"
    if not path.exists():
        raise SystemExit(f"{path} not found: run `python -m experiments.figures data {name}` first")
    rows = [ln.split() for ln in path.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
    return [tuple(r[:2]) + tuple(v if i == 0 and not _is_number(v) else float(v) for i, v in enumerate(r[2:]))
            for r in rows]


def _is_number(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600)
    plt.close(fig)
    print("drew", OUT / f"{name}.pdf")


def top_legend(fig, ax, ncol):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=ncol, loc="upper center", bbox_to_anchor=(0.5, 1.07), handlelength=2.6,
               columnspacing=1.5)


def sweep_panels(name, panels, methods, ylabel):
    """One line panel per factor with error bars, from rows (panel, x, method, value, low, high, n)."""
    rows = read(name)
    fig, axes = plt.subplots(1, len(panels), figsize=(7.16, 2.15), sharey=True)
    for ax, (panel, label) in zip(axes, panels.items()):
        for m in methods:
            R = [r for r in rows if r[0] == panel and r[2] == m]
            y, lo, hi = (np.array([r[i] for r in R]) for i in (3, 4, 5))
            c, marker, ls = STYLE[m]
            ax.errorbar(range(len(R)), y, yerr=[y - lo, hi - y], color=c, marker=marker, ls=ls, ms=3.8, mfc=_fill(m),
                        mew=0.9, lw=1.0, capsize=1.8, elinewidth=0.7, label=m, zorder=3 if m in OURS else 2)
        ticks = [r[1] for r in rows if r[0] == panel and r[2] == methods[0]]
        ax.set_xticks(range(len(ticks)), [r"$\infty$" if t == "inf" else t for t in ticks])
        ax.set_xlim(-0.35, len(ticks) - 0.65)
        ax.set_ylim(0, 1)
        ax.set_xlabel(label, fontsize=8)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(ylabel)
    top_legend(fig, axes[0], len(methods))
    fig.subplots_adjust(left=0.065, right=0.995, top=0.86, bottom=0.2, wspace=0.08)
    save(fig, name)


# ---------------------------------------------------------------------------------------------------------------
def locations_data():
    apps, servers = instance(CENTRE, SEEDS[0])
    write("locations", [f"node positions (m), centre scenario, seed {SEEDS[0]}"], ["kind", "id", "x", "y"],
          [("server", i, *s.loc) for i, s in servers.items()] + [("device", a, *app.loc) for a, app in enumerate(apps, 1)])


def locations_plot():
    rows = read("locations")
    fig, ax = plt.subplots(figsize=(3.3, 2.75))
    ax.add_patch(plt.Rectangle((0, 0), 100, 100, fill=False, ls="--", lw=0.7, ec="#777777"))
    for kind, label, style in (("device", "IoD (one per application)", dict(marker="o", ms=3.8, mfc="white",
                                                                            color=STYLE["NSGA-II"][0])),
                               ("server", "Edge server", dict(marker="s", ms=6, color=STYLE["DSMA"][0]))):
        ax.plot([r[2] for r in rows if r[0] == kind], [r[3] for r in rows if r[0] == kind], ls="none", label=label, **style)
    for kind, i, x, y in rows:
        if kind == "server":
            ax.annotate(f"$e_{i}$", (x, y), xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax.set(xlim=(-5, 105), ylim=(-5, 105), aspect="equal", xlabel="$x$ (m)", ylabel="$y$ (m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, fontsize=7.5, handletextpad=0.3)
    save(fig, "locations")


# ---------------------------------------------------------------------------------------------------------------
DISPATCHING = {
    "a": [("apps", x, x) for x in APPS], "b": [("servers", x, x) for x in SERVERS],
    "c": [("scenarios", n, x) for n, x in (("N2", 2), ("N4", 4), ("centre", 6), ("Ninf", "inf"))],
    "d": [("scenarios", n, x) for n, x in (("K1", 1), ("centre", 2), ("K4", 4), ("K8", 8))]}


def dispatching_data():
    records, rng, rows = load("dispatching"), np.random.RandomState(0), []
    for panel, points in DISPATCHING.items():
        for sweep, x, tick in points:
            for k, v in rates(records, sweep, x).items():
                rows.append((panel, tick, k, float(v.mean()), *bootstrap_ci(v, rng, np.mean), len(v)))
    write("dispatching", ["deadline satisfaction rate: mean over the instances, 95% bootstrap confidence interval"],
          ["panel", "x", "rule", "mean", "low", "high", "n"], rows)


def dispatching_plot():
    sweep_panels("dispatching", {"a": "(a) Applications $A$", "b": "(b) Edge servers $S$",
                                 "c": r"(c) Sub-channels $N_{\mathrm{ch}}$", "d": r"(d) Cores per server $K_\epsilon$"},
                 RULES, r"$R_{\mathrm{DL}}$")


# ---------------------------------------------------------------------------------------------------------------
HYPERVOLUME = {
    "a": (("A10", 10), ("centre", 20), ("A30", 30), ("A40", 40)), "b": (("K1", 1), ("centre", 2), ("K4", 4), ("K8", 8)),
    "c": (("N2", 2), ("N4", 4), ("centre", 6), ("Ninf", "inf")),
    "d": (("o0", 0), ("centre", "0.1"), ("o0.5", "0.5"), ("o1", 1)), "e": (("d0", 0), ("centre", 1), ("d5", 5), ("d10", 10))}


def hypervolume_data():
    """All fronts of a panel and instance are normalized together; HV divided by 1.1^3. Instances for which no method
    finds a deadline-feasible profile in any scenario of the panel are left out."""
    C, rng, rows = cases(load("optimizers_scenarios")), np.random.RandomState(0), []
    hv = HV(ref_point=np.full(3, REFERENCE))
    for panel, points in HYPERVOLUME.items():
        values = {(n, m): [] for n, _ in points for m in OPTIMIZERS}
        for seed in sorted(set.intersection(*(set(C[n]) for n, _ in points))):
            F = {(n, m): np.array(C[n][seed][m]["front"], float).reshape(-1, 3) for n, m in values}
            union = np.vstack(list(F.values()))
            if not len(union):
                continue
            lo, span = union.min(axis=0), np.ptp(union, axis=0)
            scale = np.where(span > 0, span, 1.0)
            for key, f in F.items():
                values[key].append(float(hv((f - lo) / scale)) / REFERENCE ** 3 if len(f) else 0.0)
        for n, tick in points:
            for m in OPTIMIZERS:
                v = values[(n, m)]
                rows.append((panel, tick, m, float(np.median(v)), *bootstrap_ci(v, rng, np.median), len(v)))
    write("hypervolume", ["hypervolume, normalized per panel and instance: median, 95% bootstrap confidence interval"],
          ["panel", "x", "method", "median", "low", "high", "n"], rows)


def hypervolume_plot():
    sweep_panels("hypervolume", {"a": "(a) Applications $A$", "b": r"(b) Cores per server $K_\epsilon$",
                                 "c": r"(c) Sub-channels $N_{\mathrm{ch}}$", "d": r"(d) Output ratio $\rho_o$",
                                 "e": r"(e) Signalling delay $\delta$ (ms)"}, OPTIMIZERS, "Normalized HV")


# ---------------------------------------------------------------------------------------------------------------
VIEWS = {"E-C": (0, 1), "E-T": (0, 2), "C-T": (1, 2)}


def fronts_data():
    """Centre scenario, the instance whose hypervolume gain over NSGA-II is the median gain."""
    case = cases(load("optimizers_scenarios"))["centre"]
    Q = quality(case)
    gain = dict(zip(case, Q["DSMA"][0] - Q["NSGA-II"][0]))
    median = np.median(list(gain.values()))
    complete = [s for s, d in case.items() if all(d[m]["front"] for m in OPTIMIZERS)]
    seed = min(complete, key=lambda s: (abs(gain[s] - median), s))
    rows = []
    for view, (i, j) in VIEWS.items():
        for m in OPTIMIZERS:
            F = nondominated(case[seed][m]["front"])
            F = F[np.lexsort((F[:, j], F[:, i]))]
            best = np.inf
            for p in F:                                                  # points not dominated in these two objectives
                if p[j] < best:
                    best = p[j]
                    rows.append((view, m, *map(float, p)))
    write("fronts", [f"centre scenario, seed {seed}: front points that are not dominated in the two objectives of the view"],
          ["view", "method", "energy_J", "cost", "makespan_s"], rows)


def fronts_plot():
    rows = read("fronts")
    label = {"E": "Energy $E$ (J)", "C": r"Cost $C$ (\$)", "T": "Makespan $T$ (s)"}
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3))
    for ax, (view, (i, j)) in zip(axes, VIEWS.items()):
        for m in OPTIMIZERS:
            P = np.array([r[2:] for r in rows if r[:2] == (view, m)])[:, [i, j]]
            c, marker, ls = STYLE[m]
            shown = np.unique(np.linspace(0, len(P) - 1, min(len(P), 12)).round().astype(int))
            ax.plot(P[:, 0], P[:, 1], drawstyle="steps-post", color=c, ls=ls, lw=0.9, marker=marker, ms=3.2, mfc="white",
                    mew=0.9, markevery=list(shown), label=m, zorder=3 if m in OURS else 2)
        ax.set(xlabel=label[view[0]], ylabel=label[view[2]])
    top_legend(fig, axes[0], 3)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.18, wspace=0.38)
    save(fig, "fronts")


# ---------------------------------------------------------------------------------------------------------------
def convergence_data():
    records, rows = load("convergence"), []
    for name in conv.NAMES:
        for m, v in conv.curves(records, name).items():
            q25, median, q75 = np.percentile(v, [25, 50, 75], axis=0)
            rows += [(name, m, k, float(median[i]), float(q25[i]), float(q75[i])) for i, k in enumerate(conv.CHECKPOINTS)]
    write("convergence", ["hypervolume after k decoded profiles: median and quartiles over the instances"],
          ["scenario", "method", "k", "median", "q25", "q75"], rows)


def convergence_plot():
    rows = read("convergence")
    titles = {"centre": "(a) 20 applications (centre scenario)", "A40": "(b) 40 applications"}
    shift = {"DSMA": 1.0, "NSGA-II": 0.92, "NSGA-III": 1.08}              # keeps the error bars apart
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True)
    for ax, (name, title) in zip(axes, titles.items()):
        for m in OPTIMIZERS:
            k, y, lo, hi = np.array([r[2:] for r in rows if r[:2] == (name, m)]).T
            c, marker, ls = STYLE[m]
            ax.plot(k, y, color=c, ls=ls, lw=1.1)
            i = [int(np.argmin(np.abs(k - x))) for x in (100, 300, 1000, 3000, 10000)]
            i = [x for x in i if hi[x] > 0]
            ax.errorbar(k[i] * shift[m], y[i], yerr=[y[i] - lo[i], hi[i] - y[i]], fmt=marker, ms=3.8, color=c,
                        mfc=_fill(m), mew=0.9, capsize=1.8, elinewidth=0.7, zorder=3)
            ax.plot([], [], color=c, ls=ls, lw=1.1, marker=marker, ms=3.8, mfc=_fill(m), mew=0.9, label=m)
        ax.set_xscale("log")
        ax.set(xlim=(40, 12500), ylim=(0, 1), xlabel="Decoded profiles $k$", title=title)
    axes[0].set_ylabel("Normalized HV")
    top_legend(fig, axes[0], 3)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.82, bottom=0.18, wspace=0.08)
    save(fig, "convergence")


# ---------------------------------------------------------------------------------------------------------------
IGD = {"Default": {"centre": "default"}, "Load": {"A10": "$A$=10", "A30": "$A$=30", "A40": "$A$=40"},
       "Cores": {"K1": "$K$=1", "K4": "$K$=4", "K8": "$K$=8"},
       "Sub-channels": {"N2": r"$N_{\mathrm{ch}}$=2", "N4": r"$N_{\mathrm{ch}}$=4", "Ninf": r"$N_{\mathrm{ch}}$=$\infty$"},
       "Outputs": {"o0": r"$\rho_o$=0", "o0.5": r"$\rho_o$=0.5", "o1": r"$\rho_o$=1"},
       "Signalling": {"d0": r"$\delta$=0", "d5": r"$\delta$=5", "d10": r"$\delta$=10"}}


def igd_data():
    C, rng, rows = cases(load("optimizers_scenarios")), np.random.RandomState(0), []
    for group in IGD.values():
        for n in group:
            Q = quality(C[n])
            for m in OPTIMIZERS:
                v = Q[m][1][np.isfinite(Q[m][1])]
                rows.append((n, m, float(np.median(v)), *bootstrap_ci(v, rng, np.median), len(v)))
    write("igd", ["IGD+ to the best known front: median over the n instances with a feasible front, 95% bootstrap "
                  "confidence interval"], ["scenario", "method", "median", "low", "high", "n"], rows)


def igd_plot():
    rows = {r[:2]: r[2:5] for r in read("igd")}
    hatch = {"DSMA": None, "NSGA-II": "////", "NSGA-III": "...."}
    fig, ax = plt.subplots(figsize=(7.16, 2.5))
    width, base = 0.27, 1e-3
    ticks, labels, x = [], [], 0.0
    for title, group in IGD.items():
        if x:
            ax.axvline(x - 0.75, color="black", lw=0.5, zorder=0)
        ax.text(x + (len(group) - 1) / 2, 1.02, title, ha="center", fontsize=8, transform=ax.get_xaxis_transform())
        for n, label in group.items():
            for i, m in enumerate(OPTIMIZERS):
                y, lo, hi = rows[(n, m)]
                c, at = STYLE[m][0], x + (i - 1) * width
                ax.bar(at, y - base, width, bottom=base, color=_fill(m), edgecolor=c, hatch=hatch[m], lw=0.8,
                       label=m if not ticks else None, zorder=2)
                ax.errorbar(at, y, yerr=[[y - lo], [hi - y]], color="black", elinewidth=0.6, capsize=1.2, zorder=3)
            ticks.append(x)
            labels.append(label)
            x += 1
        x += 0.5
    ax.set_yscale("log")
    ax.set(ylim=(base, 0.5), xlim=(-0.6, x - 0.9), ylabel="IGD+ (log scale)")
    ax.set_xticks(ticks, labels, fontsize=7, rotation=40, ha="right", rotation_mode="anchor")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.12))
    save(fig, "igd")


FIGURES = {"locations": (locations_data, locations_plot), "dispatching": (dispatching_data, dispatching_plot),
           "hypervolume": (hypervolume_data, hypervolume_plot), "fronts": (fronts_data, fronts_plot),
           "convergence": (convergence_data, convergence_plot), "igd": (igd_data, igd_plot)}


def main(args):
    step = args[0]
    for name in args[1:] or FIGURES:
        data, plot = FIGURES[name]
        if step in ("data", "all"):
            data()
        if step in ("plot", "all"):
            plot()


if __name__ == "__main__":
    main(sys.argv[1:])
