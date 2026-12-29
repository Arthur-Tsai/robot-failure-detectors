"""Draw the figures of the report from numbers.json (run reproduce_report.py first).

    python make_figures.py [output folder]      # default: ../results/figures
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
FIG = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results" / "figures"
N = json.loads((HERE / "numbers.json").read_text(encoding="utf-8"))
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RAMP = ["#0e3d7e", "#338ced", "#9dc8f7"]
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": AXIS, "axes.linewidth": .7, "xtick.color": INK2,
    "ytick.color": INK2, "axes.labelcolor": INK2, "text.color": INK, "pdf.fonttype": 42, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False})


def err(v):
    return [[v[0] - v[1]], [v[2] - v[0]]]


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=.02, metadata={"CreationDate": None})
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=.02, dpi=200)
    plt.close(fig)


def overview():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.15), gridspec_kw={"width_ratios": [1.12, 1], "wspace": .24})
    a.set(xlim=(0, 10), ylim=(0, 5.2))
    a.axis("off")
    a.set_title("(a) Which pairs of attempts are compared", loc="left")
    xs = [4.0, 5.75, 7.5, 9.25]
    for x, t in zip(xs, ("Task", "Scene", "Cutoff", "Motion")):
        a.text(x, 4.72, t, ha="center", va="center", color=INK2)
    rows = [("Pooled", "RQ1", 0), ("Same task", "RQ1, RQ2", 1), ("Same scene", "RQ2, RQ4", 2), ("Similar motion", "RQ3", 4)]
    for i, (name, rq, k) in enumerate(rows):
        y = 3.75 - i * 1.12
        a.text(0, y + .02, name, va="center", fontweight="bold")
        a.text(0, y - .42, rq, va="center", color=INK2, fontsize=7)
        fixed = {0: (0, 0, 1, 0), 1: (1, 0, 1, 0), 2: (1, 1, 1, 0), 4: (1, 1, 1, 1)}[k]
        for x, f in zip(xs, fixed):
            a.add_patch(FancyBboxPatch((x - .68, y - .36), 1.36, .62, boxstyle="round,pad=0,rounding_size=.12",
                                       fc=BLUE if f else "white", ec=BLUE if f else AXIS, lw=.8))
            a.text(x, y - .06, ("similar" if x == xs[3] else "same") if f else "varies", ha="center", va="center", color="white" if f else INK2, fontsize=7.5)
    b.set_title("(b) Same detectors, stricter pairs (step 250)", loc="left")
    w = .25
    for j, (key, lab) in enumerate((("same task", "same task"), ("all pairs", "+ same scene"), ("similar path", "+ similar motion"))):
        for i, d in enumerate(("STAC-Single", "ActProbe", "SAFE-LSTM")):
            v = N[f"{d}, Mid, {key}"]
            x = i + (j - 1) * (w + .025)
            b.bar(x, v[0] - 50, w, bottom=50, color=RAMP[j], label=lab if i == 0 else None, zorder=2)
            b.errorbar(x, v[0], yerr=err(v), color=INK, lw=.7, zorder=3)
            b.text(x, v[2] + .8, f"{v[0]:.1f}", ha="center", fontsize=7)
    b.axhline(50, color=INK2, lw=.8, ls=(0, (4, 3)))
    b.text(2.47, 49.3, "chance", color=INK2, fontsize=7, ha="right", va="top")
    b.set(xticks=range(3), ylim=(45, 98), yticks=(50, 60, 70, 80, 90), ylabel="AUROC (points)")
    b.set_xticklabels(("STAC-Single", "ActProbe", "SAFE-LSTM"), color=INK)
    b.set_xlim(-.5, 2.5)
    b.yaxis.grid(True, color=GRID, lw=.6)
    b.set_axisbelow(True)
    b.legend(ncol=3, loc="upper center", handlelength=1, columnspacing=1.2, borderpad=0, borderaxespad=0)
    save(fig, "overview")


def fusion():
    fig, axes = plt.subplots(2, 1, figsize=(3.3, 2.05), gridspec_kw={"hspace": .2})

    def box(a, x, y, w, h, text, fc="white", ec=AXIS, col=INK):
        a.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=.1", fc=fc, ec=ec, lw=.8, zorder=2))
        a.text(x + w / 2, y - .02, text, ha="center", va="center", fontsize=7, color=col, zorder=3)

    def arrow(a, p, q, col=INK2):
        a.annotate("", q, p, arrowprops={"arrowstyle": "-|>", "color": col, "lw": .8, "mutation_scale": 6, "shrinkA": 0, "shrinkB": 0})

    for a, gated in zip(axes, (False, True)):
        a.set(xlim=(0, 10), ylim=(0, 3.1))
        a.axis("off")
        a.set_title("(b) Gated: GF4, GF7" if gated else "(a) Concatenation: M4, M7", loc="left", pad=1, fontsize=8)
        ys = (2.65, 1.72, .5)
        for y, t in zip(ys, ("Action chunk", "Proprioception", "Image features")):
            vis = y == .5
            box(a, 0, y, 2.85, .72, t, fc="#fdeee6" if vis else "#eaf3fd", ec=ORANGE if vis else BLUE)
            if vis and gated:
                arrow(a, (2.85, y), (3.5, y), ORANGE)
                box(a, 3.5, y, 1.1, .72, "gate", ec=ORANGE)
                arrow(a, (4.6, y), (5.2, y), ORANGE)
            else:
                arrow(a, (2.85, y), (5.2, y), ORANGE if vis else BLUE)
        if gated:
            for y in ys[:2]:
                a.plot([4.05], [y], marker="o", ms=2.5, color=BLUE, zorder=4)
            a.plot([4.05, 4.05], [ys[0], 1.2], color=BLUE, lw=.8)
            arrow(a, (4.05, 1.2), (4.05, .86), BLUE)
        box(a, 5.2, 1.57, 1.35, 2.8, "concat")
        arrow(a, (6.55, 1.57), (7.05, 1.57))
        box(a, 7.05, 1.57, 1.15, .8, "LSTM")
        arrow(a, (8.2, 1.57), (8.75, 1.57))
        box(a, 8.75, 1.57, 1.2, .8, "risk", fc=INK2, ec=INK2, col="white")
    save(fig, "fusion")


def time_curve():
    fig, a = plt.subplots(figsize=(3.2, 1.55))
    keys = [(s, next(v for k, v in N.items() if k.startswith(f"STAC-Single, same scene, step {s},"))) for s in (50, 80, 130, 180, 250)]
    x = [k for k, _ in keys]
    a.fill_between(x, [v[1] for _, v in keys], [v[2] for _, v in keys], color=BLUE, alpha=.15, lw=0)
    a.plot(x, [v[0] for _, v in keys], color=BLUE, lw=1.6, marker="o", ms=4.5, mec="white", mew=.8)
    for s, v in keys:
        a.text(s, v[2] + 1.2, f"{v[0]:.1f}", ha="center", fontsize=7.5)
    a.axhline(50, color=INK2, lw=.8, ls=(0, (4, 3)))
    a.text(262, 48.6, "chance", color=INK2, fontsize=7, ha="right", va="top")
    a.set(xlabel="Environment step", ylabel="AUROC (points)", ylim=(43, 88), xlim=(38, 263), xticks=x)
    a.set_xticklabels(["50", "80", "130\n(Early)", "180", "250\n(Mid)"])
    a.yaxis.grid(True, color=GRID, lw=.6)
    a.set_axisbelow(True)
    save(fig, "time_curve")


def vision():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.35), gridspec_kw={"width_ratios": [1, 1.5], "wspace": .74})
    a.set_title("(a) Each input alone and combined (step 250)", loc="left", x=-.42)
    lev = [("Action", "M1, Mid (LSTM)"), ("Proprioception", "M2, Mid (LSTM)"), ("Vision", "M3, Mid (LSTM)"),
           ("Action + prop. (M4)", "M4, Mid (LSTM)"), ("All three (M7)", "M7, Mid (LSTM)"),
           ("M7, later frames swapped", None)]
    for i, (lab, key) in enumerate(lev):
        y = len(lev) - i
        if key:
            v = N[key]
            a.errorbar(v[0], y, xerr=err(v), color=BLUE, lw=1.3, marker="o", ms=5, mec="white", mew=.7)
        else:
            m = N["M7, Mid (LSTM)"][0] + N["frame swap in M7, Mid: swapped - original"][0]
            v = [m, m, m]
            a.plot(m, y, marker="o", ms=5, mfc="white", mec=BLUE, mew=1.2)
        a.text(84, y, f"{v[0]:.1f}", va="center", ha="right", fontsize=7.5)
    a.axvline(50, color=INK2, lw=.8, ls=(0, (4, 3)))
    a.set(yticks=range(len(lev), 0, -1), xlim=(48, 84), ylim=(.4, len(lev) + .6), xlabel="AUROC (points), dashed: chance")
    a.set_yticklabels([s for s, _ in lev], color=INK)
    b.set_title("(b) Change when vision is added", loc="left", x=-.46)
    d = [("Step 130, concatenation", "M7 - M4, Early", BLUE), ("Step 250, concatenation", "M7 - M4, Mid", BLUE),
         ("Step 250, gated fusion", "GF7 - GF4 (true labels)", BLUE),
         ("Step 250, gated, 100 epochs", "GF7 - GF4, 100 % of training scenes", BLUE),
         ("Step 250, gated, 25% of scenes", "GF7 - GF4, 25 % of training scenes", BLUE),
         ("Step 130, logistic regression", "M7 - M4, Early (logistic regression)", AQUA),
         ("Step 250, logistic regression", "M7 - M4, Mid (logistic regression)", AQUA),
         (r"$\pi_{0.5}$, step 130, concatenation", "pi0.5, step 130, M7 - M4", ORANGE),
         (r"$\pi_{0.5}$, step 250, concatenation", "pi0.5, step 250, M7 - M4", ORANGE)]
    for i, (lab, key, col) in enumerate(d):
        y, v = len(d) - i, N[key]
        b.errorbar(v[0], y, xerr=err(v), color=col, lw=1.3, marker={BLUE: "o", AQUA: "s", ORANGE: "D"}[col], ms=4.6, mec="white", mew=.7)
        b.text(35.5, y, f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]".replace("-", "\u2212"), va="center", ha="right", fontsize=7.5)
    b.axvline(0, color=INK2, lw=.8)
    b.set(yticks=range(len(d), 0, -1), xlim=(-21, 36), ylim=(.4, len(d) + .6), xticks=(-20, -10, 0, 10), xlabel="Difference in AUROC (points)")
    b.set_yticklabels([s for s, *_ in d], color=INK)
    for ax in (a, b):
        ax.xaxis.grid(True, color=GRID, lw=.6)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
    save(fig, "vision")


if __name__ == "__main__":
    overview()
    fusion()
    time_curve()
    vision()
    print("figures written to", FIG)
