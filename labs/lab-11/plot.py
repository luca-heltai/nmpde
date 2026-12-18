"""Plot one lab-11 run. Run in the directory containing the CSV files."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter

styles = {
    "P1-P1": ("#7854ab", "o"),
    "P1-D0": ("#00796c", "s"),
    "P2-D0": ("#c44919", "^"),
    "P2-D1": ("#1757a2", "x"),
}


def read(name):
    return np.genfromtxt(name, delimiter=",", names=True, dtype=None, encoding="utf-8")


def save(fig, name):
    fig.savefig(name, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(name)


def trends(table, fields, name):
    fig, axes = plt.subplots(1, len(fields), figsize=(5 * len(fields), 3.8),
                             squeeze=False, layout="constrained")
    for ax, (field, title) in zip(axes[0], fields):
        zeros = []
        for pair, (color, marker) in styles.items():
            rows = table[table["pair"] == pair]
            y = rows[field]
            if np.all(np.isnan(y)):
                continue
            if np.all(y == 0):
                zeros.append(pair)
                continue
            ax.loglog(rows["N"], y, color=color, marker=marker, label=pair,
                      fillstyle="none", markersize=7, linewidth=1.4)
        ax.set_xticks(np.unique(table["N"]), labels=np.unique(table["N"]))
        ax.xaxis.set_minor_locator(plt.NullLocator())
        if field == "beta":
            # Resolve the small differences between the positive constants.
            positive = table[field][table[field] > 0]
            lo, hi = positive.min(), positive.max()
            if hi > lo:
                ax.set_ylim(lo - 0.1 * (hi-lo), hi + 0.1 * (hi-lo))
                ax.set_yticks(np.linspace(lo, hi, 5))
                ax.yaxis.set_minor_locator(plt.NullLocator())
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        if zeros:
            ax.set_xlabel("Intervals N\n" + ", ".join(zeros) + " = 0 (off log scale)")
        else:
            ax.set_xlabel("Intervals N")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", which="both", alpha=0.16)
        ax.legend(frameon=False, fontsize=9)
    save(fig, name)


def profiles(data, n, fields, name):
    fig, axes = plt.subplots(len(fields), 4, figsize=(12, 2.35 * len(fields)),
                             squeeze=False, layout="constrained")
    for col, (pair, (color, _)) in enumerate(styles.items()):
        rows = data[(data["pair"] == pair) & (data["N"] == n)]
        axes[0, col].set_title(pair, color=color)
        for ax, (field, label) in zip(axes[:, col], fields):
            if col == 0:
                ax.set_ylabel(label)
            if np.all(np.isnan(rows[field])):
                ax.set_xticks([])
                ax.set_yticks([])
                ax.text(0.5, 0.5, "Solve skipped", ha="center", transform=ax.transAxes)
                continue
            for cell in np.unique(rows["cell"]):
                segment = rows[rows["cell"] == cell]
                ax.plot(segment["x"], segment[field], color=color, lw=2)
            if field in ("u", "p"):
                x = np.linspace(0, 1, 201)
                exact = 1 - 2*x if field == "u" else x*(1-x)
                ax.plot(x, exact, "--", color="#222222", lw=1.2)
            ax.set_xlim(0, 1)
            ax.grid(alpha=0.2)
            ax.ticklabel_format(axis="y", useOffset=False)
            if np.ptp(rows[field]) < 1e-10:
                ax.set_ylim(-1.25, 1.25)
    fig.supxlabel(f"x   ·   N = {n}")
    save(fig, name)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cells", type=int, help="mesh used for the function plots")
args = parser.parse_args()
table = read("summary.csv")
if np.isnan(table["beta"]).all():
    parser.error("Complete stage 2 before plotting.")
samples = read("samples.csv")
n = args.cells if args.cells is not None else min(8, max(table["N"]))
if n not in table["N"]:
    parser.error("Choose a cell count in summary.csv.")
constants = [("beta", r"Inf–sup constant $\beta_h$")]
modes = [("q_mode", r"$q_h$")]
if np.isfinite(table["alpha"]).any():
    constants.append(("alpha", r"Kernel coercivity $\alpha_h$"))
    modes.append(("z_mode", r"$z_h$"))
trends(table, constants, "stability.png")
profiles(samples, n, modes, "modes.png")
if np.isfinite(table["H1_u"]).any():
    trends(table, [("L2_u", r"Flux error in $L^2$"),
                   ("H1_u", r"Flux error in $H^1$"),
                   ("L2_p", r"Multiplier error in $L^2$")], "errors.png")
    profiles(samples, n, [("u", r"$u_h$"), ("p", r"$p_h$")], "solution.png")
