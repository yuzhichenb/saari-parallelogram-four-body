"""Draw the finite-jet certificates in equal-mass shape coordinates."""
from fractions import Fraction
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def coordinates(sigma, eta):
    a = (1 - sigma**2) / (1 + sigma**2)
    b = 2 * sigma / (1 + sigma**2)
    return a*a - b*b, 2*a*b*(1 - eta**2)/(1 + eta**2)


def main():
    data = json.loads((DATA / "jet-certificates.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
                         "svg.fonttype": "none", "svg.hashsalt": "saari-shapes", "mathtext.fontset": "dejavusans",
                         "font.size": 9.2, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.linewidth": 0.7, "xtick.major.width": 0.7,
                         "ytick.major.width": 0.7, "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(5.35, 2.65))
    fig.subplots_adjust(left=0.10, right=0.62, bottom=0.20, top=0.965)
    ax.set_aspect("equal")
    angle = np.linspace(0, np.pi/2, 401)
    ax.plot(np.cos(angle), np.sin(angle), color="#65717e", linestyle=(0, (3, 2)),
            linewidth=0.85)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.set(xlim=(-0.035, 1.035), ylim=(-0.035, 1.035), xlabel=r"$X$", ylabel=r"$Y$")
    ax.set_xticks((0, 0.5, 1), ("0", "0.5", "1"))
    ax.set_yticks((0, 0.5, 1), ("0", "0.5", "1"))
    ax.tick_params(length=3, pad=3)
    ax.xaxis.labelpad = 0
    ax.yaxis.labelpad = 0
    warm, blue = "#a54c2e", "#274b73"
    for row in data["witnesses"]:
        sigma = float(sum(Fraction(s) for s in row["t_bracket"])/2)
        x, _ = coordinates(sigma, 1)
        if row["frame"] == "rhombus":
            ax.scatter(x, 0, marker="o", color=warm, s=21, zorder=3)
        else:
            ax.scatter(0, x, marker="D", color=blue, s=21, zorder=3)
    t0, t1, e0, e1 = map(lambda x: float(Fraction(x)), data["box"]["t_and_eta_bounds"])
    corners = ((t0, e0), (t1, e0), (t1, e1), (t0, e1), (t0, e0))
    xx, yy = [], []
    for left, right in zip(corners, corners[1:]):
        ts = np.linspace(left[0], right[0], 100)
        es = np.linspace(left[1], right[1], 100)
        x, y = coordinates(ts, es)
        xx.extend(x)
        yy.extend(y)
    edge, fill = "#2c695e", "#88b9ac"
    ax.fill(xx, yy, facecolor=fill, edgecolor=edge, linewidth=0.75, zorder=2)
    entries = [
        Line2D([], [], color="#65717e", linestyle="--", linewidth=0.85, label="Collinear shapes"),
        Line2D([], [], marker="o", markersize=5, color=warm, linestyle="none", label="Rhombus witnesses"),
        Line2D([], [], marker="D", markersize=5, color=blue, linestyle="none", label="Rectangle witnesses"),
        Patch(facecolor=fill, edgecolor=edge, label="Fifth-order exclusion"),
    ]
    fig.legend(handles=entries, loc="center left", bbox_to_anchor=(0.60, .54),
               frameon=False, borderaxespad=0, handlelength=1.45,
               handletextpad=0.58, labelspacing=0.81, fontsize=9)
    fig.savefig(ROOT / "shape-certificates.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(ROOT / "data" / "shape-certificates.svg", metadata={"Date": None})
    fig.savefig(ROOT / "data" / "shape-certificates.png", dpi=360)
    plt.close(fig)


if __name__ == "__main__":
    main()
