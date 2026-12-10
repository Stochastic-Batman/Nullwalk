"""
Figure 1 of documentation/nullwalk.tex: a 2D schematic of the class difference delta and of what directional ablation, LEACE and Nullwalk do to it

No model is run: the class means, the readout and the edits are made-up 2D vectors chosen for readability, with Cov(x) = I, M = I and balanced classes (p = 1/2), so the LEACE and Nullwalk edits move each class mean by half of their step

The readout A has one row, the horizontal axis: row(A) is horizontal and ker(A) vertical, E_A delta is the horizontal part of delta and the leftover (I - E_A) delta its vertical part

The figure is 5.5 inches wide, the text width of the NeurIPS template, so it is included at its natural size

Usage (from the repository root):
    uv run python scripts/make_figure.py

Output: documentation/figure_schematic.pdf (vector)

The file was entirely written by Claude
"""

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.lines import Line2D
from pathlib import Path


OUT = Path("documentation/figure_schematic.pdf")
HARMLESS = "#3b6ea8"
HARMFUL = "#c0504d"
READ = "#2e7d32"
GREY = "#7f7f7f"
MU_0 = np.array([-1.0, -0.2])
MU_1 = np.array([1.0, 1.2])
A_ROW = np.array([1.0, 0.0])


# arrow from a to b, stopping short of the markers at both ends
def arrow(ax: plt.Axes, a: np.ndarray, b: np.ndarray, color: str, width: float = 1.2, shrink: float = 3.5) -> None:
    ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "-|>", "color": color, "lw": width, "shrinkA": shrink, "shrinkB": shrink, "mutation_scale": 8})


# class means before (filled) and after (hollow) an edit, with the moves as arrows
def means(ax: plt.Axes, mu_0_new: np.ndarray, mu_1_new: np.ndarray) -> None:
    for old, new, color in [(MU_0, mu_0_new, HARMLESS), (MU_1, mu_1_new, HARMFUL)]:
        arrow(ax, old, new, color, 0.9)
    for old, new, color in [(MU_0, mu_0_new, HARMLESS), (MU_1, mu_1_new, HARMFUL)]:
        ax.plot(*old, "o", color=color, ms=4.5, zorder=3)
        ax.plot(*new, "o", mfc="white", mec=color, mew=1.1, ms=4.5, zorder=4)


# empty square panel with a bold title and a grey subtitle above it
def panel(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.set_title(r"$\bf{" + title.replace(" ", r"\ ") + "}$\n" + subtitle, fontsize=7.5, linespacing=1.4, pad=3)
    ax.set_xlim(-1.55, 2.35)
    ax.set_ylim(-0.75, 1.65)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("#cccccc")


def main() -> None:
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 7})
    delta = MU_1 - MU_0
    read = A_ROW * (A_ROW @ delta)
    corner = MU_0 + read
    fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.55))

    ax = axes[0]
    panel(ax, "The split", "$\\delta$ = read part + unread part\nreadout $A$ sees only the first")
    ax.axhline(MU_0[1], color=GREY, lw=0.6, ls="--", zorder=0)
    arrow(ax, MU_0, MU_1, "black", 1.1)
    arrow(ax, MU_0, corner, READ, 1.1, shrink=3.5)
    arrow(ax, corner, MU_1, GREY, 1.1, shrink=3.5)
    ax.plot(*MU_0, "o", color=HARMLESS, ms=4.5, zorder=3)
    ax.plot(*MU_1, "o", color=HARMFUL, ms=4.5, zorder=3)
    ax.text(*(MU_0 + [0.05, 0.2]), r"$\mu_0$", ha="right", va="bottom", color=HARMLESS)
    ax.text(*(MU_1 + [-0.12, 0.06]), r"$\mu_1$", ha="right", va="bottom", color=HARMFUL)
    ax.text(-0.15, 0.68, r"$\delta$", ha="right", va="bottom")
    ax.text(0.0, MU_0[1] - 0.12, r"$E_A\delta$ (read)", ha="center", va="top", color=READ)
    ax.text(corner[0] + 0.1, 0.5, "$(I - E_A)\\delta$\n(not read)", ha="left", va="center", color=GREY)

    ax = axes[1]
    panel(ax, "Directional ablation", "remove the part along $\\hat r$\nboth means coincide")
    r_hat = delta / np.linalg.norm(delta)
    ax.axline((0, 0), (-r_hat[1], r_hat[0]), color=GREY, lw=0.6, ls=":", zorder=0)
    ax.plot(0, 0, "+", color="black", ms=5)
    ax.text(-0.08, -0.08, "0", ha="right", va="top", color=GREY)
    ax.text(-1.0, 1.35, r"$\hat r^\perp$", ha="right", va="center", color=GREY)
    means(ax, MU_0 - r_hat * (r_hat @ MU_0), MU_1 - r_hat * (r_hat @ MU_1))

    ax = axes[2]
    mu = (MU_0 + MU_1) / 2
    panel(ax, "LEACE", "move along $\\delta$\nboth means meet at $\\mu$")
    means(ax, mu, mu)
    ax.text(*(mu + [0.15, -0.12]), r"$\mu$", ha="left", va="top")

    ax = axes[3]
    panel(ax, "Nullwalk", "move along $E_A\\delta$ only\nmeans agree where $A$ reads")
    ax.axhline(MU_0[1], color=GREY, lw=0.6, ls="--", zorder=0)
    mu_0_new, mu_1_new = MU_0 + read / 2, MU_1 - read / 2
    means(ax, mu_0_new, mu_1_new)
    ax.annotate("", xy=mu_1_new, xytext=mu_0_new, arrowprops={"arrowstyle": "<->", "color": GREY, "lw": 0.8, "shrinkA": 4, "shrinkB": 4, "mutation_scale": 7})
    ax.text(0.12, 0.5, "leftover kept,\nnot read", ha="left", va="center", color=GREY)

    handles = [
        Line2D([], [], ls="", marker="o", color=HARMLESS, ms=4.5, label=r"harmless mean $\mu_0$"),
        Line2D([], [], ls="", marker="o", color=HARMFUL, ms=4.5, label=r"harmful mean $\mu_1$"),
        Line2D([], [], ls="", marker="o", mfc="white", mec=GREY, mew=1.1, ms=4.5, label="after the edit"),
        Line2D([], [], color=GREY, lw=0.6, ls="--", label=r"$\mathrm{row}(A)$, the read direction"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, handletextpad=0.3, columnspacing=1.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.2, w_pad=0.4, rect=(0, 0.09, 1, 1))
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
