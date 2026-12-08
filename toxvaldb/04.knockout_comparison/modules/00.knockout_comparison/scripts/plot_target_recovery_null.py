#!/usr/bin/env python3
"""
Plot the target-recovery permutation null of compare_profiles.py, one panel per run.

Each panel shows the shuffled statistic (target sets shuffled between the drugs
of one group) as a grey histogram and the observed value as a green line. The
statistic is the mean percentile rank of a drug's targets among all knockout
genes, averaged over the drugs (0.5 = random). Draws come from each run's
target_recovery_null_draws.npz.

  python plot_target_recovery_null.py \\
      --panel outputs/mouse_gene_z        "Mouse studies, IMPC" \\
      --panel outputs/mouse_gene_z_both   "Mouse studies, IMPC + MGI" \\
      --panel outputs/rodent_gene_z_both  "Rodent studies, IMPC + MGI" \\
      --action agonist --title Agonists --output figures/target_recovery_null_agonist.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare_profiles import TARGET_SETS, draws_key

GREEN = "#18974C"
DARK_GREEN = "#007B53"
NULL_GREY = "#B5B8B7"
AXIS_GREY = "#707372"
TEXT = "#1A1A1A"
MUTED = "#595959"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panel", nargs=2, action="append", required=True, metavar=("RUN_DIR", "LABEL"),
                   help="A compare_profiles.py output directory and its panel title; repeat per panel")
    p.add_argument("--action", default="all",
                   help="Drug group: all, positive modulator, negative modulator, agonist or antagonist")
    p.add_argument("--target_types", default="any", choices=["any", "single protein"])
    p.add_argument("--curation", default="manual", choices=list(TARGET_SETS),
                   help="Target set: manually curated mechanisms, or those plus the electronic ones")
    p.add_argument("--title", default="", help="Optional figure title")
    p.add_argument("--xlim", type=float, nargs=2, default=None,
                   help="x range; default: the data range rounded out to 0.1")
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def p_label(null: np.ndarray, observed: float) -> str:
    p = (1 + int((null >= observed).sum())) / (1 + len(null))
    return "p < 0.001" if p < 0.001 else f"p = {p:.2g}"


def main() -> None:
    args = parse_args()
    key = draws_key(args.action, args.target_types, args.curation)
    panels = []
    for run_dir, label in args.panel:
        with np.load(Path(run_dir) / "target_recovery_null_draws.npz") as draws:
            panels.append((label, draws[f"{key}__null"][:, 0], draws[f"{key}__observed"]))

    if args.xlim:
        lo, hi = args.xlim
    else:
        values = np.concatenate([np.append(null, per_drug.mean()) for _, null, per_drug in panels])
        lo, hi = np.floor(values.min() * 10) / 10, np.ceil(values.max() * 10) / 10
    bins = np.linspace(lo, hi, 61)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
        "font.size": 20, "axes.edgecolor": AXIS_GREY, "xtick.color": MUTED, "ytick.color": MUTED,
    })
    fig, axes = plt.subplots(1, len(panels), figsize=(16 * len(panels) / 3, 6), sharex=True, squeeze=False)
    axes = axes[0]
    for ax, (label, null, per_drug) in zip(axes, panels):
        observed = float(per_drug.mean())
        z = (observed - null.mean()) / null.std()
        ax.hist(null, bins=bins, color=NULL_GREY, edgecolor="white", linewidth=1)
        ax.axvline(observed, color=GREEN, linewidth=3)
        right = observed > lo + 0.62 * (hi - lo)
        ax.text(observed + (-0.02 if right else 0.02) * (hi - lo), 0.97, f"Observed {observed:.2f}",
                transform=ax.get_xaxis_transform(), ha="right" if right else "left", va="top",
                color=DARK_GREEN, fontweight="bold", fontsize=21)
        ax.set_title(label, loc="left", color=TEXT, fontweight="bold", fontsize=23, pad=14)
        ax.annotate(f"{len(per_drug)} drugs   z = {z:.1f}   {p_label(null, observed)}",
                    xy=(0, 0), xycoords="axes fraction", xytext=(0, -40), textcoords="offset points",
                    va="top", color=TEXT, fontsize=20)
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
        ax.set_xticks(np.round(np.arange(lo, hi + 1e-9, 0.1), 1))
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Shuffles", color=MUTED)
    if args.title:
        fig.suptitle(args.title, x=0.012, ha="left", color=TEXT, fontweight="bold", fontsize=26)
    fig.supxlabel("Mean percentile rank of the drug targets among all knockout genes (0.5 = random)",
                  color=MUTED, fontsize=20, y=0.03)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, facecolor="white")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
