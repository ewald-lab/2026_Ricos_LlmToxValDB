#!/usr/bin/env python3
"""
Cross-ontology summary figures, one PNG per slide:

  coverage_success.png         % of ToxValDB phrases each ontology maps
  ontology_terms_used.png      % of each ontology's terms accepted for some phrase
  mapping_origin.png           where accepted terms came from (RAG vs graph walk hops)
  cumulative_coverage.png      greedy ontology set cover + phrases per #ontologies
  ontology_overlap.png         pairwise shared mapped effects, and effects only one ontology maps
  coverage_vs_specificity.png  coverage against relative depth of the mapped terms
  unmapped_reasons.png         why phrases stay unmapped, per ontology

Every bar chart except ontology_terms_used uses the same ontology order (by
coverage), so an ontology sits in the same row on every slide.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_unmapped_phrases import classify_unmapped_phrase  # noqa: E402
from cross_ontology_data import (  # noqa: E402
    DEFAULT_MAPPING_DIR,
    HOP_BINS,
    REPO_ROOT,
    build_cache,
    default_ontologies,
    load_cache,
    parse_overrides,
)

TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e6e5e1"
NEUTRAL = "#d3d2cd"
OTHER = "#8c8b86"
BLUE = "#2a78d6"
BLUE_LIGHT = "#9ec5f4"
BLUE_DARK = "#104281"
# Ordinal ramp, hop 0 (RAG) darkest: validated with validate_palette.js --ordinal.
ORIGIN_COLORS = ["#104281", "#256abf", "#5598e7", "#86b6ef"]
# Categorical slots in validated order; "Other" stays neutral on purpose.
UNMAPPED_COLORS = {
    "Molecular / Enzyme Assay Endpoint": "#2a78d6",
    "Negative / Normal Clinical Finding": "#eb6834",
    "Generic / Vague Description": "#1baf7a",
    "Pharmacokinetic / Exposure Parameter": "#eda100",
    "Administrative / Text Noise": "#e87ba4",
    "Study Metadata / Text Block Artifact": "#008300",
    "Other Unmapped Endpoint": OTHER,
}
GAP = dict(edgecolor="white", linewidth=1.5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--mapping_dir", type=Path, default=DEFAULT_MAPPING_DIR)
    parser.add_argument("--mapping_override", nargs="*", default=[],
                        help="ont=dir pairs: read that ontology's reasoning JSON from dir instead.")
    parser.add_argument("--ontologies", nargs="*", default=None)
    parser.add_argument("--rebuild_cache", action="store_true",
                        help="Re-read the reasoning JSONs even if the cache exists.")
    return parser.parse_args()


def configure_style() -> None:
    font_dir = (REPO_ROOT / "02.expert_annotation" / "modules" / "01.create_form"
                / "assets" / "fonts" / "ibm-plex-sans")
    for font_path in font_dir.glob("*.ttf"):
        font_manager.fontManager.addfont(str(font_path))
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["IBM Plex Sans", "DejaVu Sans"],
        "text.color": TEXT,
        "axes.labelcolor": TEXT_2,
        "axes.edgecolor": TEXT_2,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def display(ontology: str) -> str:
    return ontology.upper()


def save(fig, path: Path) -> None:
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved: {path}", flush=True)


def coverage_table(phrases: pd.DataFrame) -> pd.DataFrame:
    table = phrases.groupby("ontology")["mapped"].agg(mapped="sum", total="size")
    table["pct"] = table["mapped"] / table["total"] * 100
    return table.sort_values("pct")  # barh draws bottom-up, so best ends on top


def draw_share_bars(ax, pct: pd.Series, labels: list[str], inside_at: float,
                    xlabel: str, legend_labels: tuple[str, str]) -> None:
    """Horizontal 100% bars, one per ontology, value label inside the bar when it fits."""
    y = np.arange(len(pct))
    ax.barh(y, pct, color=BLUE, height=0.7, **GAP)
    ax.barh(y, 100 - pct, left=pct, color=NEUTRAL, height=0.7, **GAP)
    for yi, (p, label) in enumerate(zip(pct, labels)):
        inside = p >= inside_at
        ax.text(p - 1.5 if inside else p + 1.5, yi, label,
                va="center", ha="right" if inside else "left", fontsize=9,
                color="white" if inside else TEXT, fontweight="bold" if inside else "normal")
    ax.set_yticks(y, [display(o) for o in pct.index])
    ax.set_xlim(0, 100)
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Patch(color=BLUE, label=legend_labels[0]), Patch(color=NEUTRAL, label=legend_labels[1])],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9)


def draw_coverage(ax, cov: pd.DataFrame) -> None:
    draw_share_bars(ax, cov["pct"], [f"{p:.1f}%  ({m:,})" for p, m in zip(cov["pct"], cov["mapped"])],
                    inside_at=22,
                    xlabel=f"ToxValDB toxicological effects mapped (%, n = {int(cov['total'].max()):,})",
                    legend_labels=("Mapped", "Unmapped"))


def plot_coverage(cov: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(cov) + 1.2))
    draw_coverage(ax, cov)
    save(fig, out)


def terms_used_table(terms: pd.DataFrame, metas: dict, order: list[str]) -> pd.DataFrame:
    """Distinct explicitly accepted terms per ontology against the ontology size."""
    used = terms.groupby("ontology")["uri"].nunique()
    table = pd.DataFrame({"used": used.reindex(order, fill_value=0),
                          "total": [metas[o]["n_terms"] for o in order]}, index=order)
    table["pct"] = table["used"] / table["total"] * 100
    return table.sort_values("pct")  # own order: unlike the other bar charts, not shared


def draw_terms_used(ax, table: pd.DataFrame) -> None:
    draw_share_bars(ax, table["pct"],
                    [f"{p:.1f}%  ({u:,} / {t:,})" for p, u, t in zip(table["pct"], table["used"], table["total"])],
                    inside_at=35,
                    xlabel="Ontology terms accepted for at least one ToxValDB effect (%)",
                    legend_labels=("Used in a mapping", "Not used"))


def plot_terms_used(table: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(table) + 1.2))
    draw_terms_used(ax, table)
    save(fig, out)


def plot_origin(order: list[str], metas: dict, out: Path) -> None:
    rows = []
    for ontology in order:
        origin = metas[ontology]["origin"]
        total = sum(origin.values())
        rows.append([origin[b] / total * 100 if total else 0 for b in HOP_BINS])
    shares = np.array(rows)

    fig, ax = plt.subplots(figsize=(9, 0.42 * len(order) + 1.2))
    y = np.arange(len(order))
    left = np.zeros(len(order))
    for i, (label, color) in enumerate(zip(HOP_BINS, ORIGIN_COLORS)):
        ax.barh(y, shares[:, i], left=left, color=color, height=0.7, **GAP)
        if i == 0:
            for yi, v in enumerate(shares[:, 0]):
                if v >= 10:
                    ax.text(v - 1.5, yi, f"{v:.0f}%", va="center", ha="right",
                            fontsize=9, color="white", fontweight="bold")
        left += shares[:, i]
    ax.set_yticks(y, [display(o) for o in order])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Accepted ontology terms (%)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    labels = ["Initial RAG candidate", "Graph walk: 1 hop", "2 hops", "3+ hops"]
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(ORIGIN_COLORS, labels)],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=9)
    save(fig, out)


def phrase_sets(phrases: pd.DataFrame) -> pd.Series:
    """Per phrase, the frozenset of ontologies that map it."""
    mapped = phrases[phrases["mapped"]]
    sets = mapped.groupby("phrase")["ontology"].agg(frozenset)
    return sets.reindex(phrases["phrase"].unique(), fill_value=frozenset())


def plot_cumulative(sets: pd.Series, ontologies: list[str], out: Path) -> None:
    total = len(sets)
    covered: set[str] = set()
    remaining = list(ontologies)
    order, gains, cumulative = [], [], []
    by_ontology = {o: set(sets.index[sets.map(lambda s, o=o: o in s)]) for o in ontologies}
    while remaining:
        best = max(remaining, key=lambda o: len(by_ontology[o] - covered))
        gain = len(by_ontology[best] - covered)
        covered |= by_ontology[best]
        remaining.remove(best)
        order.append(best)
        gains.append(gain / total * 100)
        cumulative.append(len(covered) / total * 100)

    fig, (ax, ax_k) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(order))
    ax.bar(x, gains, color=BLUE_LIGHT, width=0.7, label="Added by this ontology", **GAP)
    ax.plot(x, cumulative, color=BLUE_DARK, linewidth=2, marker="o", markersize=6,
            markeredgecolor="white", markeredgewidth=1.5, label="Cumulative coverage", zorder=3)
    highlight = {0, len(order) - 1}
    reach_95 = next((i for i, c in enumerate(cumulative) if c >= 95), None)
    if reach_95 is not None:
        highlight.add(reach_95)
    for i in sorted(highlight):
        ax.annotate(f"{cumulative[i]:.1f}%", (i, cumulative[i]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x, [display(o) for o in order], rotation=45, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("ToxValDB toxicological effects (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("A  Greedy ontology selection", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="center right")

    k_counts = Counter(len(s) for s in sets)
    ks = np.arange(0, max(k_counts) + 1)
    vals = [k_counts.get(k, 0) for k in ks]
    colors = [NEUTRAL if k == 0 else BLUE for k in ks]
    ax_k.bar(ks, vals, color=colors, width=0.7, **GAP)
    ax_k.set_xticks(ks)
    ax_k.set_xlabel("Number of ontologies mapping the effect")
    ax_k.set_ylabel("ToxValDB toxicological effects")
    ax_k.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax_k.set_axisbelow(True)
    ax_k.set_title("B  Redundancy across ontologies", fontsize=12)
    ax_k.annotate(f"{k_counts.get(0, 0):,} unmapped\nby any ontology", (0.4, k_counts.get(0, 0)),
                  textcoords="offset points", xytext=(4, -4), ha="left", va="top", fontsize=9, color=TEXT_2)
    ax_k.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}"))
    fig.tight_layout()
    save(fig, out)

    pd.DataFrame({"ontology": order, "added_pct": gains, "cumulative_pct": cumulative}).to_csv(
        out.with_suffix(".csv"), index=False)


def plot_overlap(sets: pd.Series, order: list[str], out: Path) -> None:
    """Cell (row, col): % of the row ontology's mapped effects the column ontology also maps."""
    members = {o: set(sets.index[sets.map(lambda s, o=o: o in s)]) for o in order}
    n = len(order)
    matrix = np.full((n, n), np.nan)
    for i, a in enumerate(order):
        for j, b in enumerate(order):
            if i != j and members[a]:
                matrix[i, j] = len(members[a] & members[b]) / len(members[a]) * 100
    exclusive = [sum(1 for s in sets if s == frozenset({o})) for o in order]
    pd.DataFrame(matrix, index=order, columns=order).assign(exclusive=exclusive).to_csv(out.with_suffix(".csv"))

    cmap = LinearSegmentedColormap.from_list(
        "blue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    fig, ax = plt.subplots(figsize=(0.62 * n + 3, 0.55 * n + 1.5))
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=100)
    for i in range(n):
        for j in range(n):
            if not np.isnan(matrix[i, j]):
                v = matrix[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v >= 55 else TEXT)
        ax.text(n - 0.2, i, f"{exclusive[i]:,}", ha="left", va="center", fontsize=9, color=TEXT_2)
    ax.text(n - 0.2, -0.9, "Only this\nontology", ha="left", va="bottom", fontsize=9, color=TEXT_2)
    labels = [display(o) for o in order]
    ax.set_xticks(range(n), labels, rotation=45, ha="right")
    ax.set_yticks(range(n), labels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("…also mapped by this ontology")
    ax.set_ylabel("Effects mapped by this ontology…")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.12)
    cbar.set_label("Shared mapped effects (% of row)", color=TEXT_2)
    cbar.outline.set_visible(False)
    save(fig, out)


def plot_specificity(phrases: pd.DataFrame, metas: dict, cov: pd.DataFrame, out: Path) -> None:
    rows = []
    for ontology in cov.index:
        depths = phrases.loc[(phrases["ontology"] == ontology) & phrases["max_depth"].notna(), "max_depth"]
        max_depth = metas[ontology]["max_depth"]
        if depths.empty or not max_depth:
            continue
        rows.append((ontology, cov.loc[ontology, "pct"], (depths / max_depth).mean(), depths.mean(), max_depth))
    table = pd.DataFrame(rows, columns=["ontology", "coverage_pct", "relative_depth", "mean_depth", "max_depth"])
    table.to_csv(out.with_suffix(".csv"), index=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(table["coverage_pct"], table["relative_depth"], s=70, color=BLUE,
               edgecolor="white", linewidth=1.5, zorder=3)
    for _i, r in table.iterrows():
        ax.annotate(display(r["ontology"]), (r["coverage_pct"], r["relative_depth"]),
                    textcoords="offset points", xytext=(7, 4), fontsize=9)
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 1)
    ax.set_xlabel("ToxValDB toxicological effects mapped (%)")
    ax.set_ylabel("Mean depth of deepest mapped term\n(fraction of ontology maximum depth)")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    save(fig, out)


def plot_unmapped(phrases: pd.DataFrame, order: list[str], out: Path) -> None:
    unmapped = phrases[~phrases["mapped"]].copy()
    unmapped["category"] = unmapped["phrase"].map(classify_unmapped_phrase)
    table = unmapped.groupby(["ontology", "category"]).size().unstack(fill_value=0)
    table = table.reindex(index=order, columns=list(UNMAPPED_COLORS), fill_value=0)
    table = table.loc[:, table.sum() > 0]
    totals = table.sum(axis=1)
    shares = table.div(totals.replace(0, np.nan), axis=0).fillna(0) * 100
    table.to_csv(out.with_suffix(".csv"))

    fig, ax = plt.subplots(figsize=(10, 0.42 * len(order) + 1.6))
    y = np.arange(len(order))
    left = np.zeros(len(order))
    for category in shares.columns:
        ax.barh(y, shares[category], left=left, color=UNMAPPED_COLORS[category], height=0.7, **GAP)
        left += shares[category].to_numpy()
    for yi, n in enumerate(totals):
        ax.text(101, yi, f"n = {n:,}", va="center", ha="left", fontsize=9, color=TEXT_2)
    ax.set_yticks(y, [display(o) for o in order])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Unmapped toxicological effects (%)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Patch(color=UNMAPPED_COLORS[c], label=c) for c in shares.columns],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)
    save(fig, out)


def main() -> None:
    args = parse_args()
    configure_style()
    ontologies = args.ontologies or default_ontologies()
    cache_dir = args.output_dir / "cache"
    if args.rebuild_cache or not (cache_dir / "phrases.parquet").exists():
        build_cache(ontologies, args.mapping_dir, parse_overrides(args.mapping_override), cache_dir)
    phrases, terms, metas = load_cache(cache_dir)
    phrases = phrases[phrases["ontology"].isin(ontologies)]
    present = [o for o in ontologies if o in metas]

    cov = coverage_table(phrases)
    order = list(cov.index)  # bottom-up order shared by every bar chart
    cov.to_csv(args.output_dir / "coverage_success.csv")

    plot_coverage(cov, args.output_dir / "coverage_success.png")
    used = terms_used_table(terms[terms["ontology"].isin(present)], metas, present)
    used.to_csv(args.output_dir / "ontology_terms_used.csv")
    plot_terms_used(used, args.output_dir / "ontology_terms_used.png")
    plot_origin(order, metas, args.output_dir / "mapping_origin.png")
    sets = phrase_sets(phrases)
    plot_cumulative(sets, present, args.output_dir / "cumulative_coverage.png")
    plot_overlap(sets, order[::-1], args.output_dir / "ontology_overlap.png")
    plot_specificity(phrases, metas, cov, args.output_dir / "coverage_vs_specificity.png")
    plot_unmapped(phrases, order, args.output_dir / "unmapped_reasons.png")


if __name__ == "__main__":
    main()
