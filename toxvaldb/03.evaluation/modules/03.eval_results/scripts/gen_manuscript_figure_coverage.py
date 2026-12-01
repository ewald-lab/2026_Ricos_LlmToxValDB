#!/usr/bin/env python3
"""
Manuscript figure 4: how the domain ontologies cover ToxValDB, on one page.

  A  ToxValDB toxicological effects each ontology maps (coverage_success)
  B  share of each ontology's terms used in a mapping (ontology_terms_used)
  C  one embedding map per ontology, its terms over the grey cloud of all terms
  D  all terms coloured by ontology, with the whole eye cluster circled and
     enlarged in a circle beside it
  E  the same map, used terms coloured by how many effects map to them
  F  ontology depth of the mapped terms by study year: the median across
     ontologies of each ontology's mean depth, IQR across ontologies shaded

Reads the cache written by gen_cross_ontology_figures.py and
gen_term_embedding_map.py, and the per-ontology year_depth_stats.csv written
by eval_results.py. Writes <output_dir>/figure_ontology_coverage.{png,pdf}
and the panel F table.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, ConnectionPatch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cross_ontology_data import default_ontologies, load_cache  # noqa: E402
from gen_cross_ontology_figures import (  # noqa: E402
    BLUE_DARK,
    BLUE_LIGHT,
    GRID,
    TEXT,
    TEXT_2,
    configure_style,
    coverage_table,
    display,
    draw_coverage,
    draw_terms_used,
    terms_used_table,
)
from gen_term_embedding_map import (  # noqa: E402
    COUNT_CMAP,
    draw_ontology_panel,
    draw_terms_by_count,
    draw_terms_by_ontology,
    ontology_colors,
    style_map_axis,
    term_counts,
)

OUTPUTS = SCRIPT_DIR.parent / "outputs"
# Terms whose names mark the eye cluster: the zoom starts from where they are densest.
EYE_PATTERN = (r"\b(?:eyes?|retinal?|cornea|corneal|lens|ocular|iris|conjunctiva\w*|optic|vision|visual"
               r"|cataract|uvea\w*|eyelid)\b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cross_dir", type=Path, default=OUTPUTS / "cross_ontology",
                        help="Output dir of gen_cross_ontology_figures.py (holds cache/).")
    parser.add_argument("--year_stats_dir", type=Path, default=OUTPUTS,
                        help="Holds <ontology>/year_depth_stats.csv from eval_results.py.")
    parser.add_argument("--output_dir", type=Path, default=OUTPUTS / "manuscript")
    parser.add_argument("--ontologies", nargs="*", default=None)
    parser.add_argument("--min_rows", type=int, default=5,
                        help="Panel F: an ontology counts for a year only with this many mapped records.")
    parser.add_argument("--min_ontologies", type=int, default=7,
                        help="Panel F: plot a year only when this many ontologies count for it.")
    return parser.parse_args()


def panel_label(subfig, letter: str) -> None:
    subfig.text(0.0, 1.0, letter, ha="left", va="top", fontsize=16, fontweight="bold", color=TEXT)


def eye_centre(cloud: pd.DataFrame) -> tuple[float, float]:
    from scipy.ndimage import gaussian_filter

    eye = cloud[cloud["name"].str.contains(EYE_PATTERN, case=False, na=False)]
    extent = [[cloud["x"].min(), cloud["x"].max()], [cloud["y"].min(), cloud["y"].max()]]
    hist, xe, ye = np.histogram2d(eye["x"], eye["y"], bins=150, range=extent)
    i, j = np.unravel_index(gaussian_filter(hist, 2).argmax(), hist.shape)
    return (xe[i] + xe[i + 1]) / 2, (ye[j] + ye[j + 1]) / 2


def eye_cluster(cloud: pd.DataFrame, eps: float = 0.15, min_samples: int = 10,
                margin: float = 1.05) -> tuple[tuple[float, float], float]:
    """Centre and radius of a circle holding the whole eye cluster: the DBSCAN cluster of
    term coordinates nearest the eye-term density peak. Its size barely changes for eps
    0.1-0.2, so the cluster is well separated."""
    from sklearn.cluster import DBSCAN

    px, py = eye_centre(cloud)
    near = cloud[((cloud["x"] - px).abs() < 5) & ((cloud["y"] - py).abs() < 5)]
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(near[["x", "y"]])
    members = near[labels == labels[np.hypot(near["x"] - px, near["y"] - py).to_numpy().argmin()]]
    cx, cy = members["x"].mean(), members["y"].mean()
    radius = np.hypot(members["x"] - cx, members["y"] - cy).max() * margin
    return (cx, cy), radius


def year_depth_across(stats_dir: Path, ontologies: list[str], min_rows: int, min_ontologies: int) -> pd.DataFrame:
    """Per study year, the median and IQR across ontologies of each ontology's mean depth."""
    frames = []
    for ontology in ontologies:
        path = stats_dir / ontology / "year_depth_stats.csv"
        if not path.exists():
            print(f"WARNING: no {path}; '{ontology}' left out of panel F.", file=sys.stderr, flush=True)
            continue
        frames.append(pd.read_csv(path).assign(ontology=ontology))
    per = pd.concat(frames, ignore_index=True)
    per = per[per["n_rows"] >= min_rows]
    table = per.groupby("YEAR").agg(
        median_depth=("mean_depth", "median"),
        q1_depth=("mean_depth", lambda s: s.quantile(0.25)),
        q3_depth=("mean_depth", lambda s: s.quantile(0.75)),
        n_ontologies=("ontology", "nunique"),
        median_records=("n_rows", "median"),
    ).reset_index()
    return table[table["n_ontologies"] >= min_ontologies]


def draw_year_depth(fig, ax, table: pd.DataFrame) -> None:
    ax.fill_between(table["YEAR"], table["q1_depth"], table["q3_depth"], color=BLUE_LIGHT, alpha=0.45,
                    linewidth=0, label="Interquartile range across ontologies")
    ax.plot(table["YEAR"], table["median_depth"], color=BLUE_DARK, linewidth=1.5, zorder=2)
    sc = ax.scatter(table["YEAR"], table["median_depth"], c=table["median_records"], cmap=COUNT_CMAP,
                    norm=matplotlib.colors.LogNorm(), s=28, edgecolor=TEXT_2, linewidth=0.5, zorder=3)
    ax.scatter([], [], facecolors="none", edgecolors=TEXT_2, s=28, linewidth=0.5,
               label="Median across ontologies")
    ax.set_xlabel("Study year")
    ax.set_ylabel("Ontology depth of mapped terms\n(mean per ontology)")
    ax.set_xlim(table["YEAR"].min() - 1, table["YEAR"].max() + 1)
    ax.set_ylim(bottom=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    cbar = fig.colorbar(sc, ax=ax, pad=0.01, aspect=25)
    cbar.set_label("ToxValDB records per ontology\n(median, log scale)", color=TEXT_2)
    cbar.outline.set_visible(False)


def draw_zoom(ax_map, ax_zoom, cloud: pd.DataFrame, colors: dict, centre: tuple[float, float],
              radius: float) -> None:
    """Circle the cluster on the map and redraw it, enlarged, in a circle of the same shape."""
    cx, cy = centre
    ring = dict(fill=False, edgecolor=TEXT, linewidth=1.3, zorder=6)
    ax_map.add_patch(Circle(centre, radius, **ring))
    inside = cloud[np.hypot(cloud["x"] - cx, cloud["y"] - cy) <= radius]
    draw_terms_by_ontology(ax_zoom, inside, colors, s=6, alpha=0.85, labels=False)
    clip = Circle(centre, radius, transform=ax_zoom.transData)
    for collection in ax_zoom.collections:
        collection.set_clip_path(clip)
    ax_zoom.add_patch(Circle(centre, radius, clip_on=False, **ring))
    pad = radius * 1.02
    ax_zoom.set_xlim(cx - pad, cx + pad)
    ax_zoom.set_ylim(cy - pad, cy + pad)
    ax_zoom.set_aspect("equal", adjustable="box")
    ax_zoom.set_title("Eye", fontsize=11, loc="center")
    # Lines join the top and bottom of the two circles.
    for dy in (radius, -radius):
        ax_zoom.figure.add_artist(ConnectionPatch(
            xyA=(cx, cy + dy), coordsA=ax_map.transData, xyB=(cx, cy + dy), coordsB=ax_zoom.transData,
            color=TEXT_2, linewidth=0.8, linestyle="--"))


def main() -> None:
    args = parse_args()
    configure_style()
    phrases, terms, metas = load_cache(args.cross_dir / "cache")
    ontologies = [o for o in (args.ontologies or default_ontologies()) if o in metas]
    phrases = phrases[phrases["ontology"].isin(ontologies)]
    terms = terms[terms["ontology"].isin(ontologies)]
    layout = pd.read_parquet(args.cross_dir / "cache" / "umap_coords.parquet")
    layout = layout[(layout["kind"] != "term") | layout["ontology"].isin(ontologies)]
    cloud = layout[layout["kind"] == "term"]
    colors = ontology_colors(cloud, ontologies)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(16, 23))
    row_ab, row_c, row_de, row_f = fig.subfigures(4, 1, height_ratios=[5.6, 5.0, 7.4, 4.2], hspace=0.02)

    # A, B: bar charts side by side.
    sf_a, sf_b = row_ab.subfigures(1, 2, wspace=0.04)
    for sf, letter in ((sf_a, "A"), (sf_b, "B")):
        panel_label(sf, letter)
    draw_coverage(sf_a.subplots(gridspec_kw=dict(left=0.12, right=0.97, top=0.9, bottom=0.12)),
                  coverage_table(phrases))
    draw_terms_used(sf_b.subplots(gridspec_kw=dict(left=0.12, right=0.97, top=0.9, bottom=0.12)),
                    terms_used_table(terms, metas, ontologies))

    # C: one map per ontology, two rows of seven, names only.
    panel_label(row_c, "C")
    ncols = int(np.ceil(len(ontologies) / 2))
    axes = row_c.subplots(2, ncols, gridspec_kw=dict(left=0.02, right=0.99, top=0.94, bottom=0.01,
                                                     wspace=0.04, hspace=0.12)).ravel()
    for ax, ontology in zip(axes, ontologies):
        # Larger points for the small ontologies, which would otherwise vanish (TXPO has ~50 terms).
        size = 1.5 if (cloud["ontology"] == ontology).sum() >= 1000 else 5
        draw_ontology_panel(ax, cloud, ontology, colors[ontology], display(ontology), s=size)
    for ax in axes[len(ontologies):]:
        ax.axis("off")

    # D, zoom, E: the combined map by ontology, the eye cluster, the map by effect count.
    sf_d, sf_e = row_de.subfigures(1, 2, width_ratios=[1.5, 1.0], wspace=0.0)
    panel_label(sf_d, "D")
    panel_label(sf_e, "E")
    ax_d, ax_zoom = sf_d.subplots(1, 2, gridspec_kw=dict(width_ratios=[2.0, 1.0], left=0.02, right=0.98,
                                                         top=0.95, bottom=0.08, wspace=0.08))
    draw_terms_by_ontology(ax_d, cloud, colors)
    draw_zoom(ax_d, ax_zoom, cloud, colors, *eye_cluster(cloud))
    ax_e = sf_e.subplots(gridspec_kw=dict(left=0.03, right=0.97, top=0.95, bottom=0.08))
    sc = draw_terms_by_count(ax_e, cloud, term_counts(layout, terms))
    cbar = sf_e.colorbar(sc, ax=ax_e, orientation="horizontal", fraction=0.04, pad=0.02, aspect=35)
    cbar.set_label("ToxValDB toxicological effects mapped to the term (log scale); grey = unused",
                   color=TEXT_2)
    cbar.outline.set_visible(False)
    style_map_axis(ax_e)

    # F: depth by study year, median across ontologies.
    panel_label(row_f, "F")
    years = year_depth_across(args.year_stats_dir, ontologies, args.min_rows, args.min_ontologies)
    years.to_csv(args.output_dir / "figure_ontology_coverage_year_depth.csv", index=False)
    ax_f = row_f.subplots(gridspec_kw=dict(left=0.07, right=1.0, top=0.95, bottom=0.17))
    draw_year_depth(row_f, ax_f, years)

    with plt.rc_context({"savefig.bbox": "standard"}):
        for suffix in ("png", "pdf"):
            out = args.output_dir / f"figure_ontology_coverage.{suffix}"
            fig.savefig(out, dpi=300)
            print(f"Saved: {out}", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
