#!/usr/bin/env python3
"""
Embedding maps of every domain-ontology term and every ToxValDB phrase, laid
out by one joint UMAP so the two maps share coordinates:

  embedding_map_terms.png    one panel per ontology: its terms over the grey
                             cloud of all terms, used terms coloured by how
                             many phrases were mapped to them (log scale)
  embedding_map_terms_combined.png
                             all terms on one map: A, used terms coloured by
                             effect count; B, the same map coloured by ontology,
                             points drawn in random order so no ontology covers the rest
  embedding_map_terms_by_ontology.png
                             one panel per ontology: all its terms in its
                             colour from the combined map's panel B
  embedding_map_phrases.png  ToxValDB phrases coloured by how many ontologies
                             map them; the ones no ontology maps stand out

Reads the cache written by gen_cross_ontology_figures.py (run that first).
The UMAP layout is cached in <output_dir>/cache/umap_coords.parquet.
"""
from __future__ import annotations

import argparse
import math
import sqlite3
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cross_ontology_data import REPO_ROOT, default_ontologies, load_cache, ontology_db  # noqa: E402
from gen_cross_ontology_figures import (  # noqa: E402
    BLUE_DARK,
    TEXT_2,
    configure_style,
    display,
    phrase_sets,
    save,
)

PHRASE_DB = (REPO_ROOT / "00.data_preparation" / "modules" / "01.preprocess_toxvaldb"
             / "outputs" / "embeddings_db" / "tox_effects_qwen.db")
CLOUD = "#e9e8e4"
UNUSED = "#b9b8b3"
# Black, so it cannot be read as a step of the yellow-to-red count scale in the term maps.
UNMAPPED_ANY = "#0b0b0b"
# Yellow -> red, starting past the palest yellows so low counts stay visible on white.
# 14 ontologies exceed any validated categorical palette, so panel B labels each
# ontology on the map as well; colour alone is not relied on for identity.
ONTOLOGY_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#e34948", "#eda100", "#008300",
                   "#e87ba4", "#00a3c4", "#7f5539", "#9c9c00", "#b5179e", "#5f6b7a", "#ff9f80"]
COUNT_CMAP = LinearSegmentedColormap.from_list(
    "counts", plt.get_cmap("YlOrRd")(np.linspace(0.25, 1.0, 256)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output_dir", required=True, type=Path,
                        help="Same output dir given to gen_cross_ontology_figures.py.")
    parser.add_argument("--ontologies", nargs="*", default=None)
    parser.add_argument("--rebuild_layout", action="store_true")
    parser.add_argument("--n_neighbors", type=int, default=30)
    parser.add_argument("--min_dist", type=float, default=0.1)
    return parser.parse_args()


def read_vectors(db: Path, query: str) -> tuple[list[tuple], np.ndarray]:
    with sqlite3.connect(str(db)) as conn:
        rows = conn.execute(query).fetchall()
    keys = [row[:-1] for row in rows]
    vectors = np.frombuffer(b"".join(row[-1] for row in rows), dtype=np.float32).reshape(len(rows), -1)
    return keys, vectors


def compute_layout(ontologies: list[str], phrases: list[str], args) -> pd.DataFrame:
    from sklearn.decomposition import PCA
    import umap

    frames, blocks = [], []
    for ontology in ontologies:
        keys, vectors = read_vectors(ontology_db(ontology),
                                     "SELECT uri, name, vector FROM embeddings WHERE vector IS NOT NULL")
        frames.append(pd.DataFrame({"kind": "term", "ontology": ontology,
                                    "uri": [k[0] for k in keys], "name": [k[1] for k in keys]}))
        blocks.append(vectors)
        print(f"  {ontology}: {len(keys):,} terms", flush=True)

    keys, vectors = read_vectors(PHRASE_DB, "SELECT text, vector FROM input_embeddings")
    wanted = set(phrases)
    keep = [i for i, k in enumerate(keys) if k[0] in wanted]
    frames.append(pd.DataFrame({"kind": "phrase", "ontology": None, "uri": None,
                                "name": [keys[i][0] for i in keep]}))
    blocks.append(vectors[keep])
    print(f"  phrases: {len(keep):,} of {len(wanted):,} embedded", flush=True)

    X = np.vstack(blocks)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    print(f"PCA on {X.shape} ...", flush=True)
    X = PCA(n_components=50, random_state=0).fit_transform(X)
    print("UMAP ...", flush=True)
    coords = umap.UMAP(n_neighbors=args.n_neighbors, min_dist=args.min_dist, metric="cosine",
                       random_state=0, verbose=True).fit_transform(X)
    layout = pd.concat(frames, ignore_index=True)
    layout["x"], layout["y"] = coords[:, 0], coords[:, 1]
    return layout


def style_map_axis(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal", adjustable="datalim")


def term_grid(n_ontologies: int):
    """The fixed grid both small-multiple term figures share: an overview panel, then one
    panel per ontology, the same size and positions, so the two figures align on slides."""
    ncols = 4
    nrows = math.ceil((n_ontologies + 1) / ncols)
    fig = plt.figure(figsize=(4.2 * ncols, 4.2 * nrows + 0.8))
    axes = fig.subplots(nrows, ncols, gridspec_kw=dict(left=0.01, right=0.99, top=0.97, bottom=0.07,
                                                       wspace=0.05, hspace=0.12)).ravel()
    for ax in axes[n_ontologies + 1:]:
        ax.axis("off")
    return fig, axes


def save_fixed(fig, path: Path) -> None:
    # No tight bbox: the grid must keep the same size in every figure that uses it.
    with plt.rc_context({"savefig.bbox": "standard"}):
        save(fig, path)


def plot_terms(layout: pd.DataFrame, terms: pd.DataFrame, metas: dict, ontologies: list[str], out: Path) -> None:
    cloud = layout[layout["kind"] == "term"]
    counts = terms.dropna(subset=["uri"]).groupby(["ontology", "uri"])["count"].sum()
    norm = LogNorm(vmin=1, vmax=counts.max())
    fig, axes = term_grid(len(ontologies))
    point = dict(s=1.5, linewidths=0, rasterized=True)

    overview = axes[0]
    overview.scatter(cloud["x"], cloud["y"], color=UNUSED, alpha=0.35, **point)
    overview.set_title(f"All terms  ·  {len(cloud):,} across {len(ontologies)} ontologies", fontsize=10)
    style_map_axis(overview)

    scatter = None
    for ax, ontology in zip(axes[1:], ontologies):
        own = cloud[cloud["ontology"] == ontology].copy()
        own["count"] = [counts.get((ontology, uri), 0) for uri in own["uri"]]
        used = own[own["count"] > 0].sort_values("count")
        ax.scatter(cloud["x"], cloud["y"], color=CLOUD, **point)
        ax.scatter(own.loc[own["count"] == 0, "x"], own.loc[own["count"] == 0, "y"], color=UNUSED, **point)
        scatter = ax.scatter(used["x"], used["y"], c=used["count"], cmap=COUNT_CMAP, norm=norm,
                             s=5, linewidths=0, rasterized=True)
        n_terms = metas.get(ontology, {}).get("n_terms", len(own))
        ax.set_title(f"{display(ontology)}  ·  {len(used):,} of {n_terms:,} terms used", fontsize=10)
        style_map_axis(ax)

    if scatter is not None:
        cax = fig.add_axes([0.25, 0.03, 0.5, 0.012])
        cbar = fig.colorbar(scatter, cax=cax, orientation="horizontal")
        cbar.set_label("ToxValDB toxicological effects mapped to the term (log scale)", color=TEXT_2)
        cbar.outline.set_visible(False)
    save_fixed(fig, out)


def term_counts(layout: pd.DataFrame, terms: pd.DataFrame) -> pd.Series:
    """Effects mapped to each term in the layout, 0 for unused terms."""
    counts = terms.dropna(subset=["uri"]).groupby(["ontology", "uri"])["count"].sum()
    cloud = layout[layout["kind"] == "term"]
    keys = pd.MultiIndex.from_arrays([cloud["ontology"], cloud["uri"]])
    return pd.Series(counts.reindex(keys).fillna(0).to_numpy(), index=cloud.index)


def density_peak(x: pd.Series, y: pd.Series, bins: int = 60) -> tuple[float, float]:
    from scipy.ndimage import gaussian_filter

    # Smoothed, so a small ontology is labelled at its main cluster, not at a few stray points.
    hist, xe, ye = np.histogram2d(x, y, bins=bins)
    hist = gaussian_filter(hist, sigma=2)
    i, j = np.unravel_index(hist.argmax(), hist.shape)
    return (xe[i] + xe[i + 1]) / 2, (ye[j] + ye[j + 1]) / 2


def place_labels(anchors: dict[str, tuple[float, float]], box_w: dict[str, float], box_h: float) -> dict:
    """Greedy non-overlapping label spots, nearest free spot to each anchor (largest ontology first)."""
    placed: dict[str, tuple[float, float]] = {}
    steps = [(0, 0)] + [(dx * r, dy * r) for r in range(1, 12)
                        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1))]
    for name, (ax_, ay) in anchors.items():
        for dx, dy in steps:
            cx, cy = ax_ + dx * box_w[name] * 0.6, ay + dy * box_h * 1.2
            if all(abs(cx - px) > (box_w[name] + box_w[other]) / 2 or abs(cy - py) > box_h
                   for other, (px, py) in placed.items()):
                placed[name] = (cx, cy)
                break
        else:
            placed[name] = (ax_, ay)
    return placed


def ontology_colors(cloud: pd.DataFrame, ontologies: list[str]) -> dict[str, str]:
    """One colour per ontology, assigned by size, shared by every by-ontology figure."""
    by_size = sorted(ontologies, key=lambda o: -(cloud["ontology"] == o).sum())
    return dict(zip(by_size, ONTOLOGY_COLORS))


def shuffled(points: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Points in a fixed random order: drawn ontology by ontology, the last one drawn
    would cover the others wherever they overlap and look predominant."""
    return points.sample(frac=1, random_state=seed)


def draw_terms_by_ontology(ax, cloud: pd.DataFrame, colors: dict[str, str], *, s: float = 1.5,
                           alpha: float = 0.7, labels: bool = True) -> None:
    """Every term in its ontology's colour, in random order; optionally a label box per
    ontology where it is densest, moved off any other label, with a leader line when moved."""
    points = shuffled(cloud)
    ax.scatter(points["x"], points["y"], color=points["ontology"].map(colors).to_list(), s=s, alpha=alpha,
               linewidths=0, rasterized=True)
    style_map_axis(ax)
    if not labels:
        return
    by_size = list(colors)  # largest first: it gets the free spot nearest its anchor
    xspan = cloud["x"].max() - cloud["x"].min()
    yspan = cloud["y"].max() - cloud["y"].min()
    anchors = {o: density_peak(*(cloud.loc[cloud["ontology"] == o, ["x", "y"]].T.to_numpy())) for o in by_size}
    box_w = {o: (len(display(o)) * 0.014 + 0.02) * xspan for o in by_size}
    spots = place_labels(anchors, box_w, 0.035 * yspan)
    for ontology in by_size:
        (ax_, ay), (lx, ly) = anchors[ontology], spots[ontology]
        if (ax_, ay) != (lx, ly):
            ax.plot([ax_, lx], [ay, ly], color=TEXT_2, linewidth=0.8, zorder=4)
        ax.text(lx, ly, display(ontology), ha="center", va="center", fontsize=9, fontweight="bold",
                color="#0b0b0b", zorder=5, bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                                                     edgecolor=colors[ontology], linewidth=1.5, alpha=0.95))


def draw_terms_by_count(ax, cloud: pd.DataFrame, counts: pd.Series, *, s: float = 3):
    """Unused terms as the grey cloud, used terms coloured by effect count (log scale).
    Drawn by count, highest on top, so the most used terms stay visible."""
    used = cloud.assign(count=counts)
    used = used[used["count"] > 0].sort_values("count")
    ax.scatter(cloud["x"], cloud["y"], color=CLOUD, s=1.5, linewidths=0, rasterized=True)
    sc = ax.scatter(used["x"], used["y"], c=used["count"], cmap=COUNT_CMAP,
                    norm=LogNorm(vmin=1, vmax=used["count"].max()), s=s, linewidths=0, rasterized=True)
    style_map_axis(ax)
    return sc


def draw_ontology_panel(ax, cloud: pd.DataFrame, ontology: str, color: str, title: str, *, s: float = 3) -> None:
    """One ontology's terms in its colour over the grey cloud of all terms."""
    own = cloud[cloud["ontology"] == ontology]
    ax.scatter(cloud["x"], cloud["y"], color=CLOUD, s=1.5, linewidths=0, rasterized=True)
    ax.scatter(own["x"], own["y"], color=color, s=s, linewidths=0, rasterized=True)
    ax.set_title(title, fontsize=10)
    style_map_axis(ax)


def plot_terms_by_ontology(layout: pd.DataFrame, metas: dict, ontologies: list[str], out: Path) -> None:
    """One panel per ontology: all its terms in its colour over the grey cloud of all terms.
    Same grid and order as plot_terms, so the two figures align panel for panel."""
    cloud = layout[layout["kind"] == "term"]
    colors = ontology_colors(cloud, ontologies)
    fig, axes = term_grid(len(ontologies))

    overview = axes[0]
    draw_terms_by_ontology(overview, cloud, colors, labels=False)
    overview.set_title(f"All terms  ·  {len(cloud):,} across {len(ontologies)} ontologies", fontsize=10)

    for ax, ontology in zip(axes[1:], ontologies):
        n_terms = metas.get(ontology, {}).get("n_terms", (cloud["ontology"] == ontology).sum())
        draw_ontology_panel(ax, cloud, ontology, colors[ontology], f"{display(ontology)}  ·  {n_terms:,} terms")
    fig.text(0.5, 0.035, "Colour = ontology, as in the combined map", ha="center", va="center",
             fontsize=10, color=TEXT_2)
    save_fixed(fig, out)


def plot_terms_combined(layout: pd.DataFrame, terms: pd.DataFrame, ontologies: list[str], out: Path) -> None:
    """A: all terms, used ones coloured by effect count. B: the same map coloured by ontology."""
    cloud = layout[layout["kind"] == "term"]
    counts = term_counts(layout, terms)
    colors = ontology_colors(cloud, ontologies)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(20, 10.5))
    sc = draw_terms_by_count(ax_a, cloud, counts)
    ax_a.set_title(f"A  Terms used by ToxValDB effects  ·  {(counts > 0).sum():,} of {len(cloud):,}", fontsize=13)
    cbar = fig.colorbar(sc, ax=ax_a, orientation="horizontal", fraction=0.04, pad=0.02, aspect=40)
    cbar.set_label("ToxValDB toxicological effects mapped to the term (log scale); grey = unused", color=TEXT_2)
    cbar.outline.set_visible(False)

    draw_terms_by_ontology(ax_b, cloud, colors)
    ax_b.set_title("B  Terms by ontology", fontsize=13)
    handles = [Line2D([], [], marker="o", linestyle="", color=colors[o], markersize=5,
                      label=f"{display(o)} ({(cloud['ontology'] == o).sum():,})") for o in colors]
    ax_b.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=5, frameon=False,
                fontsize=9, handletextpad=0.3, columnspacing=1.2)
    save(fig, out)


def plot_phrases(layout: pd.DataFrame, phrases: pd.DataFrame, out: Path) -> None:
    cloud = layout[layout["kind"] == "term"]
    points = layout[layout["kind"] == "phrase"].copy()
    k = phrase_sets(phrases).map(len)
    points["k"] = points["name"].map(k).fillna(0).astype(int)
    kmax = max(int(points["k"].max()), 1)

    fig, ax = plt.subplots(figsize=(11, 10))
    ax.scatter(cloud["x"], cloud["y"], color=CLOUD, s=1.5, linewidths=0, rasterized=True)
    mapped = points[points["k"] > 0].sort_values("k")
    cmap = LinearSegmentedColormap.from_list("k", ["#b7d3f6", "#2a78d6", BLUE_DARK])
    norm = BoundaryNorm(np.arange(0.5, kmax + 1.5), cmap.N)
    sc = ax.scatter(mapped["x"], mapped["y"], c=mapped["k"], cmap=cmap, norm=norm,
                    s=7, linewidths=0, rasterized=True)
    none = points[points["k"] == 0]
    ax.scatter(none["x"], none["y"], color=UNMAPPED_ANY, s=14, edgecolors="white", linewidths=0.4,
               rasterized=True, label=f"Mapped by no ontology ({len(none):,})", zorder=3)
    ax.scatter([], [], color=CLOUD, s=20, label="Ontology terms (all)")
    style_map_axis(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=9, markerscale=1.5)
    cbar = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02, aspect=40,
                        ticks=range(1, kmax + 1))
    cbar.set_label("Ontologies mapping the toxicological effect", color=TEXT_2)
    cbar.outline.set_visible(False)
    save(fig, out)


def main() -> None:
    args = parse_args()
    configure_style()
    cache_dir = args.output_dir / "cache"
    phrases, terms, metas = load_cache(cache_dir)
    ontologies = [o for o in (args.ontologies or default_ontologies()) if o in metas]

    layout_file = cache_dir / "umap_coords.parquet"
    if args.rebuild_layout or not layout_file.exists():
        layout = compute_layout(ontologies, list(phrases["phrase"].unique()), args)
        layout.to_parquet(layout_file, index=False)
    layout = pd.read_parquet(layout_file)
    missing = set(ontologies) - set(layout["ontology"].dropna())
    if missing:
        raise SystemExit(f"Cached layout lacks {sorted(missing)}; rerun with --rebuild_layout.")

    plot_terms(layout, terms, metas, ontologies, args.output_dir / "embedding_map_terms.png")
    plot_terms_combined(layout, terms, ontologies, args.output_dir / "embedding_map_terms_combined.png")
    plot_terms_by_ontology(layout, metas, ontologies, args.output_dir / "embedding_map_terms_by_ontology.png")
    plot_phrases(layout, phrases, args.output_dir / "embedding_map_phrases.png")


if __name__ == "__main__":
    main()
