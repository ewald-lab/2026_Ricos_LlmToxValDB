#!/usr/bin/env python3
"""
Compare chemical (ToxValDB, rodent) and knockout (IMPC, optionally MGI) MP profiles.

  Landscape   how often each top-level MP branch is hit by chemicals and by
              knockouts, and how much of the chemical annotation falls inside
              what an IMPC screen can observe at all.
  Bridge      per MP term, how many chemicals and knockouts share it.
  Similarity  simGIC between every chemical and every knockout gene: the
              information-content-weighted Jaccard of their ancestor-closed
              term sets.
  Validation  for chemicals with a known target, where the target's own
              knockout ranks among all knockouts. A knockout removes the
              protein, so an inhibitor should resemble it more than an agonist.
              Tested twice: on the manually curated mechanisms alone, and with
              the electronic ones added (see build_targets.py).

Similarity is computed inside the observable space, the ancestor closure of
every term the knockout source has called: a histopathology term no knockout
was ever scored for could only lower a chemical's score against every gene
alike. --knockouts picks the source: IMPC alone, MGI's literature alone, or
both, each gene then carrying the union of its terms. The
mortality/aging branch is left out on both sides, because a chemical's LD50
death and a knockout's preweaning lethality share "abnormal survival" without
saying anything about mechanism, and LD50s are most of ToxValDB.

Tables written to <output_dir>:
  summary.json                     headline numbers for the report
  branch_landscape.csv             per top-level branch: share of chemicals / genes
  term_bridge.csv                  per MP term: chemicals and genes annotated to it
  chemical_top_genes.csv           top knockout matches per informative chemical
  target_recovery.csv              per (chemical, target gene): rank among knockouts
  target_recovery_permutation.csv  permutation null per target set and drug action
  target_recovery_null_draws.npz   the null draws and per-chemical observed values
                                   behind it, for plot_target_recovery_null.py
"""
from __future__ import annotations

import argparse
import json
import re
import zlib
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = "MP:0000001"
MORTALITY = "MP:0010768"  # mortality/aging

# Narrower action groups than ChEMBL's action_class, by action_type: a
# receptor agonist and an enzyme activator are both POSITIVE MODULATORs, but
# only the agonist-receptor pair has a clear knockout analogue.
ACTION_TYPE_GROUPS = {
    "AGONIST": ["AGONIST", "PARTIAL AGONIST"],
    "ANTAGONIST": ["ANTAGONIST"],
}

# Target sets the validation is run on, by the curation of their mechanisms.
TARGET_SETS = {
    "manual": ["manual"],
    "manual+electronic": ["manual", "electronic"],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile_dir", required=True, type=Path,
                   help="Directory with build_profiles.py / build_targets.py outputs")
    p.add_argument("--output_dir", required=True, type=Path)
    p.add_argument("--species", nargs="+", default=None,
                   help="Restrict ToxValDB records to these SPECIES_COMMON values (default: all rodents)")
    p.add_argument("--knockouts", choices=["impc", "mgi", "both"], default="impc",
                   help="Knockout phenotypes to compare against")
    p.add_argument("--min_terms", type=int, default=3,
                   help="Distinct observable terms a chemical needs to be scored")
    p.add_argument("--top_k", type=int, default=25, help="Knockout matches kept per chemical")
    p.add_argument("--score", choices=["simgic", "gene_z"], default="simgic",
                   help="gene_z standardises each gene's simGIC across chemicals, so a knockout "
                        "with many phenotypes stops resembling every chemical")
    p.add_argument("--n_permutations", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# ── Ontology ─────────────────────────────────────────────────────────────────

def load_ontology(profile_dir: Path) -> tuple[nx.DiGraph, dict[str, str]]:
    terms = pd.read_parquet(profile_dir / "mp_terms.parquet")
    edges = pd.read_parquet(profile_dir / "mp_edges.parquet")
    G = nx.DiGraph()  # child -> parent
    G.add_nodes_from(terms.loc[~terms["obsolete"], "id"])
    G.add_edges_from(zip(edges["child"], edges["parent"]))
    return G, dict(zip(terms["id"], terms["label"]))


class Closure:
    """Memoised term -> {term and all its ancestors}."""

    def __init__(self, G: nx.DiGraph):
        self.G = G
        self.cache: dict[str, frozenset[str]] = {}

    def __call__(self, term: str) -> frozenset[str]:
        if term not in self.cache:
            self.cache[term] = frozenset(nx.descendants(self.G, term) | {term}) if term in self.G else frozenset()
        return self.cache[term]

    def of(self, terms) -> set[str]:
        out: set[str] = set()
        for t in terms:
            out |= self(t)
        return out


def top_branches(G: nx.DiGraph) -> list[str]:
    return sorted(G.predecessors(ROOT))


def most_specific(terms: set[str], closure: Closure) -> set[str]:
    """Drop every term that is an ancestor of another term in the set."""
    ancestors = set()
    for t in terms:
        ancestors |= closure(t) - {t}
    return terms - ancestors


# ── Profiles ─────────────────────────────────────────────────────────────────

def load_profiles(profile_dir: Path, species: list[str] | None, knockouts: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    tox = pd.read_parquet(profile_dir / "toxval_annotations.parquet")
    if species:
        tox = tox[tox["SPECIES_COMMON"].isin(species)]
    sources = ["impc", "mgi"] if knockouts == "both" else [knockouts]
    ko = pd.concat([
        pd.read_parquet(profile_dir / f"{source}_annotations.parquet", columns=["marker_symbol", "mp_id"])
        .assign(source=source)
        for source in sources
    ], ignore_index=True)
    return tox, ko


def term_sets(df: pd.DataFrame, key: str) -> dict[str, set[str]]:
    return df.groupby(key)["mp_id"].agg(set).to_dict()


def landscape(chem_sets: dict, gene_sets: dict, G: nx.DiGraph, labels: dict, closure: Closure) -> pd.DataFrame:
    rows = []
    branches = top_branches(G)
    chem_closed = {c: closure.of(s) for c, s in chem_sets.items()}
    gene_closed = {g: closure.of(s) for g, s in gene_sets.items()}
    for branch in branches:
        rows.append({
            "branch_id": branch,
            "branch": labels.get(branch, branch),
            "chemicals": sum(branch in s for s in chem_closed.values()),
            "genes": sum(branch in s for s in gene_closed.values()),
        })
    out = pd.DataFrame(rows)
    out["chemical_share"] = out["chemicals"] / len(chem_sets)
    out["gene_share"] = out["genes"] / len(gene_sets)
    return out.sort_values("chemical_share", ascending=False)


def term_bridge(tox: pd.DataFrame, ko: pd.DataFrame, labels: dict) -> pd.DataFrame:
    chem = tox.drop_duplicates(["DTXSID", "mp_id"]).groupby("mp_id").agg(
        n_chemicals=("DTXSID", "nunique"),
        example_chemicals=("NAME", lambda s: "; ".join(s.value_counts().index[:8])),
    )
    gene = ko.drop_duplicates(["marker_symbol", "mp_id"]).groupby("mp_id").agg(
        n_genes=("marker_symbol", "nunique"),
        genes=("marker_symbol", lambda s: "; ".join(sorted(set(s)))),
    )
    out = chem.join(gene, how="outer").fillna({"n_chemicals": 0, "n_genes": 0})
    out["label"] = out.index.map(labels)
    out = out.astype({"n_chemicals": int, "n_genes": int})
    return out.reset_index().sort_values(["n_chemicals", "n_genes"], ascending=False)


# ── Similarity ───────────────────────────────────────────────────────────────

def closed_matrix(sets: dict[str, set[str]], keys: list[str], space: list[str], closure: Closure) -> sparse.csr_matrix:
    col = {t: i for i, t in enumerate(space)}
    rows, cols = [], []
    for r, key in enumerate(keys):
        for t in closure.of(sets[key]):
            if t in col:
                rows.append(r)
                cols.append(col[t])
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(keys), len(space)))


def information_content(A: sparse.csr_matrix, B: sparse.csr_matrix) -> np.ndarray:
    """IC over chemicals and genes together: -log2 of the share annotated to a term."""
    counts = np.asarray(A.sum(axis=0)).ravel() + np.asarray(B.sum(axis=0)).ravel()
    n = A.shape[0] + B.shape[0]
    return -np.log2(np.clip(counts, 1, None) / n).astype(np.float32)


def simgic(A: sparse.csr_matrix, B: sparse.csr_matrix, ic: np.ndarray) -> np.ndarray:
    inter = (A.multiply(ic) @ B.T).toarray()
    size_a = A @ ic
    size_b = B @ ic
    union = size_a[:, None] + size_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def gene_z(sim: np.ndarray) -> np.ndarray:
    sd = sim.std(axis=0)
    return (sim - sim.mean(axis=0)) / np.where(sd > 0, sd, 1)


def percentile_ranks(row: np.ndarray) -> np.ndarray:
    """Share of the other genes each gene outscores, ties counted half."""
    order = pd.Series(row).rank(method="average").to_numpy()
    return (order - 1) / (len(row) - 1)


def shared_terms(chem_terms: set[str], gene_terms: set[str], space: set[str], closure: Closure,
                 ic_of: dict, labels: dict, n: int = 4) -> str:
    """The most specific terms a chemical and a gene share, most informative first."""
    shared = (closure.of(chem_terms) & space) & closure.of(gene_terms)
    specific = sorted(most_specific(shared, closure), key=lambda t: -ic_of.get(t, 0))[:n]
    return "; ".join(labels.get(t, t) for t in specific)


# ── Validation ───────────────────────────────────────────────────────────────

def target_recovery(sim: np.ndarray, chems: list[str], genes: list[str], targets: pd.DataFrame,
                    explain) -> pd.DataFrame:
    chem_idx = {c: i for i, c in enumerate(chems)}
    gene_idx = {g: i for i, g in enumerate(genes)}
    t = targets[targets["DTXSID"].isin(chem_idx) & targets["mouse_symbol"].isin(gene_idx)]
    # A pair both sources carry is kept as manual
    t = t.sort_values("curation", ascending=False, kind="stable")
    t = t.drop_duplicates(["DTXSID", "mouse_symbol", "action_class", "target_type"]).sort_index()
    rows = []
    for dtxsid, group in t.groupby("DTXSID"):
        pct = percentile_ranks(sim[chem_idx[dtxsid]])
        for rec in group.itertuples():
            g = gene_idx[rec.mouse_symbol]
            rows.append({
                "DTXSID": dtxsid, "NAME": rec.NAME, "drug_name": rec.drug_name,
                "mouse_symbol": rec.mouse_symbol, "action_type": rec.action_type,
                "action_class": rec.action_class, "mechanism_of_action": rec.mechanism_of_action,
                "target_type": rec.target_type, "curation": rec.curation,
                "score": float(sim[chem_idx[dtxsid], g]), "percentile": float(pct[g]),
                "rank": int((sim[chem_idx[dtxsid]] > sim[chem_idx[dtxsid], g]).sum()) + 1,
                "shared_terms": explain(dtxsid, rec.mouse_symbol),
            })
    return pd.DataFrame(rows)


def draws_key(action: str, target_types: str, target_set: str = "manual") -> str:
    """Key of one group in target_recovery_null_draws.npz.

    'positive_modulator__any' for the manual target set, and the same with the
    set appended for any other, e.g. 'positive_modulator__any__manual_electronic'.
    """
    parts = [action, target_types] + ([] if target_set == "manual" else [target_set])
    return "__".join(re.sub(r"\W+", "_", x.lower()).strip("_") for x in parts)


def permutation_null(recovery: pd.DataFrame, sim: np.ndarray, chems: list[str], genes: list[str],
                     n_perm: int, seed: int, target_set: str = "manual") -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Shuffle whole target sets between the chemicals of one group.

    This keeps how often each gene is a target, so a gene that resembles every
    chemical (a "hub" knockout with many phenotypes) cannot pass as a signal,
    and a set's size travels with it, so a channel blocker mapped to ten
    subunits gets no edge over a single-target drug.

    Two statistics per chemical: `auroc`, the mean percentile of its target
    genes, and `best`, the percentile of its best-ranked target. A drug acting
    on a multi-subunit receptor may phenocopy one subunit's knockout and not the
    rest, which the mean dilutes.

    Args:
        recovery (pd.DataFrame): Output of target_recovery.
        sim (np.ndarray): Chemical x gene score.
        chems (list[str]): Row keys of sim.
        genes (list[str]): Column keys of sim.
        n_perm (int): Number of permutations.
        seed (int): RNG seed.
        target_set (str): Name of the target set `recovery` holds, a key of
            TARGET_SETS; written to the table and into the draw keys.

    Groups are all drugs, each ChEMBL action class, and the agonists and
    antagonists of ACTION_TYPE_GROUPS; a drug with several mechanisms enters a
    group with only the targets of that group's action.

    Returns:
        tuple[pd.DataFrame, dict[str, np.ndarray]]: Per group (action, all or
        single-protein targets), the observed statistics and their permutation
        p-values; and, keyed by draws_key, '<key>__null' (n_perm x [auroc,
        best]) and '<key>__observed' (per-chemical mean target percentile).
    """
    chem_idx = {c: i for i, c in enumerate(chems)}
    gene_idx = {g: i for i, g in enumerate(genes)}
    single = recovery[recovery["target_type"] == "SINGLE PROTEIN"]
    groups = [("ALL", "any", recovery), ("ALL", "single protein", single)]
    for action_class, group in recovery.groupby("action_class"):
        groups.append((action_class, "any", group))
        groups.append((action_class, "single protein", group[group["target_type"] == "SINGLE PROTEIN"]))
    for action, action_types in ACTION_TYPE_GROUPS.items():
        group = recovery[recovery["action_type"].isin(action_types)]
        groups.append((action, "any", group))
        groups.append((action, "single protein", group[group["target_type"] == "SINGLE PROTEIN"]))

    rows = []
    draws: dict[str, np.ndarray] = {}
    for action, target_types, group in groups:
        sets = group.groupby("DTXSID")["mouse_symbol"].agg(lambda s: [gene_idx[g] for g in set(s)])
        if len(sets) < 5:
            continue
        keys = list(sets.index)
        pct = np.vstack([percentile_ranks(sim[chem_idx[c]]) for c in keys])
        target_lists = list(sets.values)

        def stats(assign: np.ndarray) -> tuple[float, float]:
            picked = [pct[i, target_lists[j]] for i, j in enumerate(assign)]
            return float(np.mean([p.mean() for p in picked])), float(np.mean([p.max() for p in picked]))

        # One stream per group, seeded by the group alone: a group holding the
        # same drugs in two target sets then gets the same shuffles, and its
        # p-values do not move with the size of the groups tested before it.
        rng = np.random.default_rng([seed, zlib.crc32(draws_key(action, target_types).encode())])
        auroc, best = stats(np.arange(len(keys)))
        null = np.array([stats(rng.permutation(len(keys))) for _ in range(n_perm)])
        key = draws_key(action, target_types, target_set)
        draws[f"{key}__null"] = null
        draws[f"{key}__observed"] = np.array([pct[i, t].mean() for i, t in enumerate(target_lists)])
        rows.append({
            "curation": target_set, "action": action, "target_types": target_types, "n_chemicals": len(keys),
            "mean_auroc": auroc, "auroc_null_mean": float(null[:, 0].mean()),
            "auroc_p": float((1 + (null[:, 0] >= auroc).sum()) / (1 + n_perm)),
            "mean_best": best, "best_null_mean": float(null[:, 1].mean()),
            "best_p": float((1 + (null[:, 1] >= best).sum()) / (1 + n_perm)),
            "share_target_top5pct": float(np.mean([pct[i, t].max() >= 0.95 for i, t in enumerate(target_lists)])),
            "share_target_top1pct": float(np.mean([pct[i, t].max() >= 0.99 for i, t in enumerate(target_lists)])),
        })
    return pd.DataFrame(rows), draws


# ── Top matches ──────────────────────────────────────────────────────────────

def top_matches(sim: np.ndarray, chems: list[str], genes: list[str], names: dict, explain, k: int) -> pd.DataFrame:
    rows = []
    for i, chem in enumerate(chems):
        for rank, j in enumerate(np.argsort(-sim[i])[:k], start=1):
            rows.append({
                "DTXSID": chem, "NAME": names.get(chem), "rank": rank, "gene": genes[j],
                "score": round(float(sim[i, j]), 4),
                "shared_terms": explain(chem, genes[j]),
            })
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    G, labels = load_ontology(args.profile_dir)
    closure = Closure(G)
    # G points child -> parent, so a term's subtree is its descendants in the reverse
    mortality_branch = set(nx.descendants(G.reverse(copy=False), MORTALITY)) | {MORTALITY}

    tox, ko = load_profiles(args.profile_dir, args.species, args.knockouts)
    names = tox.drop_duplicates("DTXSID").set_index("DTXSID")["NAME"].to_dict()
    chem_sets_all = term_sets(tox, "DTXSID")
    gene_sets_all = term_sets(ko, "marker_symbol")

    branches = landscape(chem_sets_all, gene_sets_all, G, labels, closure)
    branches.to_csv(args.output_dir / "branch_landscape.csv", index=False)
    term_bridge(tox, ko, labels).to_csv(args.output_dir / "term_bridge.csv", index=False)

    # Observable space: what the knockout source can call, minus mortality/aging
    ko_closed = closure.of(set(ko["mp_id"]))
    space_set = (ko_closed - mortality_branch) - {ROOT}
    space = sorted(space_set)

    observable = tox["mp_id"].isin(ko_closed)
    chem_sets = {c: s - mortality_branch for c, s in chem_sets_all.items()}
    gene_sets = {g: s - mortality_branch for g, s in gene_sets_all.items()}
    gene_sets = {g: s for g, s in gene_sets.items() if closure.of(s) & space_set}
    informative = sorted(c for c, s in chem_sets.items() if len(s & space_set) >= args.min_terms)
    genes = sorted(gene_sets)
    print(f"{len(informative):,} of {len(chem_sets):,} chemicals have >= {args.min_terms} observable "
          f"non-mortality terms; {len(genes):,} genes; space of {len(space):,} terms", flush=True)

    A = closed_matrix(chem_sets, informative, space, closure)
    B = closed_matrix(gene_sets, genes, space, closure)
    ic = information_content(A, B)
    ic_of = dict(zip(space, ic))
    sim = simgic(A, B, ic)

    gene_size = np.asarray(B.sum(axis=1)).ravel()
    hubness = float(np.corrcoef(gene_size, sim.mean(axis=0))[0, 1])
    if args.score == "gene_z":
        sim = gene_z(sim)

    def explain(chem: str, gene: str) -> str:
        return shared_terms(chem_sets[chem], gene_sets[gene], space_set, closure, ic_of, labels)

    top_matches(sim, informative, genes, names, explain, args.top_k).to_csv(args.output_dir / "chemical_top_genes.csv", index=False)

    summary = {
        "species": args.species or sorted(tox["SPECIES_COMMON"].unique()),
        "score": args.score,
        "knockouts": args.knockouts,
        "toxval_records": int(tox["record"].nunique()),
        "chemicals_profiled": len(chem_sets_all),
        "chemicals_informative": len(informative),
        "chemicals_only_mortality": int(sum(not s for s in chem_sets.values())),
        "genes_profiled": len(gene_sets_all),
        "genes_scored": len(genes),
        "distinct_terms_toxval": int(tox["mp_id"].nunique()),
        "distinct_terms_knockout": int(ko["mp_id"].nunique()),
        "distinct_terms_shared": len(set(tox["mp_id"]) & set(ko["mp_id"])),
        "toxval_annotations_in_knockout_closure": float(observable.mean()),
        "toxval_annotations_on_knockout_term": float(tox["mp_id"].isin(set(ko["mp_id"])).mean()),
        "observable_space_terms": len(space),
        "median_terms_per_chemical": float(np.median([len(s) for s in chem_sets_all.values()])),
        "median_terms_per_gene": float(np.median([len(s) for s in gene_sets_all.values()])),
        "gene_size_vs_mean_similarity_r": hubness,
    }

    targets_path = args.profile_dir / "chemical_targets.parquet"
    if targets_path.exists():
        targets = pd.read_parquet(targets_path)
        recovery = target_recovery(sim, informative, genes, targets, explain)
        recovery.to_csv(args.output_dir / "target_recovery.csv", index=False)
        nulls, draws = [], {}
        summary["chemicals_with_targets"], summary["chemicals_with_targets_scored"] = {}, {}
        for target_set, curations in TARGET_SETS.items():
            subset = recovery[recovery["curation"].isin(curations)] if len(recovery) else recovery
            null_set, draws_set = permutation_null(subset, sim, informative, genes, args.n_permutations,
                                                   args.seed, target_set)
            nulls.append(null_set)
            draws.update(draws_set)
            summary["chemicals_with_targets"][target_set] = int(
                targets.loc[targets["curation"].isin(curations), "DTXSID"].nunique())
            summary["chemicals_with_targets_scored"][target_set] = int(subset["DTXSID"].nunique()) if len(subset) else 0
        null = pd.concat(nulls, ignore_index=True)
        null.to_csv(args.output_dir / "target_recovery_permutation.csv", index=False)
        np.savez_compressed(args.output_dir / "target_recovery_null_draws.npz", **draws)
        summary["target_recovery"] = null.to_dict(orient="records")
        print(null.to_string(index=False), flush=True)

    with open(args.output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
