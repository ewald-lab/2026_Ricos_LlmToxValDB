#!/usr/bin/env python3
"""
Attach the known molecular targets of ToxValDB chemicals, as mouse genes.

  DTXSID --UniChem--> ChEMBL molecule --hierarchy--> parent molecule
         --mechanism of any form of that parent--> target --> gene symbol
         --MGI orthology--> mouse gene

ChEMBL records a mechanism on the form of a drug that was approved, often a
salt, while UniChem may list the DTXSID under the free base or another salt.
All forms of one parent share the active molecule, so a chemical takes the
mechanisms recorded on any of them. Human targets reach mouse through MGI's
human-mouse orthology; mouse targets are used as they are, and rat targets by
symbol, which MGI and RGD keep aligned.

Mechanisms come from two sources, told apart by the `curation` column:

  manual      ChEMBL's drug_mechanism table, curated by hand.
  electronic  Open Targets mechanisms marked curation = "electronic": inferred
              from trial registrations and the literature for drugs ChEMBL has
              no mechanism for. Open Targets' "manual" rows are ChEMBL's own
              and are not read again. Optional (--open_targets_moa).

Each mechanism carries ChEMBL's action class: NEGATIVE MODULATOR (inhibitor,
antagonist, blocker, ...) is the direction a knockout mimics, POSITIVE
MODULATOR (agonist, activator, ...) the opposite one.

Table written to <output_dir>:
  chemical_targets.parquet  one row per (DTXSID, mechanism, mouse gene)
"""
from __future__ import annotations

import argparse
import gzip
import sqlite3
from pathlib import Path

import pandas as pd

TAXA = {9606: "human", 10090: "mouse", 10116: "rat"}
HUMAN = 9606

# Every mechanism with a gene target, keyed by the parent of the molecule it is
# recorded on. A molecule outside molecule_hierarchy is its own parent.
MECHANISM_SQL = """
SELECT rmd.chembl_id         AS recorded_on_chembl_id,
       pmd.chembl_id         AS parent_chembl_id,
       dm.mechanism_of_action,
       dm.action_type,
       at.parent_type        AS action_class,
       dm.direct_interaction,
       td.chembl_id          AS target_chembl_id,
       td.pref_name          AS target_name,
       td.target_type,
       cs.tax_id             AS target_tax_id,
       syn.component_synonym AS gene_symbol
FROM drug_mechanism dm
JOIN molecule_dictionary rmd    ON rmd.molregno = dm.molregno
LEFT JOIN molecule_hierarchy mh ON mh.molregno = dm.molregno
JOIN molecule_dictionary pmd    ON pmd.molregno = COALESCE(mh.parent_molregno, dm.molregno)
JOIN action_type at             ON at.action_type = dm.action_type
JOIN target_dictionary td       ON td.tid = dm.tid
JOIN target_components tc       ON tc.tid = td.tid
JOIN component_sequences cs     ON cs.component_id = tc.component_id
JOIN component_synonyms syn     ON syn.component_id = tc.component_id AND syn.syn_type = 'GENE_SYMBOL'
"""

PARENT_SQL = """
SELECT md.chembl_id  AS chembl_id,
       pmd.chembl_id AS parent_chembl_id,
       pmd.pref_name AS drug_name,
       pmd.max_phase AS max_phase
FROM molecule_dictionary md
LEFT JOIN molecule_hierarchy mh ON mh.molregno = md.molregno
JOIN molecule_dictionary pmd    ON pmd.molregno = COALESCE(mh.parent_molregno, md.molregno)
WHERE md.chembl_id IN ({placeholders})
"""

KEEP = ["DTXSID", "chembl_id", "parent_chembl_id", "recorded_on_chembl_id", "drug_name", "max_phase",
        "mechanism_of_action", "action_type", "action_class", "direct_interaction", "target_chembl_id",
        "target_name", "target_type", "target_tax_id", "ensembl_id", "gene_symbol", "mouse_symbol",
        "curation", "source", "references"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--toxval_annotations", required=True, type=Path,
                   help="toxval_annotations.parquet from build_profiles.py")
    p.add_argument("--unichem", required=True, type=Path, help="UniChem src1src32 (ChEMBL -> CompTox)")
    p.add_argument("--chembl_db", required=True, type=Path, help="ChEMBL SQLite database")
    p.add_argument("--mgi_orthologs", required=True, type=Path, help="MGI HMD_HumanPhenotype.rpt")
    p.add_argument("--open_targets_moa", type=Path, default=None,
                   help="Open Targets drug_mechanism_of_action parquet; adds its electronic mechanisms")
    p.add_argument("--open_targets_target", type=Path, default=None,
                   help="Open Targets target parquet (Ensembl gene ID -> symbol)")
    p.add_argument("--open_targets_release", default=None, help="Open Targets release, e.g. 26.12")
    p.add_argument("--output_dir", required=True, type=Path)
    args = p.parse_args()
    if args.open_targets_moa and not (args.open_targets_target and args.open_targets_release):
        p.error("--open_targets_moa also needs --open_targets_target and --open_targets_release")
    return args


def load_unichem(path: Path, dtxsids: set[str]) -> pd.DataFrame:
    with gzip.open(path, "rt") as handle:
        table = pd.read_csv(handle, sep="\t", header=0, names=["chembl_id", "DTXSID"], dtype=str)
    return table[table["DTXSID"].isin(dtxsids)].drop_duplicates()


def load_parents(conn: sqlite3.Connection, chembl_ids: list[str]) -> pd.DataFrame:
    """ChEMBL molecule -> its parent molecule, with the parent's name and phase."""
    frames = []
    # SQLite caps bound parameters per statement
    for start in range(0, len(chembl_ids), 900):
        chunk = chembl_ids[start:start + 900]
        sql = PARENT_SQL.format(placeholders=",".join("?" * len(chunk)))
        frames.append(pd.read_sql_query(sql, conn, params=chunk))
    return pd.concat(frames, ignore_index=True)


def load_open_targets(moa_path: Path, target_path: Path, release: str) -> pd.DataFrame:
    """Open Targets' electronic mechanisms, one row per (molecule, human gene).

    Args:
        moa_path (Path): drug_mechanism_of_action parquet.
        target_path (Path): target parquet.
        release (str): Open Targets release, written to the `source` column.

    Returns:
        pd.DataFrame: recorded_on_chembl_id, the mechanism columns, ensembl_id,
        gene_symbol and the references (trial IDs, PMIDs) each mechanism cites.
    """
    moa = pd.read_parquet(moa_path)
    moa = moa[moa["curation"] == "electronic"].copy()
    moa["references"] = moa["references"].map(
        lambda refs: "; ".join(f"{ref['source']}:{i}" for ref in refs for i in sorted(set(ref["ids"])))
        if refs is not None else None)
    moa = moa.explode("chemblIds").explode("targets").dropna(subset=["chemblIds", "targets"])
    symbols = pd.read_parquet(target_path, columns=["id", "approvedSymbol"])
    moa["gene_symbol"] = moa["targets"].map(symbols.set_index("id")["approvedSymbol"])
    out = pd.DataFrame({
        "recorded_on_chembl_id": moa["chemblIds"],
        "mechanism_of_action": moa["mechanismOfAction"],
        "action_type": moa["actionType"],
        "target_name": moa["targetName"],
        "target_type": moa["targetType"].str.upper(),
        "target_tax_id": HUMAN,
        "ensembl_id": moa["targets"],
        "gene_symbol": moa["gene_symbol"],
        "curation": "electronic",
        "source": f"Open Targets {release}",
        "references": moa["references"],
    })
    return out.dropna(subset=["gene_symbol"]).reset_index(drop=True)


def load_mechanisms(args: argparse.Namespace, xref: pd.DataFrame) -> pd.DataFrame:
    """Every mechanism of the chemicals in `xref`, through their parent molecule.

    Args:
        args (argparse.Namespace): Parsed arguments (source paths).
        xref (pd.DataFrame): DTXSID <-> chembl_id pairs from UniChem.

    Returns:
        pd.DataFrame: One row per (DTXSID, chembl_id, mechanism, target gene).
    """
    with sqlite3.connect(f"file:{args.chembl_db}?mode=ro", uri=True) as conn:
        version = conn.execute("SELECT name FROM version WHERE name LIKE 'ChEMBL\\_%' ESCAPE '\\'").fetchone()[0]
        print(f"ChEMBL release: {version}", flush=True)
        mech = pd.read_sql_query(MECHANISM_SQL, conn)
        mech = mech.assign(ensembl_id=None, curation="manual", source=version, references=None)
        if args.open_targets_moa:
            electronic = load_open_targets(args.open_targets_moa, args.open_targets_target, args.open_targets_release)
            parents = load_parents(conn, sorted(electronic["recorded_on_chembl_id"].unique()))
            # A molecule this ChEMBL release does not hold has no parent to join on
            absent = ~electronic["recorded_on_chembl_id"].isin(parents["chembl_id"])
            print(f"Open Targets: {len(electronic):,} electronic (molecule, gene) rows, "
                  f"{electronic['recorded_on_chembl_id'].nunique():,} molecules; {absent.sum():,} rows dropped, "
                  f"{electronic.loc[absent, 'recorded_on_chembl_id'].nunique():,} molecules not in {version}", flush=True)
            electronic = electronic.merge(parents[["chembl_id", "parent_chembl_id"]],
                                          left_on="recorded_on_chembl_id", right_on="chembl_id").drop(columns="chembl_id")
            action_class = dict(conn.execute("SELECT action_type, parent_type FROM action_type"))
            electronic["action_class"] = electronic["action_type"].map(action_class)
            unknown = electronic["action_class"].isna()
            if unknown.any():
                print(f"Open Targets: {unknown.sum():,} rows dropped, action type not in ChEMBL: "
                      f"{sorted(electronic.loc[unknown, 'action_type'].unique())}", flush=True)
            mech = pd.concat([mech, electronic[~unknown]], ignore_index=True)
        chemicals = load_parents(conn, sorted(xref["chembl_id"].unique()))
    mech["target_tax_id"] = mech["target_tax_id"].astype("Int64")
    mech = xref.merge(chemicals, on="chembl_id").merge(mech, on="parent_chembl_id")
    # When several forms carry one mechanism, name the form closest to the
    # chemical: itself, then its parent, then the first of the others.
    mech["distance"] = 2 - (mech["recorded_on_chembl_id"] == mech["parent_chembl_id"]) \
        - 2 * (mech["recorded_on_chembl_id"] == mech["chembl_id"])
    return mech.sort_values(["DTXSID", "curation", "distance", "chembl_id", "recorded_on_chembl_id"],
                            ascending=[True, False, True, True, True]).drop(columns="distance")


def load_orthologs(path: Path) -> dict[str, set[str]]:
    """Human symbol -> mouse symbols, from MGI's HMD_HumanPhenotype report.

    Args:
        path (Path): HMD_HumanPhenotype.rpt (human symbol, entrez, mouse symbol, MGI, MP).

    Returns:
        dict[str, set[str]]: Upper-cased human symbol -> mouse symbols.
    """
    table = pd.read_csv(path, sep="\t", header=None, usecols=[0, 2], names=["human", "mouse"], dtype=str)
    table = table.dropna()
    orthologs: dict[str, set[str]] = {}
    for human, mouse in zip(table["human"], table["mouse"]):
        orthologs.setdefault(human.upper(), set()).add(mouse)
    return orthologs


def to_mouse(row: pd.Series, orthologs: dict[str, set[str]], mouse_upper: dict[str, str]) -> list[str]:
    symbol = row["gene_symbol"]
    species = TAXA.get(row["target_tax_id"])
    if species == "human":
        return sorted(orthologs.get(symbol.upper(), set()))
    if species in ("mouse", "rat"):
        hit = mouse_upper.get(symbol.upper())
        return [hit] if hit else []
    return []


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    toxval = pd.read_parquet(args.toxval_annotations, columns=["DTXSID", "NAME"]).drop_duplicates("DTXSID")
    xref = load_unichem(args.unichem, set(toxval["DTXSID"]))
    print(f"{xref['DTXSID'].nunique():,} of {len(toxval):,} rodent-profiled chemicals have a ChEMBL ID", flush=True)

    mech = load_mechanisms(args, xref)
    orthologs = load_orthologs(args.mgi_orthologs)
    mouse_upper = {m.upper(): m for ms in orthologs.values() for m in ms}
    mech["mouse_symbol"] = mech.apply(to_mouse, axis=1, orthologs=orthologs, mouse_upper=mouse_upper)
    mech = mech.explode("mouse_symbol").dropna(subset=["mouse_symbol"])

    # The sort in load_mechanisms puts a manual row before an electronic one
    out = mech[KEEP].drop_duplicates(["DTXSID", "mechanism_of_action", "action_type", "target_chembl_id",
                                      "ensembl_id", "mouse_symbol"])
    out = out.merge(toxval, on="DTXSID", how="left")
    out.to_parquet(args.output_dir / "chemical_targets.parquet", index=False)
    print(f"{out['DTXSID'].nunique():,} chemicals with a mechanism reaching {out['mouse_symbol'].nunique():,} "
          f"mouse genes", flush=True)
    for curation, group in out.groupby("curation", sort=False):
        other_form = (group["recorded_on_chembl_id"] != group["chembl_id"]) \
            & (group["recorded_on_chembl_id"] != group["parent_chembl_id"])
        print(f"  {curation}: {group['DTXSID'].nunique():,} chemicals, {group['mouse_symbol'].nunique():,} mouse genes, "
              f"{group.loc[other_form, 'DTXSID'].nunique():,} chemicals through another form of their parent; "
              f"action classes: {group.drop_duplicates(['DTXSID', 'action_class'])['action_class'].value_counts().to_dict()}",
              flush=True)


if __name__ == "__main__":
    main()
