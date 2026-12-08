#!/usr/bin/env python3
"""
Build the two MP phenotype profiles the knockout comparison works on.

  chemical  every MP term the LLM explicitly accepted for a rodent ToxValDB
            effect, per DTXSID. Effects flagged NEGATIVE (no effect observed)
            are dropped.
  gene      every MP term IMPC called significant for a knockout line, per
            mouse gene; optionally also every MP term MGI curated from the
            literature for a whole-body null allele of one gene.

Both sides are keyed by MP ID: the classifier names terms by label, so labels
are resolved against the same MP snapshot the classifier was built from.
IMPC calls made against an older MP release are moved onto their replacement
term when MP obsoleted them, and dropped when there is none.

Tables written to <output_dir>:
  mp_terms.parquet          id, label, obsolete, replaced_by
  mp_edges.parquet          child -> parent (is_a)
  toxval_annotations.parquet  one row per (record, accepted term)
  impc_annotations.parquet    one row per IMPC significant call
  mgi_annotations.parquet     one row per MGI literature annotation (with --mgi_*)
"""
from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

import pandas as pd
import polars as pl
import rdflib
from rdflib.namespace import OWL, RDFS

SCRIPT_DIR = Path(__file__).resolve().parent
TOXVALDB_ROOT = SCRIPT_DIR.parents[3]
EVAL_SCRIPTS = TOXVALDB_ROOT / "03.evaluation" / "modules" / "03.eval_results" / "scripts"
sys.path.insert(0, str(EVAL_SCRIPTS))

from cross_ontology_data import explicit_accepted  # noqa: E402
from gen_mapping_success_depth import iter_json_object_items  # noqa: E402

OBO = "http://purl.obolibrary.org/obo/"
REPLACED_BY = rdflib.URIRef(OBO + "IAO_0100001")

RODENTS = ["Rat", "Mouse", "Hamster", "Guinea Pig"]
TOXVAL_COLUMNS = [
    "DTXSID", "CASRN", "NAME", "SOURCE", "SPECIES_COMMON", "STUDY_TYPE",
    "EXPOSURE_ROUTE", "TOXVAL_TYPE", "TOXICOLOGICAL_EFFECT_LLM_CLEANED", "NEGATIVE",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--classified_csv", required=True, type=Path,
                   help="ToxValDB_Classified_mp_*.csv; only its metadata columns are read")
    p.add_argument("--reasoning_json", required=True, type=Path,
                   help="ToxValDB_Reasoning_mp_*.json")
    p.add_argument("--mp_file", required=True, type=Path,
                   help="The MP snapshot the classifier was built from")
    p.add_argument("--mp_format", default="turtle", help="rdflib format of --mp_file")
    p.add_argument("--impc_csv", required=True, type=Path,
                   help="IMPC genotype-phenotype-assertions-ALL.csv.gz")
    p.add_argument("--mgi_genepheno", type=Path, default=None,
                   help="MGI_GenePheno.rpt; adds MGI's literature knockouts")
    p.add_argument("--mgi_alleles", type=Path, default=None,
                   help="MGI_PhenotypicAllele.rpt, for each allele's type")
    p.add_argument("--output_dir", required=True, type=Path)
    return p.parse_args()


def mp_id(uri) -> str | None:
    text = str(uri)
    if not text.startswith(OBO + "MP_"):
        return None
    return "MP:" + text.rsplit("_", 1)[-1]


def load_mp(mp_file: Path, mp_format: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse MP into a term table and its is_a edges.

    Args:
        mp_file (Path): The MP snapshot.
        mp_format (str): Its rdflib format.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Terms (id, label, obsolete,
        replaced_by) and edges (child, parent), both restricted to MP IDs.
    """
    print(f"Parsing {mp_file}", flush=True)
    g = rdflib.Graph()
    g.parse(str(mp_file), format=mp_format)

    terms: dict[str, dict] = {}
    for s, o in g.subject_objects(RDFS.label):
        term = mp_id(s)
        if term is None or getattr(o, "language", None) not in (None, "en"):
            continue
        terms[term] = {"id": term, "label": str(o).lower().strip(), "obsolete": False, "replaced_by": None}
    for s, o in g.subject_objects(OWL.deprecated):
        term = mp_id(s)
        if term in terms and str(o).lower() == "true":
            terms[term]["obsolete"] = True
    for s, o in g.subject_objects(REPLACED_BY):
        term = mp_id(s)
        if term in terms:
            # replaced_by is written either as an IRI or as a CURIE literal
            terms[term]["replaced_by"] = mp_id(o) or str(o).replace("_", ":")

    edges = [
        {"child": mp_id(s), "parent": mp_id(o)}
        for s, o in g.subject_objects(RDFS.subClassOf)
        if mp_id(s) in terms and mp_id(o) in terms
    ]
    term_df = pd.DataFrame(terms.values())
    print(f"  {len(term_df):,} MP terms ({term_df['obsolete'].sum():,} obsolete), {len(edges):,} is_a edges",
          flush=True)
    return term_df, pd.DataFrame(edges)


def phrase_terms(reasoning_json: Path, label_to_id: dict[str, str]) -> pd.DataFrame:
    """Resolve every classified phrase to the MP IDs the LLM explicitly accepted.

    Args:
        reasoning_json (Path): The MP reasoning JSON.
        label_to_id (dict[str, str]): Lowercased live MP label -> MP ID.

    Returns:
        pd.DataFrame: One row per (phrase, mp_id).
    """
    rows, unresolved = [], set()
    for phrase, info in iter_json_object_items(reasoning_json):
        for label in explicit_accepted(info):
            term = label_to_id.get(label)
            if term is None:
                unresolved.add(label)
                continue
            rows.append({"phrase": phrase, "mp_id": term})
    if unresolved:
        print(f"WARNING: {len(unresolved):,} accepted labels have no live MP term, e.g. "
              f"{sorted(unresolved)[:5]}", file=sys.stderr, flush=True)
    return pd.DataFrame(rows).drop_duplicates()


def load_toxval(classified_csv: Path, phrases: pd.DataFrame) -> pd.DataFrame:
    """Attach accepted MP terms to every rodent, non-negative ToxValDB record.

    Args:
        classified_csv (Path): The MP classified CSV.
        phrases (pd.DataFrame): Output of phrase_terms.

    Returns:
        pd.DataFrame: One row per (record, mp_id); records keep their row index
        as `record` so repeated studies of one chemical stay distinguishable.
    """
    print(f"Reading metadata from {classified_csv}", flush=True)
    meta = (
        pl.read_csv(classified_csv, columns=TOXVAL_COLUMNS, infer_schema=False)
        .with_row_index("record")
        .filter(pl.col("SPECIES_COMMON").is_in(RODENTS))
        .filter(pl.col("NEGATIVE") != "true")
        .filter(pl.col("DTXSID").is_not_null() & pl.col("TOXICOLOGICAL_EFFECT_LLM_CLEANED").is_not_null())
        .to_pandas()
    )
    print(f"  {len(meta):,} rodent non-negative records, {meta['DTXSID'].nunique():,} chemicals", flush=True)
    merged = meta.merge(phrases, left_on="TOXICOLOGICAL_EFFECT_LLM_CLEANED", right_on="phrase", how="inner")
    print(f"  {merged['record'].nunique():,} records map to at least one MP term, "
          f"{merged['DTXSID'].nunique():,} chemicals", flush=True)
    return merged.drop(columns=["phrase", "NEGATIVE"])


def to_live_terms(ids: pd.Series, terms: pd.DataFrame) -> pd.Series:
    """Move MP IDs onto live terms: obsolete ones to their replacement, else None."""
    live = set(terms.loc[~terms["obsolete"], "id"])
    replacement = terms.dropna(subset=["replaced_by"]).set_index("id")["replaced_by"].to_dict()
    moved = ids.map(lambda t: t if t in live else replacement.get(t))
    return moved.where(moved.isin(live))


def load_impc(impc_csv: Path, terms: pd.DataFrame) -> pd.DataFrame:
    """Read IMPC significant calls and move them onto live MP terms.

    Args:
        impc_csv (Path): genotype-phenotype-assertions-ALL.csv.gz.
        terms (pd.DataFrame): The MP term table.

    Returns:
        pd.DataFrame: IMPC calls with `mp_id` set to a live MP term.
    """
    with gzip.open(impc_csv, "rt") as handle:
        impc = pd.read_csv(handle, dtype=str)
    impc = impc[impc["mp_term_id"].notna() & impc["marker_symbol"].notna()].copy()
    impc["mp_id"] = to_live_terms(impc["mp_term_id"], terms)

    moved = (impc["mp_id"].notna() & (impc["mp_id"] != impc["mp_term_id"])).sum()
    dropped = impc["mp_id"].isna().sum()
    print(f"IMPC: {len(impc):,} calls, {impc['marker_symbol'].nunique():,} genes; "
          f"{moved:,} moved to a replacement term, {dropped:,} dropped (obsolete, no replacement)", flush=True)
    keep = ["marker_accession_id", "marker_symbol", "zygosity", "sex", "phenotyping_center",
            "procedure_name", "parameter_name", "mp_term_id", "mp_id", "p_value", "effect_size"]
    return impc.dropna(subset=["mp_id"])[keep]


def load_mgi(genepheno: Path, alleles: Path, terms: pd.DataFrame) -> pd.DataFrame:
    """Read MGI's literature annotations of whole-body null alleles.

    MGI also carries a copy of IMPC's calls; those rows cite no PubMed ID, so
    keeping only rows that cite one leaves MGI's own literature curation. A
    genotype is kept when it involves one gene, no transgene (so no Cre and no
    tissue-specific loss), and every mutant allele in it is Null/knockout, which
    is the loss of function an inhibitor is meant to mimic.

    Args:
        genepheno (Path): MGI_GenePheno.rpt.
        alleles (Path): MGI_PhenotypicAllele.rpt.
        terms (pd.DataFrame): The MP term table.

    Returns:
        pd.DataFrame: One row per kept annotation, `mp_id` on a live MP term.
    """
    cols = ["allelic_composition", "allele_symbols", "allele_ids", "background", "mp_term_id",
            "pubmed_id", "marker_accession_id", "genotype_id"]
    mgi = pd.read_csv(genepheno, sep="\t", header=None, names=cols, usecols=range(8), dtype=str)
    # The header is '#' lines; comment="#" would also cut lines with '#' inside
    with open(alleles, encoding="utf-8") as handle:
        rows = [line.rstrip("\n").split("\t") for line in handle if not line.startswith("#")]
    allele = pd.DataFrame([r[:8] for r in rows if len(r) >= 8]).iloc[:, [0, 4, 5, 6, 7]]
    allele.columns = ["allele_id", "attributes", "_", "marker_accession_id", "marker_symbol"]
    allele = allele.replace("", None)
    null_alleles = set(allele.loc[allele["attributes"].fillna("").str.contains("Null/knockout"), "allele_id"])
    known_alleles = set(allele["allele_id"])
    symbol = allele.dropna(subset=["marker_accession_id"]).drop_duplicates("marker_accession_id")
    symbol = symbol.set_index("marker_accession_id")["marker_symbol"]

    total = len(mgi)
    mgi = mgi[mgi["pubmed_id"].notna()]
    literature = len(mgi)
    mgi = mgi[mgi["marker_accession_id"].notna() & ~mgi["marker_accession_id"].str.contains("|", regex=False)]
    mgi = mgi[~mgi["allelic_composition"].str.contains("Tg(", regex=False)]
    # Wild-type alleles are not in the allele report; every listed mutant must be null
    mutants = mgi["allele_ids"].str.split("|").map(lambda ids: [i for i in ids if i in known_alleles])
    mgi = mgi[mutants.map(lambda ids: bool(ids) and all(i in null_alleles for i in ids))].copy()

    mgi["marker_symbol"] = mgi["marker_accession_id"].map(symbol)
    mgi["mp_id"] = to_live_terms(mgi["mp_term_id"], terms)
    mgi = mgi.dropna(subset=["marker_symbol", "mp_id"])
    print(f"MGI: {total:,} annotations, {literature:,} cite a paper; {len(mgi):,} kept on whole-body "
          f"null alleles of one gene, {mgi['marker_symbol'].nunique():,} genes", flush=True)
    return mgi[["marker_accession_id", "marker_symbol", "allele_symbols", "allelic_composition",
                "pubmed_id", "mp_term_id", "mp_id"]]


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    terms, edges = load_mp(args.mp_file, args.mp_format)
    terms.to_parquet(args.output_dir / "mp_terms.parquet", index=False)
    edges.to_parquet(args.output_dir / "mp_edges.parquet", index=False)

    live = terms[~terms["obsolete"]]
    label_to_id = dict(zip(live["label"], live["id"]))

    phrases = phrase_terms(args.reasoning_json, label_to_id)
    print(f"{phrases['phrase'].nunique():,} phrases carry {len(phrases):,} accepted MP terms", flush=True)
    load_toxval(args.classified_csv, phrases).to_parquet(args.output_dir / "toxval_annotations.parquet", index=False)

    load_impc(args.impc_csv, terms).to_parquet(args.output_dir / "impc_annotations.parquet", index=False)
    if args.mgi_genepheno and args.mgi_alleles:
        load_mgi(args.mgi_genepheno, args.mgi_alleles, terms).to_parquet(
            args.output_dir / "mgi_annotations.parquet", index=False)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
