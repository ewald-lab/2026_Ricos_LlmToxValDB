#!/usr/bin/env python3
"""Check that every row of the derived target and knockout tables exists in the raw downloads.

Written independently of build_targets.py / build_profiles.py: plain lookups, no
shared code, so a bug there is not repeated here. Exits 1 if any row is missing.
"""
import argparse
import gzip
import sqlite3
import sys
from pathlib import Path

import pandas as pd

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--output_dir", required=True, type=Path, help="Tables of build_profiles.py / build_targets.py")
p.add_argument("--unichem", required=True, type=Path)
p.add_argument("--chembl_db", required=True, type=Path)
p.add_argument("--open_targets_moa", required=True, type=Path)
p.add_argument("--open_targets_target", required=True, type=Path)
p.add_argument("--mgi_orthologs", required=True, type=Path)
p.add_argument("--impc_csv", required=True, type=Path)
p.add_argument("--mgi_genepheno", required=True, type=Path)
args = p.parse_args()
out = args.output_dir

failures = 0


def report(name, bad, total):
    global failures
    failures += bad > 0
    status = "OK" if bad == 0 else "MISMATCH"
    print(f"[{status}] {name}: {total - bad:,}/{total:,} rows found in source")


# ---------------- Targets: both sources ----------------
t = pd.read_parquet(out / "chemical_targets.parquet")
print(f"chemical_targets: {len(t):,} rows, {t.DTXSID.nunique()} chemicals, {t.mouse_symbol.nunique()} mouse genes")
bad = (~t.curation.isin(["manual", "electronic"])).sum()
report("curation is manual or electronic", bad, len(t))
# Open Targets infers a mechanism only for a drug ChEMBL has none for, so the
# electronic rows can only add chemicals to the manual set, never targets to
# a chemical already in it
manual_chemicals = set(t.loc[t.curation == "manual", "DTXSID"])
bad = t[t.curation == "electronic"].DTXSID.isin(manual_chemicals).sum()
report("electronic: chemical has no manual mechanism", bad, (t.curation == "electronic").sum())

with gzip.open(args.unichem, "rt") as h:
    uni = pd.read_csv(h, sep="\t", header=0, names=["chembl_id", "DTXSID"], dtype=str)
uni_pairs = set(zip(uni.chembl_id, uni.DTXSID))
bad = sum((c, d) not in uni_pairs for c, d in zip(t.chembl_id, t.DTXSID))
report("UniChem DTXSID<->ChEMBL pairs", bad, len(t))

con = sqlite3.connect(f"file:{args.chembl_db}?mode=ro", uri=True)
print("ChEMBL version row:", con.execute("SELECT name, creation_date FROM version WHERE name LIKE 'ChEMBL_%'").fetchone())
mol = dict(con.execute("SELECT chembl_id, molregno FROM molecule_dictionary"))
parent = dict(con.execute("SELECT molregno, parent_molregno FROM molecule_hierarchy"))
names = dict(con.execute("SELECT chembl_id, pref_name FROM molecule_dictionary WHERE pref_name IS NOT NULL"))
at_class = dict(con.execute("SELECT action_type, parent_type FROM action_type"))


def parent_of(chembl_id):
    molregno = mol.get(chembl_id)
    return parent.get(molregno, molregno)


# The chemical, its stated parent and the molecule the mechanism is recorded on are one family
bad_family = bad_class = bad_name = 0
for r in t.itertuples():
    family = {parent_of(r.chembl_id), parent_of(r.recorded_on_chembl_id), mol.get(r.parent_chembl_id)}
    bad_family += len(family) != 1 or None in family
    bad_class += at_class.get(r.action_type) != r.action_class
    bad_name += pd.notna(r.drug_name) and names.get(r.parent_chembl_id) != r.drug_name
report("chemical, parent and mechanism molecule share one ChEMBL parent", bad_family, len(t))
report("action_type -> action_class (ChEMBL action_type.parent_type)", bad_class, len(t))
report("drug name = ChEMBL pref_name of parent", bad_name, len(t))

# ---------------- Targets: ChEMBL (manual) ----------------
m = t[t.curation == "manual"]
tgt = dict(con.execute("SELECT chembl_id, tid FROM target_dictionary"))
mech = {}
for molregno, tid, moa, at in con.execute("SELECT molregno, tid, mechanism_of_action, action_type FROM drug_mechanism"):
    mech.setdefault((molregno, tid), set()).add((moa, at))
syn = set(con.execute("""SELECT tc.tid, s.component_synonym FROM target_components tc
                         JOIN component_synonyms s ON s.component_id = tc.component_id
                         WHERE s.syn_type = 'GENE_SYMBOL'"""))
bad_mech = bad_gene = 0
examples = []
for r in m.itertuples():
    tid = tgt.get(r.target_chembl_id)
    if (r.mechanism_of_action, r.action_type) not in mech.get((mol.get(r.recorded_on_chembl_id), tid), set()):
        bad_mech += 1
        examples.append(r)
    bad_gene += (tid, r.gene_symbol) not in syn
report("manual: drug_mechanism (recorded-on molecule, target, MoA text, action_type)", bad_mech, len(m))
report("manual: target gene symbol in ChEMBL component_synonyms", bad_gene, len(m))
for r in examples[:5]:
    print("   missing:", r.recorded_on_chembl_id, r.target_chembl_id, r.action_type, r.mechanism_of_action)

# ---------------- Targets: Open Targets (electronic) ----------------
e = t[t.curation == "electronic"]
moa = pd.read_parquet(args.open_targets_moa)
ot_rows = set()
for row in moa.itertuples():
    for chembl_id in row.chemblIds if row.chemblIds is not None else []:
        for ensembl_id in row.targets if row.targets is not None else []:
            ot_rows.add((chembl_id, ensembl_id, row.mechanismOfAction, row.actionType, row.targetType.upper(), row.curation))
symbol = pd.read_parquet(args.open_targets_target, columns=["id", "approvedSymbol"]).set_index("id")["approvedSymbol"].to_dict()
bad_ot = sum((r.recorded_on_chembl_id, r.ensembl_id, r.mechanism_of_action, r.action_type, r.target_type, "electronic")
             not in ot_rows for r in e.itertuples())
bad_symbol = sum(symbol.get(r.ensembl_id) != r.gene_symbol for r in e.itertuples())
report("electronic: Open Targets mechanism (molecule, gene, MoA text, action type, target type)", bad_ot, len(e))
report("electronic: gene symbol = Open Targets approvedSymbol", bad_symbol, len(e))

# ---------------- Orthologs ----------------
hmd = pd.read_csv(args.mgi_orthologs, sep="\t", header=None, usecols=[0, 2], dtype=str).dropna()
orth = set(zip(hmd[0].str.upper(), hmd[2]))
mouse_syms = set(hmd[2])
bad = 0
for r in t.itertuples():
    if r.target_tax_id == 9606:
        bad += (r.gene_symbol.upper(), r.mouse_symbol) not in orth
    else:
        bad += r.mouse_symbol not in mouse_syms or r.mouse_symbol.upper() != r.gene_symbol.upper()
report("human->mouse ortholog in MGI HMD report", bad, len(t))

print("\nChemicals per curation and action class:")
print(t.groupby(["curation", "action_class"]).agg(rows=("DTXSID", "size"), chemicals=("DTXSID", "nunique")).to_string())
print("\nAction types within each class (chemicals):")
print(t.groupby(["curation", "action_class", "action_type"]).DTXSID.nunique().to_string())

# ---------------- IMPC ----------------
impc = pd.read_parquet(out / "impc_annotations.parquet")
raw = pd.read_csv(args.impc_csv, dtype=str)
key = ["marker_accession_id", "marker_symbol", "zygosity", "sex", "phenotyping_center", "parameter_name", "mp_term_id"]
rawk = set(map(tuple, raw[key].fillna("").values))
bad = sum(tuple(x) not in rawk for x in impc[key].fillna("").values)
report(f"IMPC annotations in {args.impc_csv.name}", bad, len(impc))

# ---------------- MGI ----------------
mgi = pd.read_parquet(out / "mgi_annotations.parquet")
gp = pd.read_csv(args.mgi_genepheno, sep="\t", header=None, dtype=str)
# cols: 0 allelic composition, 1 allele symbols, 2 allele ids, 3 background, 4 MP, 5 PubMed, 6 marker MGI, 7 genotype id
gpk = set(zip(gp[0], gp[4], gp[5].fillna(""), gp[6]))
bad = sum((a, pheno, str(pm) if pd.notna(pm) else "", mk) not in gpk
          for a, pheno, pm, mk in zip(mgi.allelic_composition, mgi.mp_term_id, mgi.pubmed_id, mgi.marker_accession_id))
report("MGI annotations in MGI_GenePheno.rpt", bad, len(mgi))

sys.exit(1 if failures else 0)
