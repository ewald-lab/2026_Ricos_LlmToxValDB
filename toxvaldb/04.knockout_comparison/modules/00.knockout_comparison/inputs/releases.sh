#!/bin/bash
# The release of every versioned source, in one place: download_inputs.sh
# fetches these and the job reads the files they name. UniChem and MGI publish
# no versioned URL; SOURCES.txt records the day they were taken.
IMPC_RELEASE="25.0"
CHEMBL_RELEASE="37"
OPENTARGETS_RELEASE="26.12"

IMPC_FILE="impc_genotype_phenotype_${IMPC_RELEASE}.csv.gz"
CHEMBL_DB="chembl_${CHEMBL_RELEASE}.db"
OPENTARGETS_MOA_FILE="opentargets_${OPENTARGETS_RELEASE}_drug_mechanism_of_action.parquet"
OPENTARGETS_TARGET_FILE="opentargets_${OPENTARGETS_RELEASE}_target.parquet"
UNICHEM_FILE="unichem_chembl_comptox.txt.gz"
MGI_ORTHOLOG_FILE="mgi_hmd_human_phenotype.rpt"
MGI_GENEPHENO_FILE="mgi_MGI_GenePheno.rpt"
MGI_ALLELE_FILE="mgi_MGI_PhenotypicAllele.rpt"
