#!/bin/bash
# Fetch the external sources the knockout comparison is built from.
#
# Every versioned source is pinned in releases.sh, so a rerun reproduces the
# same numbers:
#
#   IMPC          genotype-phenotype-assertions-ALL.csv.gz
#                 (every significant gene -> MP call, all centres)
#   UniChem       ChEMBL <-> CompTox (src 1 -> src 32), which is how a
#                 ToxValDB DTXSID reaches a ChEMBL molecule
#   ChEMBL        SQLite dump, for the manually curated drug_mechanism table and
#                 its target genes. The REST API would avoid the 5.4GB
#                 download, but it only ever serves the latest release.
#   Open Targets  drug_mechanism_of_action, for the mechanisms it marks
#                 curation = "electronic": inferred from trial registrations
#                 and the literature for drugs ChEMBL has no mechanism for.
#                 Its "manual" rows are ChEMBL's and are read from ChEMBL.
#                 target, to turn its Ensembl gene IDs into symbols.
#   MGI           HMD_HumanPhenotype.rpt, human -> mouse orthologs, so a human
#                 target reaches a mouse knockout gene; MGI_GenePheno.rpt and
#                 MGI_PhenotypicAllele.rpt, the knockout phenotypes MGI curates
#                 from the literature
#
# UniChem and MGI publish no versioned URL; their download date is written to
# SOURCES.txt next to the files. ChEMBL and Open Targets publish checksums,
# which are verified here.
#
#   ./download_inputs.sh            # fetch whatever is missing
#   ./download_inputs.sh --force    # re-fetch everything
#
# Optional environment overrides:
#   EBI_FTP   base URL of the EBI FTP site (default https://ftp.ebi.ac.uk)

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}" || exit 1
source ./releases.sh

FORCE=0
[ "${1:-}" == "--force" ] && FORCE=1

EBI_FTP="${EBI_FTP:-https://ftp.ebi.ac.uk}"
IMPC_URL="${EBI_FTP}/pub/databases/impc/all-data-releases/release-${IMPC_RELEASE}/results"
CHEMBL_URL="${EBI_FTP}/pub/databases/chembl/ChEMBLdb/releases/chembl_${CHEMBL_RELEASE}"
UNICHEM_URL="${EBI_FTP}/pub/databases/chembl/UniChem/data/wholeSourceMapping/src_id1/src1src32.txt.gz"
OPENTARGETS_URL="${EBI_FTP}/pub/databases/opentargets/platform/${OPENTARGETS_RELEASE}"
MGI_REPORTS="https://www.informatics.jax.org/downloads/reports"

failed=0

# The EBI FTP site refuses some connections outright, hence --retry-connrefused.
download() {
    curl -sSfL --retry 10 --retry-delay 3 --retry-connrefused "$@"
}

# fetch <url> <dest> [<checksum tool> <expected checksum>]
fetch() {
    local url="$1" dest="$2" tool="${3:-}" expected="${4:-}"
    if [ -s "${dest}" ] && [ "${FORCE}" -eq 0 ]; then
        echo "keep     ${dest}"
        return 0
    fi
    echo "fetch    ${url}"
    if ! download -o "${dest}.part" "${url}"; then
        rm -f "${dest}.part"
        echo "error: could not fetch ${url}" >&2
        failed=1
        return 1
    fi
    if [ -n "${tool}" ]; then
        local actual
        actual="$("${tool}" "${dest}.part" | cut -d' ' -f1)"
        if [ -z "${expected}" ] || [ "${actual}" != "${expected}" ]; then
            rm -f "${dest}.part"
            echo "error: ${tool} of ${url} is ${actual}, expected ${expected:-<not published>}" >&2
            failed=1
            return 1
        fi
    fi
    mv "${dest}.part" "${dest}"
    echo "$(date -u +%Y-%m-%d)  ${dest}  ${url}" >> SOURCES.txt
}

fetch "${IMPC_URL}/genotype-phenotype-assertions-ALL.csv.gz" "${IMPC_FILE}"
fetch "${UNICHEM_URL}" "${UNICHEM_FILE}"
fetch "${MGI_REPORTS}/HMD_HumanPhenotype.rpt" "${MGI_ORTHOLOG_FILE}"
fetch "${MGI_REPORTS}/MGI_GenePheno.rpt" "${MGI_GENEPHENO_FILE}"
fetch "${MGI_REPORTS}/MGI_PhenotypicAllele.rpt" "${MGI_ALLELE_FILE}"

# Open Targets lists the SHA-1 of every file of a release in one manifest.
if [ ! -s "${OPENTARGETS_MOA_FILE}" ] || [ ! -s "${OPENTARGETS_TARGET_FILE}" ] || [ "${FORCE}" -eq 1 ]; then
    MANIFEST="$(download "${OPENTARGETS_URL}/release_data_integrity")" \
        || { echo "error: could not fetch the Open Targets checksum manifest" >&2; failed=1; }
    opentargets_sha1() {
        awk -v path="./output/$1/00000000.parquet" '$2 == path { print $1 }' <<< "${MANIFEST:-}"
    }
    fetch "${OPENTARGETS_URL}/output/drug_mechanism_of_action/00000000.parquet" "${OPENTARGETS_MOA_FILE}" \
        sha1sum "$(opentargets_sha1 drug_mechanism_of_action)"
    fetch "${OPENTARGETS_URL}/output/target/00000000.parquet" "${OPENTARGETS_TARGET_FILE}" \
        sha1sum "$(opentargets_sha1 target)"
fi

# The tarball is only a vehicle for the database; once unpacked it can go.
CHEMBL_TARBALL="chembl_${CHEMBL_RELEASE}_sqlite.tar.gz"
if [ ! -s "${CHEMBL_DB}" ] || [ "${FORCE}" -eq 1 ]; then
    CHEMBL_SHA256="$(download "${CHEMBL_URL}/checksums.txt" | awk -v file="${CHEMBL_TARBALL}" '$2 == file { print $1 }')"
    # Unpack only the database file; the tarball nests it under a versioned dir.
    if fetch "${CHEMBL_URL}/${CHEMBL_TARBALL}" "${CHEMBL_TARBALL}" sha256sum "${CHEMBL_SHA256}"; then
        echo "unpack   ${CHEMBL_DB}"
        tar -xzf "${CHEMBL_TARBALL}" --wildcards --no-anchored "${CHEMBL_DB}" \
            && find . -mindepth 2 -name "${CHEMBL_DB}" -exec mv {} . \; \
            && find . -mindepth 1 -type d -name "chembl_${CHEMBL_RELEASE}*" -exec rm -rf {} + \
            && rm -f "${CHEMBL_TARBALL}" \
            || { echo "error: could not unpack ${CHEMBL_DB}" >&2; failed=1; }
    fi
fi

exit "${failed}"
