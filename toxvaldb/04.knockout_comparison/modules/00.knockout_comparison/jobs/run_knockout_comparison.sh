#!/bin/bash

#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --mem=64G
#SBATCH -J "knockout_comparison"
#SBATCH -o "logs/out_knockout_comparison_%j.out"
#SBATCH -e "logs/err_knockout_comparison_%j.err"

# Compare the phenotypes ToxValDB reports for chemicals in rodents with the
# phenotypes reported for mouse knockouts (IMPC, and MGI's literature
# curation), both on MP.
#
#   1. build_profiles.py   MP profiles for chemicals and knockout genes
#   2. build_targets.py    known targets of those chemicals, as mouse genes:
#                          ChEMBL's curated mechanisms (manual) and the ones
#                          Open Targets infers (electronic)
#   3. verify_provenance.py every derived row is found in the raw downloads
#   4. compare_profiles.py landscape, chemical-gene similarity, and recovery of
#                          known targets; run for all rodents and for mouse only
#   5. plot_target_recovery_null.py  the permutation null of target recovery,
#                          for all drugs and per drug action, on the manual
#                          targets and with the electronic ones added
#
# Fetch the external inputs first with inputs/download_inputs.sh.
#
# Optional environment overrides:
#   MAPPING_DIR  where the ToxValDB_Classified_mp_*.csv and ToxValDB_Reasoning_mp_*.json files live
#   OUTPUT_DIR   where the tables and figures go
#   SKIP_BUILD=1 reuse the profiles and targets from a previous run

mkdir -p logs

JOB_PATH="04.knockout_comparison/modules/00.knockout_comparison/jobs/run_knockout_comparison.sh"
if [ -n "${SLURM_SUBMIT_DIR}" ] && [ -f "${SLURM_SUBMIT_DIR}/toxvaldb/${JOB_PATH}" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}/toxvaldb"
elif [ -n "${SLURM_SUBMIT_DIR}" ] && [ -f "${SLURM_SUBMIT_DIR}/${JOB_PATH}" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
    SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
    REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../" && pwd)"
fi

MODULE="${REPO_ROOT}/04.knockout_comparison/modules/00.knockout_comparison"
SCRIPTS="${MODULE}/scripts"
INPUTS="${MODULE}/inputs"
MAPPING_DIR="${MAPPING_DIR:-${REPO_ROOT}/01.phenowalk/modules/00.phenowalk_toxvaldb/outputs}"
OUTPUT_DIR="${OUTPUT_DIR:-${MODULE}/outputs}"
MODEL="Qwen3.6-35B-A3B-FP8"

# The release of every input, shared with download_inputs.sh
source "${INPUTS}/releases.sh" || exit 1

# The MP snapshot the classifier was built from, from toxvaldb/config/ontologies.json
source "${REPO_ROOT}/config/ontologies.sh" || exit 1
ontology_config mp || exit 1

source "${REPO_ROOT}/04.knockout_comparison/env-knockout/bin/activate"

export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p "${OUTPUT_DIR}"

echo "=== Knockout comparison ==="
echo "  Mapping dir  : ${MAPPING_DIR}"
echo "  MP           : ${ONTOLOGY_FILE} (${ONTOLOGY_FORMAT})"
echo "  IMPC         : ${IMPC_RELEASE}"
echo "  ChEMBL       : ${CHEMBL_RELEASE}"
echo "  Open Targets : ${OPENTARGETS_RELEASE}"
echo "  Output dir   : ${OUTPUT_DIR}"

if [ "${SKIP_BUILD:-0}" != "1" ]; then
    python "${SCRIPTS}/build_profiles.py" \
        --classified_csv "${MAPPING_DIR}/ToxValDB_Classified_mp_${MODEL}.csv" \
        --reasoning_json "${MAPPING_DIR}/ToxValDB_Reasoning_mp_${MODEL}.json" \
        --mp_file        "${ONTOLOGY_FILE}" \
        --mp_format      "${ONTOLOGY_FORMAT}" \
        --impc_csv       "${INPUTS}/${IMPC_FILE}" \
        --mgi_genepheno  "${INPUTS}/${MGI_GENEPHENO_FILE}" \
        --mgi_alleles    "${INPUTS}/${MGI_ALLELE_FILE}" \
        --output_dir     "${OUTPUT_DIR}" || exit 1

    python "${SCRIPTS}/build_targets.py" \
        --toxval_annotations   "${OUTPUT_DIR}/toxval_annotations.parquet" \
        --unichem              "${INPUTS}/${UNICHEM_FILE}" \
        --chembl_db            "${INPUTS}/${CHEMBL_DB}" \
        --mgi_orthologs        "${INPUTS}/${MGI_ORTHOLOG_FILE}" \
        --open_targets_moa     "${INPUTS}/${OPENTARGETS_MOA_FILE}" \
        --open_targets_target  "${INPUTS}/${OPENTARGETS_TARGET_FILE}" \
        --open_targets_release "${OPENTARGETS_RELEASE}" \
        --output_dir           "${OUTPUT_DIR}" || exit 1
fi

python "${SCRIPTS}/verify_provenance.py" \
    --output_dir          "${OUTPUT_DIR}" \
    --unichem             "${INPUTS}/${UNICHEM_FILE}" \
    --chembl_db           "${INPUTS}/${CHEMBL_DB}" \
    --open_targets_moa    "${INPUTS}/${OPENTARGETS_MOA_FILE}" \
    --open_targets_target "${INPUTS}/${OPENTARGETS_TARGET_FILE}" \
    --mgi_orthologs       "${INPUTS}/${MGI_ORTHOLOG_FILE}" \
    --impc_csv            "${INPUTS}/${IMPC_FILE}" \
    --mgi_genepheno       "${INPUTS}/${MGI_GENEPHENO_FILE}" || exit 1

# All rodents, then mouse only (the same species as the knockouts) as a
# sensitivity check; each with raw simGIC and with the hub-corrected gene_z
# score; against IMPC, MGI's literature knockouts, and both together
for SPECIES in rodent mouse; do
    for KNOCKOUTS in impc mgi both; do
        for SCORE in simgic gene_z; do
            SPECIES_ARG=()
            [ "${SPECIES}" == "mouse" ] && SPECIES_ARG=(--species Mouse)
            RUN="${SPECIES}_${SCORE}"
            [ "${KNOCKOUTS}" != "impc" ] && RUN="${RUN}_${KNOCKOUTS}"
            echo "--- ${RUN} ---"
            python "${SCRIPTS}/compare_profiles.py" \
                --profile_dir "${OUTPUT_DIR}" \
                --output_dir  "${OUTPUT_DIR}/${RUN}" \
                --score       "${SCORE}" \
                --knockouts   "${KNOCKOUTS}" \
                "${SPECIES_ARG[@]}" || exit 1
        done
    done
done

# Target-recovery null, gene_z. Two figure sets, each for all drugs and per
# drug action, on the manual targets and with the electronic ones added:
#   (no tag)   mouse vs IMPC, then adding MGI, then all rodents
#   mgi_only   mouse and all rodents vs MGI's literature knockouts alone
PANELS=(
    --panel "${OUTPUT_DIR}/mouse_gene_z"       "Mouse studies, IMPC"
    --panel "${OUTPUT_DIR}/mouse_gene_z_both"  "Mouse studies, IMPC + MGI"
    --panel "${OUTPUT_DIR}/rodent_gene_z_both" "Rodent studies, IMPC + MGI"
)
PANELS_MGI_ONLY=(
    --panel "${OUTPUT_DIR}/mouse_gene_z_mgi"   "Mouse studies, MGI"
    --panel "${OUTPUT_DIR}/rodent_gene_z_mgi"  "Rodent studies, MGI"
)
for PANEL_SET in "" mgi_only; do
    SET_PANELS=("${PANELS[@]}")
    [ "${PANEL_SET}" == "mgi_only" ] && SET_PANELS=("${PANELS_MGI_ONLY[@]}")
    for CURATION in manual manual+electronic; do
        SUFFIX="${PANEL_SET:+_${PANEL_SET}}"
        [ "${CURATION}" != "manual" ] && SUFFIX="${SUFFIX}_with_electronic"
        python "${SCRIPTS}/plot_target_recovery_null.py" "${SET_PANELS[@]}" --curation "${CURATION}" \
            --output "${OUTPUT_DIR}/figures/target_recovery_null${SUFFIX}.png" || exit 1
        for ACTION in "positive modulator" "negative modulator" agonist antagonist; do
            python "${SCRIPTS}/plot_target_recovery_null.py" "${SET_PANELS[@]}" --curation "${CURATION}" \
                --action "${ACTION}" --title "${ACTION^}s" \
                --output "${OUTPUT_DIR}/figures/target_recovery_null_${ACTION// /_}${SUFFIX}.png" || exit 1
        done
    done
done

echo "Done."
