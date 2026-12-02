#!/bin/bash

#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --nodes=1
#SBATCH --mem=200G
#SBATCH -J "cross_onto_figs"
#SBATCH -o "logs/out_cross_onto_figs_%j.out"
#SBATCH -e "logs/err_cross_onto_figs_%j.err"

# Cross-ontology slides: coverage, mapping origin, cumulative coverage, UpSet,
# coverage vs specificity, unmapped reasons, and the UMAP embedding maps.
# Every ontology in toxvaldb/config/ontologies.json is included; one without a
# merged reasoning JSON is skipped with a warning.
#
# Optional environment overrides:
#   MAPPING_DIR        where the ToxValDB_Reasoning_*.json files live
#   MAPPING_OVERRIDES  space-separated ont=dir pairs read from elsewhere
#   OUTPUT_DIR         where figures and the cache go
#   REBUILD=1          re-read the JSONs and recompute the UMAP layout

mkdir -p logs

if [ -n "${SLURM_SUBMIT_DIR}" ] && [ -f "${SLURM_SUBMIT_DIR}/toxvaldb/03.evaluation/modules/03.eval_results/jobs/run_cross_ontology_figures.sh" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}/toxvaldb"
elif [ -n "${SLURM_SUBMIT_DIR}" ] && [ -f "${SLURM_SUBMIT_DIR}/03.evaluation/modules/03.eval_results/jobs/run_cross_ontology_figures.sh" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
    SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
    REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../" && pwd)"
fi

SCRIPTS="${REPO_ROOT}/03.evaluation/modules/03.eval_results/scripts"
MAPPING_DIR="${MAPPING_DIR:-${REPO_ROOT}/01.phenowalk/modules/00.phenowalk_toxvaldb/outputs}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/03.evaluation/modules/03.eval_results/outputs/cross_ontology}"

REBUILD_DATA=""
REBUILD_LAYOUT=""
if [ "${REBUILD:-0}" = "1" ]; then
    REBUILD_DATA="--rebuild_cache"
    REBUILD_LAYOUT="--rebuild_layout"
fi

source "${REPO_ROOT}/03.evaluation/env-evaluation/bin/activate"
mkdir -p "${OUTPUT_DIR}"

echo "=== Cross-ontology figures ==="
echo "  Mapping dir : ${MAPPING_DIR}"
echo "  Overrides   : ${MAPPING_OVERRIDES:-<none>}"
echo "  Output dir  : ${OUTPUT_DIR}"

python "${SCRIPTS}/gen_cross_ontology_figures.py" \
    --output_dir  "${OUTPUT_DIR}" \
    --mapping_dir "${MAPPING_DIR}" \
    --mapping_override ${MAPPING_OVERRIDES} \
    ${REBUILD_DATA} || exit 1

python "${SCRIPTS}/gen_term_embedding_map.py" \
    --output_dir "${OUTPUT_DIR}" \
    ${REBUILD_LAYOUT} || exit 1

echo "Done."
