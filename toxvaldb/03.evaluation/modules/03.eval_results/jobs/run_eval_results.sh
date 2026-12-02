#!/bin/bash

#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --nodes=1
#SBATCH --mem=150G
#SBATCH -J "eval_results"
#SBATCH --array=0-13
#SBATCH -o "logs/out_eval_results_%A_%a.out"
#SBATCH -e "logs/err_eval_results_%A_%a.err"

# Ensure logs directory exists
mkdir -p logs

if [ -n "${SLURM_SUBMIT_DIR}" ] && [ -f "${SLURM_SUBMIT_DIR}/toxvaldb/03.evaluation/modules/03.eval_results/jobs/run_eval_results.sh" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}/toxvaldb"
elif [ -n "${SLURM_SUBMIT_DIR}" ] && [ -f "${SLURM_SUBMIT_DIR}/03.evaluation/modules/03.eval_results/jobs/run_eval_results.sh" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
    SCRIPT_DIR="${REPO_ROOT}/03.evaluation/modules/03.eval_results/jobs"
else
    SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
    REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../" && pwd)"
fi

# The ontology source, format, root term and tree threshold come from
# toxvaldb/config/ontologies.json. The array index follows the registry order
# (the job log prints the index map), so every registry ontology is evaluated:
#   sbatch --array=0-13 run_eval_results.sh
#
# Optional environment overrides:
#   MAPPING_DIR  where the ToxValDB_Classified_*.csv and ToxValDB_Reasoning_*.json files live
#   OUTPUT_DIR   parent of the per-ontology output folders
source "${REPO_ROOT}/config/ontologies.sh" || exit 1

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
ontology_by_index "${TASK_ID}" || exit 1

ONTOLOGY="${ONTOLOGY_ID}"
ROOT_TERM="${ONTOLOGY_ROOT_TERM}"
TREE_MIN_CASE="${ONTOLOGY_TREE_MIN_CASES}"
OWL_FILE="${ONTOLOGY_FILE}"

MAPPING_DIR="${MAPPING_DIR:-${REPO_ROOT}/01.phenowalk/modules/00.phenowalk_toxvaldb/outputs}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/03.evaluation/modules/03.eval_results/outputs}"
INPUT_FILE="${MAPPING_DIR}/ToxValDB_Classified_${ONTOLOGY}_Qwen3.6-35B-A3B-FP8.csv"
JSON_FILE="${MAPPING_DIR}/ToxValDB_Reasoning_${ONTOLOGY}_Qwen3.6-35B-A3B-FP8.json"
ONTOLOGY_DB_ROOT="$(ontology_db_root "${REPO_ROOT}/00.data_preparation/modules/02.prepare_ontologies")" || exit 1
ONTOLOGY_DB="${ONTOLOGY_DB_ROOT}/qwen/${ONTOLOGY}.db"
FIGURES_DIR="${OUTPUT_DIR}/${ONTOLOGY}"

source "${REPO_ROOT}/03.evaluation/env-evaluation/bin/activate"

mkdir -p "${FIGURES_DIR}"

echo "=== Evaluating results for ontology '${ONTOLOGY}' ==="
echo "  Array task : ${TASK_ID}"
ontology_echo_index_map
ontology_echo_config
echo "  Input CSV  : ${INPUT_FILE}"
echo "  JSON       : ${JSON_FILE}"
echo "  DB         : ${ONTOLOGY_DB}"
echo "  Output dir : ${FIGURES_DIR}"
echo "  Tree min cases: ${TREE_MIN_CASE}"

if [ -s "${FIGURES_DIR}/year_depth_stats.csv" ]; then
    echo "Year depth stats cache exists; skipping CSV depth analysis."
else
    python "${REPO_ROOT}/03.evaluation/modules/03.eval_results/scripts/eval_results.py" \
        --input_file  "${INPUT_FILE}" \
        --json_file   "${JSON_FILE}" \
        --owl_file    "${OWL_FILE}" \
        --ontology_format "${ONTOLOGY_FORMAT}" \
        --output_dir  "${FIGURES_DIR}" \
        --root_term   "${ROOT_TERM}" \
        --threshold   500 \
        --depth_only
fi


EXTRA_ARGS=""
if [ "${ONTOLOGY}" = "aop" ] || [ "${ONTOLOGY}" = "txpo" ]; then
    EXTRA_ARGS="--no_inner_donut"
fi
if [ "${ONTOLOGY}" = "hpath" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --no_inner_label_2"
fi

python "${REPO_ROOT}/03.evaluation/modules/03.eval_results/scripts/gen_mapping_success_depth.py" \
    --json_file   "${JSON_FILE}" \
    --ontology_db "${ONTOLOGY_DB}" \
    --output_dir  "${FIGURES_DIR}" \
    --root_term   "${ROOT_TERM}" \
    ${EXTRA_ARGS}

echo "Mapping origin success summary done. Now generating phenotypic landscape..."

python "${REPO_ROOT}/03.evaluation/modules/03.eval_results/scripts/gen_phenotypic_landscape.py" \
    --json_file   "${JSON_FILE}" \
    --ontology_db "${ONTOLOGY_DB}" \
    --output_dir  "${FIGURES_DIR}" \
    --root_term   "${ROOT_TERM}"

echo "Phenotypic landscape done. Now generating ontology tree..."

python "${REPO_ROOT}/03.evaluation/modules/03.eval_results/scripts/gen_ontology_tree.py" \
    --json_file   "${JSON_FILE}" \
    --owl_file    "${OWL_FILE}" \
    --ontology_format "${ONTOLOGY_FORMAT}" \
    --output_dir  "${FIGURES_DIR}" \
    --root_term   "${ROOT_TERM}" \
    --threshold   "${TREE_MIN_CASE}"

echo "Done."
