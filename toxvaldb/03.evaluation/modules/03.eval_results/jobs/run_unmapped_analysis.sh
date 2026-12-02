#!/bin/bash

#SBATCH --time=1:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --mem=32G
#SBATCH -J "eval_unmapped"
#SBATCH --array=0-13
#SBATCH -o "logs/out_unmapped_%A_%a.out"
#SBATCH -e "logs/err_unmapped_%A_%a.err"

# Ensure logs directory exists
mkdir -p logs

if [ -n "${SLURM_SUBMIT_DIR}" ] && [ -f "${SLURM_SUBMIT_DIR}/toxvaldb/03.evaluation/modules/03.eval_results/jobs/run_unmapped_analysis.sh" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}/toxvaldb"
elif [ -n "${SLURM_SUBMIT_DIR}" ] && [ -f "${SLURM_SUBMIT_DIR}/03.evaluation/modules/03.eval_results/jobs/run_unmapped_analysis.sh" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
    SCRIPT_DIR="${REPO_ROOT}/03.evaluation/modules/03.eval_results/jobs"
else
    SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
    REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../" && pwd)"
fi

# The ontology list comes from toxvaldb/config/ontologies.json. The array index
# follows the registry order (the job log prints the index map). Only the
# ontology id is needed, so the ontology source file is not resolved.
#
# Optional environment overrides:
#   MAPPING_DIR  where the ToxValDB_Reasoning_*.json files live
#   OUTPUT_DIR   parent of the per-ontology output folders
source "${REPO_ROOT}/config/ontologies.sh" || exit 1

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
ontology_echo_index_map
mapfile -t ONTOLOGIES < <(ontology_group_ids all)
ONTOLOGY="${ONTOLOGIES[$TASK_ID]:-}"

if [ -z "${ONTOLOGY}" ]; then
    echo "ERROR: Invalid SLURM_ARRAY_TASK_ID='${TASK_ID}'." >&2
    exit 1
fi

MAPPING_DIR="${MAPPING_DIR:-${REPO_ROOT}/01.phenowalk/modules/00.phenowalk_toxvaldb/outputs}"
JSON_FILE="${MAPPING_DIR}/ToxValDB_Reasoning_${ONTOLOGY}_Qwen3.6-35B-A3B-FP8.json"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/03.evaluation/modules/03.eval_results/outputs}/${ONTOLOGY}"

source "${REPO_ROOT}/03.evaluation/env-evaluation/bin/activate"

mkdir -p "${OUTPUT_DIR}"

echo "=== Analyzing unmapped phrases for ontology '${ONTOLOGY}' ==="
echo "  Array task : ${TASK_ID}"
echo "  JSON file  : ${JSON_FILE}"
echo "  Output dir : ${OUTPUT_DIR}"

python "${REPO_ROOT}/03.evaluation/modules/03.eval_results/scripts/analyze_unmapped_phrases.py" \
    --json_file  "${JSON_FILE}" \
    --output_dir "${OUTPUT_DIR}" \
    --ontology   "${ONTOLOGY}"

echo "Unmapped analysis completed successfully."
