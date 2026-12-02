#!/bin/bash

#SBATCH --time=2:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --nodes=1
#SBATCH --mem=150G
#SBATCH -J "all_donuts"
#SBATCH -o "logs/out_all_donuts_%j.out"
#SBATCH -e "logs/err_all_donuts_%j.err"

mkdir -p logs

if [ -n "${SLURM_SUBMIT_DIR}" ] && [ -f "${SLURM_SUBMIT_DIR}/toxvaldb/03.evaluation/modules/03.eval_results/jobs/run_all_donuts.sh" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}/toxvaldb"
elif [ -n "${SLURM_SUBMIT_DIR}" ] && [ -f "${SLURM_SUBMIT_DIR}/03.evaluation/modules/03.eval_results/jobs/run_all_donuts.sh" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
    SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
    REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../" && pwd)"
fi

# The mp source, format and root term come from toxvaldb/config/ontologies.json.
source "${REPO_ROOT}/config/ontologies.sh" || exit 1
ontology_config mp || exit 1

OUTPUT_DIR="${REPO_ROOT}/03.evaluation/modules/03.eval_results/outputs"
MP_FIGURES_DIR="${OUTPUT_DIR}/mp"
MODEL="Qwen3.6-35B-A3B-FP8"
MP_INPUT="${REPO_ROOT}/01.phenowalk/modules/00.phenowalk_toxvaldb/outputs/ToxValDB_Classified_mp_${MODEL}.csv"
MP_OWL="${ONTOLOGY_FILE}"
MP_JSON="${REPO_ROOT}/01.phenowalk/modules/00.phenowalk_toxvaldb/outputs/ToxValDB_Reasoning_mp_${MODEL}.json"

source "${REPO_ROOT}/03.evaluation/env-evaluation/bin/activate"

mkdir -p "${OUTPUT_DIR}" "${MP_FIGURES_DIR}"

echo "=== Generating combined figure (panel A: donuts, panel B: MP depth) ==="
echo "  Repo root  : ${REPO_ROOT}"
echo "  Output dir : ${OUTPUT_DIR}"

if [ ! -s "${MP_FIGURES_DIR}/year_depth_stats.csv" ]; then
    echo "=== Preparing MP depth stats for panel B ==="
    python "${REPO_ROOT}/03.evaluation/modules/03.eval_results/scripts/eval_results.py" \
        --input_file  "${MP_INPUT}" \
        --json_file   "${MP_JSON}" \
        --owl_file    "${MP_OWL}" \
        --ontology_format "${ONTOLOGY_FORMAT}" \
        --output_dir  "${MP_FIGURES_DIR}" \
        --root_term   "${ONTOLOGY_ROOT_TERM}" \
        --threshold   500 \
        --depth_only
fi

python "${REPO_ROOT}/03.evaluation/modules/03.eval_results/scripts/gen_all_ontologies_donuts.py" \
    --repo_root  "${REPO_ROOT}" \
    --output_dir "${OUTPUT_DIR}"

echo "Done."
