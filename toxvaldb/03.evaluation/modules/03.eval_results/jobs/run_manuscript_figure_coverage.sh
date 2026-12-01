#!/bin/bash

#SBATCH --time=1:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --nodes=1
#SBATCH --mem=32G
#SBATCH -J "ms_fig_coverage"
#SBATCH -o "logs/out_ms_fig_coverage_%j.out"
#SBATCH -e "logs/err_ms_fig_coverage_%j.err"

# Manuscript figure on ontology coverage (panels A-F), as PNG and PDF.
# Needs the cross-ontology cache (run_cross_ontology_figures.sh) and the
# per-ontology year_depth_stats.csv (run_eval_results.sh) first.
# Saving the PDF needs more memory than a login node allows.

mkdir -p logs

if [ -n "${SLURM_SUBMIT_DIR}" ] && [ -f "${SLURM_SUBMIT_DIR}/toxvaldb/03.evaluation/modules/03.eval_results/jobs/run_manuscript_figure_coverage.sh" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}/toxvaldb"
elif [ -n "${SLURM_SUBMIT_DIR}" ] && [ -f "${SLURM_SUBMIT_DIR}/03.evaluation/modules/03.eval_results/jobs/run_manuscript_figure_coverage.sh" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
    SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
    REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../" && pwd)"
fi

source "${REPO_ROOT}/03.evaluation/env-evaluation/bin/activate"
python "${REPO_ROOT}/03.evaluation/modules/03.eval_results/scripts/gen_manuscript_figure_coverage.py" "$@" || exit 1
echo "Done."
