#!/bin/bash
# Step 12: Cross-design comparison of the re-evaluated Pareto sets
# (scripts/main/compare_designs.py): reads every campaign design's re-eval
# artifacts on ONE common E_test and writes the cross-design tables + figures
# (satisficing-threshold sweep, scorecard aggregation and ranking stability,
# variance components, raw performance distributions, attainability screen).
# Serial, no simulation; runs on a login node via `bash` as well. Serves the
# scenario-design paper only (papers/scenario_design/); the FFMP
# re-optimization paper reports one design and has no cross-design step.
#
# Env inputs (no positional args, no value flags):
#   NYCOPT_REEVAL_ENSEMBLE_PRESET  required — the SAME E_test preset step 10
#                                  re-evaluated on (campaign:
#                                  etest_kn_50yr_n12500)
#   NYCOPT_ENV_FILE                optional — objectives / MOEA config for the slug
#   FORMULATION                    identifier, default: the env file's
#   SEED                           optional — restrict to one MOEA seed
#
# Submit (from repo root):
#   sbatch --export=ALL,NYCOPT_REEVAL_ENSEMBLE_PRESET=etest_kn_50yr_n12500 \
#          workflow/12_compare_designs.sh
#
# Outputs: outputs/comparison/{slug}/{preset}/ tables + figures.
#
#SBATCH --job-name=compare_designs
#SBATCH --account=ees260021
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/compare_designs_%j.out
#SBATCH --error=logs/compare_designs_%j.err
set -euo pipefail

source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/workflow/_common.sh"
nycopt_setup_env
nycopt_source_env_file optional
nycopt_resolve_formulation ffmp_async

: "${NYCOPT_REEVAL_ENSEMBLE_PRESET:?set the common held-out E_test explicitly — the same preset step 10 re-evaluated on}"
SEED="${SEED:-}"

ARGS="--formulation ${FORMULATION}"
[[ -n "${SEED}" ]] && ARGS="${ARGS} --seed ${SEED}"

export MPLBACKEND="${MPLBACKEND:-Agg}"

echo "=== Cross-design comparison: formulation=${FORMULATION}" \
     "E_test=${NYCOPT_REEVAL_ENSEMBLE_PRESET} seed=${SEED:-all} ==="
python3 -u scripts/main/compare_designs.py ${ARGS}
echo "=== Completed: $(date) ==="
