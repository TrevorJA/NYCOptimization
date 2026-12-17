#!/bin/bash
# Sharded E_test generation: one array task per chunk-aligned slice of the LHS
# forcing profiles. Rows are keyed to the GLOBAL realization index, so the
# shard union equals a serial step-05 generation. Each shard writes its daily
# chunk dir(s) plus a hazard-image shard npz (the completion marker: rerunning
# a finished shard is a no-op; delete the npz to force). Shard boundaries must
# align to chunk boundaries (registry sizing: 25 chunks, so any shard count
# dividing 25 works; the default 25 shards is one chunk each).
#
# Submit (defaults: kn variant, 25 shards), then chain staging/etest_merge.sh:
#   sbatch --export=ALL,NYCOPT_ENV_FILE=workflow/envs/ffmp_async_obj8_historic_production.env,NYCOPT_ETEST_VARIANT=kn \
#          workflow/supplemental/staging/etest_shards.sh
#
#SBATCH --job-name=etest_shard
#SBATCH --account=ees260021
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=05:00:00
#SBATCH --array=0-24
#SBATCH --output=logs/etest_shard_%A_%a.out
#SBATCH --error=logs/etest_shard_%A_%a.err
set -euo pipefail

source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}/workflow/_common.sh"
nycopt_setup_env
nycopt_source_env_file optional

VARIANT="${NYCOPT_ETEST_VARIANT:-kn}"

# Generator is single-process; let BLAS use the full allocation (no pinning).
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"
export OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS}"

export NYCOPT_ENSEMBLE_SHARD_COUNT="${NYCOPT_ENSEMBLE_SHARD_COUNT:-25}"
export NYCOPT_ENSEMBLE_SHARD_INDEX="${SLURM_ARRAY_TASK_ID}"

echo "[etest_shard] variant=${VARIANT} shard ${NYCOPT_ENSEMBLE_SHARD_INDEX}/${NYCOPT_ENSEMBLE_SHARD_COUNT}  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
python3 -u -m scripts.main.generate_test_ensemble --variant "${VARIANT}"
echo "[etest_shard] done: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
