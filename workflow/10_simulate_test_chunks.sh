#!/bin/bash
# Step 10: Simulate + score a policy set on the chunked test ensemble
# (metrics-only): every chunk of the E_test preset NYCOPT_REEVAL_ENSEMBLE_PRESET
# resolves to, objectives + robustness from in-memory reduced metrics (no
# timeseries persisted). MPI chunk-and-aggregate; degrades to serial.
#
# Env inputs (no positional args):
#   NYCOPT_ENV_FILE                  required
#   NYCOPT_REEVAL_ENSEMBLE_PRESET    required — the chunked E_test slug
#                                    (campaign: etest_kn_50yr_n12500)
#   NYCOPT_CHUNK_POLICIES            'baseline' (default) or a .ref reference set
#   NYCOPT_SEARCH_REALIZATION_BATCH  realizations per within-chunk sim batch
#                                    (bounds RAM; required above 64 ranks/node).
#                                    Also the work-unit size: a unit is a
#                                    (policy, chunk, batch), so one policy on
#                                    25 chunks of 500 at batch 25 is 500 units
#   NYCOPT_CHUNK_SIM_MODE            single | mpi (default mpi)
#   NYCOPT_CHUNK_SIM_NODES / _RANKS  local (non-SLURM) mpi fallback only
#                                    (default 4 x 16); under SLURM the rank
#                                    count is the allocation
#   FORMULATION                      identifier, default: the env file's
#   DRAW                             optional, default 0 — draw of the searched
#                                    run (selects the "_d{k}" slug for k>0)
#   SEED                             optional
#   NYCOPT_CHUNK_INCREMENTAL         1 (default): per-unit atomic flush + resume
#   NYCOPT_CHUNK_SCHEDULE            claim (default) | interleave | contiguous
#   NYCOPT_CHUNK_MERGE               job (default) | off — campaign runs use
#                                    off + workflow/11_merge_test_chunks.sh
#   NYCOPT_CHUNK_UNIT_SECONDS        wall of one unit, i.e. one batch (enables
#                                    the stop-before-the-wall guard)
#
# Campaign submission: through the helper, never typed at the prompt:
#   bash workflow/submit_reeval_chunks.sh <design> [--nodes N]   # steps 10 + 11
#   bash workflow/submit_reeval_chunks.sh baseline [--nodes N]  # incumbent cube
# Measured geometry (docs/hpc/ANVIL_NOTES.md, 2026-11-05): `wholenode`, 128 single-
# threaded ranks per node, NYCOPT_SEARCH_REALIZATION_BATCH=25 (~1.2 GB per
# rank; batch 50 measured at 1.54 GB), NYCOPT_CHUNK_MERGE=off, step 11 chained;
# ~80 rank-minutes and 1.3 SU per policy per chunk (20 units of ~4 min). A
# truncated pass is resumed by resubmitting (--no-merge), then --merge-only. Dense packing is the 33 SU per
# policy basis; 16 ranks x 8 cpus on `shared` bills 8x for the same wall.
#
# Output: outputs/{scenario}/{slug}/reeval/{preset}[/seed_NN]/ (reeval_raw.parquet + meta);
# the baseline policy goes to outputs/baseline/reeval/{preset}/, shared by every design.
#
#SBATCH --job-name=sim_test_chunks
#SBATCH --account=ees260021
#SBATCH --partition=wholenode
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/sim_test_chunks_%j.out
#SBATCH --error=logs/sim_test_chunks_%j.err
set -euo pipefail

source "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/workflow/_common.sh"
nycopt_setup_env
nycopt_source_env_file required
nycopt_resolve_formulation
# Ensemble-draw identifier (same contract as step 07): selects which searched
# run's outputs to score — the slug gains "_d{k}" for k>0.
export NYCOPT_ENSEMBLE_DRAW="${DRAW:-${NYCOPT_ENSEMBLE_DRAW:-0}}"
nycopt_pin_threads

: "${NYCOPT_REEVAL_ENSEMBLE_PRESET:?set the chunked E_test slug explicitly, e.g. etest_kn_50yr_n12500}"
SEED="${SEED:-}"
MODE="${NYCOPT_CHUNK_SIM_MODE:-mpi}"

# Wall guard: export the job's end time so ranks stop cleanly (finishing and
# flushing their current unit) instead of being killed mid-unit. Takes effect
# only when NYCOPT_CHUNK_UNIT_SECONDS is also set (the measured unit wall).
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    _END_TIME="$(scontrol show job "${SLURM_JOB_ID}" | sed -n 's/.*EndTime=\([^ ]*\).*/\1/p' | head -1)"
    if [[ -n "${_END_TIME}" && "${_END_TIME}" != "Unknown" ]]; then
        _END_EPOCH="$(date -d "${_END_TIME}" +%s 2>/dev/null || echo "")"
        if [[ -n "${_END_EPOCH}" ]]; then
            # 15-minute margin for the final flush + teardown.
            export NYCOPT_CHUNK_STOP_EPOCH="$(( _END_EPOCH - 900 ))"
        fi
    fi
fi

# High rank-per-node densities need an explicit realization batch: batch=0
# holds a whole 500-scenario model's results per rank and will OOM 128
# ranks/node. Fail at submit-shell speed, not 8 nodes deep into an OOM.
_RANKS_PER_NODE="${SLURM_NTASKS_PER_NODE:-0}"
if [[ "${_RANKS_PER_NODE}" -gt 64 && -z "${NYCOPT_SEARCH_REALIZATION_BATCH:-}" ]]; then
    echo "ERROR: ${_RANKS_PER_NODE} ranks/node requires an explicit" \
         "NYCOPT_SEARCH_REALIZATION_BATCH (memory bound per rank)." >&2
    exit 2
fi

ARGS="--formulation ${FORMULATION}"
[[ -n "${SEED}" ]] && ARGS="${ARGS} --seed ${SEED}"

echo "=== Simulate test-ensemble chunks: formulation=${FORMULATION} mode=${MODE} "\
"ensemble=${NYCOPT_REEVAL_ENSEMBLE_PRESET} policies=${NYCOPT_CHUNK_POLICIES:-baseline} ==="

case "${MODE}" in
    single)
        python3 -m scripts.main.simulate_test_chunks ${ARGS}
        ;;
    mpi)
        # Under SLURM the rank count IS the allocation (cannot mismatch the
        # #SBATCH geometry); the NODES x RANKS product is a local fallback.
        NTASKS_MPI="${SLURM_NTASKS:-$(( ${NYCOPT_CHUNK_SIM_NODES:-4} * ${NYCOPT_CHUNK_SIM_RANKS:-16} ))}"
        echo "[sim-chunks] MPI mode, ${NTASKS_MPI} ranks"
        mpirun -np "${NTASKS_MPI}" ${NYCOPT_MPI_MCA_FLAGS} \
            python3 -m scripts.main.simulate_test_chunks ${ARGS}
        ;;
    *)
        echo "ERROR: unknown NYCOPT_CHUNK_SIM_MODE='${MODE}' (expected 'single' or 'mpi')" >&2
        exit 1
        ;;
esac

echo "=== Completed: $(date) ==="
