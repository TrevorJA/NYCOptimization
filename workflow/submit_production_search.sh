#!/bin/bash
# submit_production_search.sh — the ONE submission path for a campaign search
# (workflow step 07 under the `production` MOEA config). Login-node helper, not
# an sbatch script: it issues the per-(design, seed) sbatch line that the env
# file headers, workflow/README.md and campaign_design.md §2 document, so the
# geometry and wall request are recorded here rather than retyped at the prompt.
#
# Usage (from the repo root):
#   bash workflow/submit_production_search.sh <design> <seed> [--formulation NAME] [--dry-run] [sbatch args...]
#
#   <design>  historic | monte_carlo | hazard_filling_stationary
#             (aliases: hist, mc, hf)
#   <seed>    1 | 2, and 3-5 for historic  (the --array index = Borg seed; one seed per job because
#             the per-island NFE and therefore the wall depend on the seed:
#             seed 1 runs 750k total NFE and seed 2 500k, MOEAConfig.production;
#             every historic seed runs 750k via its env file)
#   --formulation ffmp_async (default) | ffmp_sync (historic only); selects the
#             env file {formulation}_obj8_{design}_production.env
#   --dry-run print the sbatch line without submitting
#   any further arguments are appended to sbatch verbatim
#             (e.g. --dependency=afterok:<jobid>, --time=HH:MM:SS to override)
#
# Examples:
#   bash workflow/submit_production_search.sh historic 1
#   bash workflow/submit_production_search.sh historic 2 --dependency=afterok:21951234
#   bash workflow/submit_production_search.sh monte_carlo 1 --dry-run
#   bash workflow/submit_production_search.sh historic 1 --formulation ffmp_sync
#
# Geometry: `production` = 1 controller + 4 islands x (382 workers + 1 master)
# = 1,533 ranks, which needs --nodes=12 --ntasks-per-node=128 on `wholenode`
# (1,536 cores, 3 idle). The rank count itself comes from the MOEA config
# inside the job (07_run_mmborg.sh -> mpirun -np); nycopt_check_allocation
# aborts the job if this container no longer fits it, so the numbers below
# are a documented request, not a second source of truth.
#
# Wall requests (campaign_design.md §2 / §6; docs/hpc/ANVIL_NOTES.md measured costs):
#   matched designs (N = 100 ensembles): 96 h seed 1, 72 h seed 2
#     (21.3 h measured per 500k NFE on 8 nodes; the 96 h Anvil cap bounds seed 1)
#   historic (single trace, NFE-bounded): 8 h per seed (750k,
#     NYCOPT_MAX_EVALUATIONS_BY_SEED in the env file; 3.70 h and 7.58 SU per 1,000 NFE measured for 750k on 2026-11-11)
# Override with a trailing --time=... (the last --time sbatch sees wins).
#
# The campaign searches draw 0 only (DRAW=0 for the ensemble designs; historic
# accepts draw 0 only). The pre-flight inside 07 refuses a (design, seed) whose
# .set file already exists unless NYCOPT_OVERWRITE=1 is exported.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# shellcheck disable=SC1091
source workflow/cluster.sh

usage() {
    sed -n '2,41p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit "${1:-2}"
}

[[ $# -ge 2 ]] || usage 2
DESIGN_ARG="$1"; SEED="$2"; shift 2

DRY_RUN=false
FORMULATION=ffmp_async
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=true ;;
        --formulation) FORMULATION="${2:?--formulation needs a name}"; shift ;;
        -h|--help) usage 0 ;;
        *) EXTRA_ARGS+=("$1") ;;
    esac
    shift
done

case "${DESIGN_ARG}" in
    historic|hist)                   DESIGN=historic ;;
    monte_carlo|mc)                  DESIGN=monte_carlo ;;
    hazard_filling_stationary|hf)    DESIGN=hazard_filling_stationary ;;
    *) echo "ERROR: unknown design '${DESIGN_ARG}'" >&2; usage 2 ;;
esac

case "${DESIGN}:${SEED}" in
    *:1|*:2|historic:[345]) ;;
    *) echo "ERROR: seed must be 1 or 2, or 3-5 for historic (got '${SEED}')" >&2; usage 2 ;;
esac

case "${FORMULATION}:${DESIGN}" in
    ffmp_async:*|ffmp_sync:historic) ;;
    *) echo "ERROR: ${FORMULATION} is not searched on ${DESIGN}" >&2; usage 2 ;;
esac

# Per-design job-name tag and per-seed wall request; the env file is named
# after the formulation and the design.
ENV_FILE="workflow/envs/${FORMULATION}_obj8_${DESIGN}_production.env"
case "${DESIGN}" in
    historic)                  TAG=hist; TIME=([1]=08:00:00 [2]=08:00:00 [3]=08:00:00 [4]=08:00:00 [5]=08:00:00) ;;
    monte_carlo)               TAG=mc;   TIME=([1]=96:00:00 [2]=72:00:00) ;;
    hazard_filling_stationary) TAG=hf;   TIME=([1]=96:00:00 [2]=72:00:00) ;;
esac

NODES=12
NTASKS_PER_NODE=128
if [[ "${NYCOPT_CLUSTER}" != "anvil" ]]; then
    {
        echo "ERROR: the \`production\` MOEA config (1,533 ranks on ${NODES} x ${NTASKS_PER_NODE}) is sized for Anvil;"
        echo "  this machine is '${NYCOPT_CLUSTER}'. Submit a search here with an env file whose MOEA config"
        echo "  fits it (Hopper: workflow/envs/ffmp_async_obj8_historic_hopper_2x96.env; its header gives the sbatch line)."
    } >&2
    exit 2
fi

[[ -f "${ENV_FILE}" ]] || { echo "ERROR: env file not found: ${ENV_FILE}" >&2; exit 2; }
[[ -d logs ]] || mkdir -p logs   # the #SBATCH --output path in 07 requires it

CMD=(sbatch
    --job-name="prod_${TAG}_${FORMULATION#ffmp_}"
    --nodes="${NODES}"
    --ntasks-per-node="${NTASKS_PER_NODE}"
    --time="${TIME[${SEED}]}"
    --array="${SEED}"
    --export=ALL,NYCOPT_ENV_FILE="${ENV_FILE}",FORMULATION="${FORMULATION}",DRAW=0
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
    workflow/07_run_mmborg.sh)

echo "=== ${DESIGN} ${FORMULATION} seed ${SEED}: ${NODES} x ${NTASKS_PER_NODE}, ${TIME[${SEED}]}, ${ENV_FILE} ==="
echo "+ ${CMD[*]}"
if [[ "${DRY_RUN}" == "true" ]]; then
    echo "(dry-run: not submitted)"
else
    "${CMD[@]}"
fi
