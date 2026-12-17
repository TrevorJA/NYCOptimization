#!/bin/bash
# workflow/_common.sh — shared setup functions sourced by every workflow script.
#
# Defines functions only (no top-level side effects); each caller composes
# exactly what it needs, in this order:
#
#   (sourcing this file)                  loads the cluster profile (workflow/cluster.sh)
#   nycopt_setup_env                      every script
#   nycopt_source_env_file required|optional
#   nycopt_resolve_formulation [fallback] steps that act on one formulation
#   nycopt_pin_threads                    MPI / simulation steps
#   nycopt_full_threads                   single-process steps (full BLAS)
#   nycopt_read_run_identity              MM-Borg only; needs FORMULATION, SEED
#   nycopt_check_allocation               MM-Borg only; SLURM_NTASKS vs config
#   nycopt_check_memory                   MM-Borg only; node RSS vs safety line
#   nycopt_write_manifest                 MM-Borg only
#   nycopt_preflight_mmborg               MM-Borg only
#   nycopt_require_paper                  figure steps 13/14; needs NYCOPT_PAPER
#   nycopt_run_figure_studies             SI figure drivers
#   nycopt_login_python                   login-node submit helpers only
#
# Sourced after SBATCH directives. Does NOT call `set -e` itself; each caller
# controls its own error handling. Jobs must be submitted from the repo root
# (SLURM_SUBMIT_DIR is taken as the root when present).
#
# Machine-specific settings come from the cluster profile, never from an env
# file: workflow/cluster.sh detects the cluster (anvil | hopper) and exports
# NYCOPT_CLUSTER plus the profile variables used below (NYCOPT_PARTITION_*,
# NYCOPT_SLURM_ACCOUNT, NYCOPT_RANKS_PER_NODE, NYCOPT_NODE_MEMORY_GB,
# NYCOPT_PYTHON_MODULE, NYCOPT_CONDA_MODULE / NYCOPT_CONDA_ENV,
# NYCOPT_MPI_MCA_FLAGS). A value set in the environment at submission wins.
#
# Run identity is env-file driven: there is NO default env file. Steps whose
# meaning depends on a chosen experiment (07/08/10/11 and the supplemental re-evaluation and
# scenario-discovery wrappers) pass "required" and abort with a listing of workflow/envs/*.env when NYCOPT_ENV_FILE is unset.

# Repo root: SLURM_SUBMIT_DIR when submitted from the root; otherwise derived
# from this file's location (workflow/_common.sh -> parent dir).
NYCOPT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# Cluster profile: sets NYCOPT_CLUSTER and the machine-specific variables.
#   NYCOPT_RANKS_PER_NODE  MPI ranks packed per node for MM-Borg jobs; the
#                          single source of the --nodes/--ntasks-per-node
#                          geometry nycopt_check_allocation suggests.
#   NYCOPT_MPI_MCA_FLAGS   OpenMPI transport flags for the re-evaluation /
#                          chunked-simulation steps (NOT the MM-Borg launcher).
# shellcheck disable=SC1091
source "${NYCOPT_ROOT}/workflow/cluster.sh"

# Run a short project-Python command from a login-node submit helper inside
# a one-task allocation on the cluster's serial partition, so no project code
# executes on the login node. Arguments are passed to python3 unchanged;
# stdout is the result.
nycopt_login_python() {
    srun ${NYCOPT_SLURM_ACCOUNT:+--account="${NYCOPT_SLURM_ACCOUNT}"} \
         --partition="${NYCOPT_PARTITION_SERIAL}" --nodes=1 \
         --ntasks=1 --time=00:10:00 --quiet python3 "$@"
}

# cd to repo root, load the cluster's Python module (if its profile names
# one), activate ./venv or the profile's conda env, set PYTHONPATH.
nycopt_setup_env() {
    cd "${NYCOPT_ROOT}"
    mkdir -p logs
    # shellcheck disable=SC1091
    source /etc/profile.d/lmod.sh 2>/dev/null || true
    if [[ -n "${NYCOPT_PYTHON_MODULE}" ]]; then
        module load "${NYCOPT_PYTHON_MODULE}" 2>/dev/null || true
    fi
    if [[ -f venv/bin/activate ]]; then
        # shellcheck disable=SC1091
        source venv/bin/activate
    elif ! python3 -c 'import numpy' >/dev/null 2>&1 && [[ -n "${NYCOPT_CONDA_ENV}" ]]; then
        # No ./venv and the PATH python3 can't run the project (e.g. the job
        # was submitted from a shell without the conda env active): activate
        # the profile's conda env directly instead of relying on --export=ALL.
        module load "${NYCOPT_CONDA_MODULE}" 2>/dev/null || true
        if command -v conda >/dev/null 2>&1; then
            eval "$(conda shell.bash hook 2>/dev/null)" || true
            conda activate "${NYCOPT_CONDA_ENV}" 2>/dev/null || true
        fi
        if python3 -c 'import numpy' >/dev/null 2>&1; then
            echo "[_common] activated conda env '${NYCOPT_CONDA_ENV}' — using $(command -v python3)"
        else
            echo "[_common] WARNING: no usable python3 (./venv missing, conda env '${NYCOPT_CONDA_ENV}' not activatable) — using $(command -v python3)"
        fi
    else
        echo "[_common] ./venv not found — using PATH python3: $(command -v python3)"
    fi
    # Make `from borg import ...` work from any CWD. borg.py still loads
    # libborg.so / libborgmm.so relative to CWD, so callers that start MPI
    # (e.g. src/mmborg.py) chdir into lib/borg/ for that call.
    export PYTHONPATH="${PWD}:${PWD}/lib/borg:${PYTHONPATH:-}"
}

# Source the per-experiment env file (KEY=VALUE only; sets the run-identity
# NYCOPT_* knobs that config.py reads at import). $1 = required | optional.
nycopt_source_env_file() {
    local mode="${1:-optional}"
    if [[ -z "${NYCOPT_ENV_FILE:-}" ]]; then
        if [[ "${mode}" == "required" ]]; then
            {
                echo "ERROR: NYCOPT_ENV_FILE is not set."
                echo "This step's run identity (scenario design, MOEA config, objectives)"
                echo "comes from an env file. Submit with:"
                echo "  sbatch --export=ALL,NYCOPT_ENV_FILE=workflow/envs/<file>.env ..."
                echo "Available env files:"
                ls -1 workflow/envs/*.env
            } >&2
            exit 2
        fi
        echo "[_common] no env file set (config.py defaults apply)"
        return 0
    fi
    if [[ ! -f "${NYCOPT_ENV_FILE}" ]]; then
        {
            echo "ERROR: env file not found: ${NYCOPT_ENV_FILE}"
            echo "Available env files:"
            ls -1 workflow/envs/*.env
        } >&2
        exit 2
    fi
    local _cluster="${NYCOPT_CLUSTER}"
    set -a
    # shellcheck disable=SC1090
    source "${NYCOPT_ENV_FILE}"
    set +a
    export NYCOPT_ENV_FILE
    # The cluster is a property of the machine, not of the run: an env file
    # written before cluster profiles existed may still carry NYCOPT_CLUSTER.
    if [[ "${NYCOPT_CLUSTER}" != "${_cluster}" ]]; then
        echo "[_common] NOTE: ${NYCOPT_ENV_FILE} sets NYCOPT_CLUSTER=${NYCOPT_CLUSTER};" \
             "ignored, this machine is '${_cluster}' (workflow/cluster.sh)"
        export NYCOPT_CLUSTER="${_cluster}"
    fi
    echo "[_common] sourced env file: ${NYCOPT_ENV_FILE} (cluster: ${NYCOPT_CLUSTER})"
}

# Set and export FORMULATION. An explicit FORMULATION must be one the env file
# lists in NYCOPT_FORMULATIONS; when it is unset, the env file's single entry is
# used. $1 = fallback where no env file is required. Call after
# nycopt_source_env_file.
nycopt_resolve_formulation() {
    local listed="${NYCOPT_FORMULATIONS:-}"
    if [[ -z "${FORMULATION:-}" ]]; then
        if [[ -n "${listed}" && "${listed}" != *,* ]]; then
            FORMULATION="${listed}"
        elif [[ -z "${listed}" && -n "${1:-}" ]]; then
            FORMULATION="$1"
        else
            echo "ERROR: FORMULATION is unset and the env file does not name exactly" \
                 "one (NYCOPT_FORMULATIONS='${listed}'). Pass FORMULATION=<name>." >&2
            exit 2
        fi
    elif [[ -n "${listed}" && ",${listed}," != *",${FORMULATION},"* ]]; then
        echo "ERROR: FORMULATION=${FORMULATION} is not in the env file's" \
             "NYCOPT_FORMULATIONS='${listed}'." >&2
        exit 2
    fi
    export FORMULATION
}

# Abort unless NYCOPT_PAPER names a registered paper (src/papers.py). The
# figure steps render one paper's sequence into papers/{paper}/figures/, and
# there is no default paper. Call after nycopt_setup_env.
nycopt_require_paper() {
    if ! python3 -c 'from src.papers import get_paper; get_paper()' 2>/dev/null; then
        {
            echo "ERROR: NYCOPT_PAPER is unset or names no registered paper."
            echo "This step renders one paper's figure sequence. Submit with:"
            echo "  sbatch --export=ALL,NYCOPT_PAPER=<paper> ..."
            python3 -c 'from src.papers import PAPERS; print("Registered papers:", ", ".join(PAPERS))'
        } >&2
        exit 2
    fi
    echo "[_common] paper: ${NYCOPT_PAPER}"
}

# Pin BLAS/OpenMP to one thread per rank (prevents contention across MPI
# ranks). Single-process steps call nycopt_full_threads instead.
nycopt_pin_threads() {
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export BLIS_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1
}

# Let BLAS use the whole allocation of a single-process step (generators,
# selectors, figure drivers): $1 = thread count when not under SLURM.
nycopt_full_threads() {
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-${1:-8}}"
    export MKL_NUM_THREADS="${OMP_NUM_THREADS}"
    export OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS}"
}

# Read the run identity back from config.py (single source of truth) so the
# shell and the Python driver agree without value-carrying flags.
# Requires: FORMULATION (exported); SEED (exported; defaults to 1) selects
# the per-seed NFE budget (MOEAConfig.max_evaluations_for_seed). Honors:
# RUN_SLUG, NTASKS_MPI, DEBUG_SIM.
# Sets: SCENARIO, RUN_SLUG, MOEA_CONFIG_NAME, N_ISLANDS, NFE, RUNTIME_FREQ,
# NTASKS_MPI (precedence: caller override > config's total_ntasks_mpi >
# SLURM allocation minus 1).
nycopt_read_run_identity() {
    if [[ "${DEBUG_SIM:-false}" == "true" ]]; then
        # Short window, ~13s/eval — must be exported before config is imported.
        # HISTORIC (single-trace) runs only: ensemble windows come from the
        # staged _meta.json and ignore these overrides.
        # End must stay within config.END_DATE (2023-11-30): the trimmed
        # model's presimulated releases are generated to that December-anchored
        # end, so a later debug end date would run past the presim coverage.
        export PYWRDRB_SIM_START_DATE="2018-01-01"
        export PYWRDRB_SIM_END_DATE="2022-09-30"
    fi

    local _cfg
    # config may print import-time notes (e.g. an unstaged search ensemble);
    # divert them to stderr so only the identity lines reach the mapfile.
    mapfile -t _cfg < <(python3 -c "
import contextlib, io, os, sys
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    import config
sys.stderr.write(_buf.getvalue())
cfg = config.ACTIVE_MOEA_CONFIG
print(config.active_scenario_name())
print(config.derive_slug('${FORMULATION}'))
print(cfg.name)
print(cfg.total_ntasks_mpi if cfg.total_ntasks_mpi is not None else '')
print(cfg.n_islands if cfg.n_islands is not None else '')
_nfe = cfg.max_evaluations_for_seed(int(os.environ.get('SEED', '1')))
print(_nfe if _nfe is not None else '')
print(cfg.runtime_frequency if cfg.runtime_frequency is not None else '')
print(config.SCENARIO_ENSEMBLE_DRAW)
")
    if [[ "${#_cfg[@]}" -lt 8 || -z "${_cfg[0]:-}" ]]; then
        echo "ERROR: config import failed while reading the run identity" \
             "(see the traceback above; e.g. an invalid NYCOPT_ENSEMBLE_DRAW" \
             "for this design)." >&2
        exit 4
    fi
    SCENARIO="${_cfg[0]}"
    # RUN_SLUG escape hatch wins outright; otherwise use the derived moea slug.
    if [[ -z "${RUN_SLUG:-}" ]]; then
        export RUN_SLUG="${_cfg[1]}"
    fi
    MOEA_CONFIG_NAME="${_cfg[2]}"
    N_ISLANDS="${_cfg[4]}"
    NFE="${_cfg[5]}"
    RUNTIME_FREQ="${_cfg[6]}"
    ENSEMBLE_DRAW="${_cfg[7]}"

    if [[ -n "${NTASKS_MPI:-}" ]]; then
        :  # caller override wins (e.g. submit_smoke.sh sizing to its allocation)
    elif [[ -n "${_cfg[3]}" ]]; then
        NTASKS_MPI="${_cfg[3]}"
    else
        NTASKS_MPI="$(( ${SLURM_NTASKS:-200} - 1 ))"
    fi
}

# Verify the SLURM allocation fits the MPI launch the MOEA config demands.
# The rank count itself always comes from config (nycopt_read_run_identity);
# the static #SBATCH geometry is only a container for it. This guard makes a
# too-small allocation fail fast (before Borg starts) with the exact sbatch
# geometry to use, and flags allocations wasting a node's worth of cores.
# Requires: nycopt_read_run_identity ran first (NTASKS_MPI set).
nycopt_check_allocation() {
    [[ -z "${SLURM_NTASKS:-}" ]] && return 0   # not under SLURM (local run)
    local need="${NTASKS_MPI}"
    local have="${SLURM_NTASKS}"
    if (( have < need )); then
        local nodes=$(( (need + NYCOPT_RANKS_PER_NODE - 1) / NYCOPT_RANKS_PER_NODE ))
        {
            echo "ERROR: allocation too small for the active MOEA config."
            echo "  MOEA config '${MOEA_CONFIG_NAME}' needs ${need} MPI ranks;"
            echo "  this job allocated only ${have} tasks (SLURM_NTASKS)."
            echo "  Resubmit with a matching geometry, e.g.:"
            echo "    sbatch --nodes=${nodes} --ntasks-per-node=${NYCOPT_RANKS_PER_NODE} ..."
        } >&2
        exit 3
    fi
    if (( have - need >= NYCOPT_RANKS_PER_NODE )); then
        echo "[_common] WARNING: allocation has $(( have - need )) idle tasks" \
             "(need ${need}, allocated ${have}) — a whole node or more is unused."
    fi
    echo "[_common] allocation OK: ${need} MPI ranks in ${have} allocated tasks"
}

# Abort when the active design's projected node RSS at this packing
# (config.search_node_rss_gb) exceeds config.NODE_MEMORY_SAFETY_FRACTION x
# config.NODE_MEMORY_GB. NYCOPT_MEMORY_OVERRIDE=1 warns instead;
# NYCOPT_MEM_SAMPLE_S=<s> starts a background sampler of this node's used
# memory into logs/mem_<jobid>_<host>.log (first node only). Skipped outside
# SLURM. Requires: nycopt_read_run_identity ran first.
nycopt_check_memory() {
    [[ -z "${SLURM_NTASKS:-}" ]] && return 0   # not under SLURM (local run)
    local per_node="${SLURM_NTASKS_PER_NODE:-}"
    per_node="${per_node%%(*}"   # SLURM may report e.g. "128(x12)"
    if [[ -z "${per_node}" ]]; then
        per_node=$(( (SLURM_NTASKS + ${SLURM_JOB_NUM_NODES:-1} - 1) / ${SLURM_JOB_NUM_NODES:-1} ))
    fi
    local verdict
    verdict="$(NYCOPT_RANKS_PER_NODE_CHECK="${per_node}" python3 -c "
import contextlib, io, os, sys
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    import config
sys.stderr.write(_buf.getvalue())
d = config.ACTIVE_SCENARIO_DESIGN
spec = config.SEARCH_ENSEMBLE_SPEC
n = d.n_realizations or 1
years = d.realization_years or config.SCENARIO_YEARS
if spec is not None and not spec.is_ensemble:
    n, years = 1, 78          # single observed trace (historic)
batch = config.SEARCH_REALIZATION_BATCH
per_node = int(os.environ['NYCOPT_RANKS_PER_NODE_CHECK'])
gb = config.search_node_rss_gb(per_node, n, years, batch)
line = config.NODE_MEMORY_GB * config.NODE_MEMORY_SAFETY_FRACTION
print(f'{gb:.0f} {line:.0f} {n} {years} {batch}')
")"
    # shellcheck disable=SC2086
    set -- ${verdict}
    local gb="$1" line="$2" n="$3" years="$4" batch="$5"
    echo "[_common] memory estimate: ~${gb} GB/node at ${per_node} ranks/node" \
         "(N=${n}, L=${years}, batch=${batch}; safety line ${line} GB)"
    if [[ -n "${NYCOPT_MEM_SAMPLE_S:-}" && "${NYCOPT_MEM_SAMPLE_S}" != "0" ]]; then
        local mem_log="logs/mem_${SLURM_JOB_ID:-local}_$(hostname).log"
        ( while :; do
              echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) used_MB=$(free -m | awk '/Mem:/{print $3}')"
              sleep "${NYCOPT_MEM_SAMPLE_S}"
          done ) > "${mem_log}" 2>/dev/null &
        echo "[_common] node-memory sampler started (every ${NYCOPT_MEM_SAMPLE_S}s) -> ${mem_log}"
    fi
    if (( gb > line )); then
        if [[ "${NYCOPT_MEMORY_OVERRIDE:-0}" == "1" ]]; then
            echo "[_common] WARNING: above the memory safety line; continuing (NYCOPT_MEMORY_OVERRIDE=1)" >&2
            return 0
        fi
        {
            echo "ERROR: projected node memory ${gb} GB exceeds the ${line} GB safety line."
            echo "  Set NYCOPT_SEARCH_REALIZATION_BATCH (e.g. 150 at N=300) in the env file,"
            echo "  or lower --ntasks-per-node. NYCOPT_MEMORY_OVERRIDE=1 forces the launch."
        } >&2
        exit 5
    fi
}

# Write a full reproducibility manifest (run identity, allocation, git state,
# config + env-file snapshots) to
# outputs/run_manifests/{scenario}/{slug}/seed{N}_{jobid}/.
# Requires: nycopt_read_run_identity ran first; FORMULATION, SEED set.
nycopt_write_manifest() {
    local run_tag="${RUN_SLUG}_seed${SEED}_${SLURM_JOB_ID:-local}"
    local run_log_dir="outputs/run_manifests/${SCENARIO}/${RUN_SLUG}/seed${SEED}_${SLURM_JOB_ID:-local}"
    mkdir -p "${run_log_dir}"

    {
        echo "=== Run manifest: ${run_tag} ==="
        echo "Date:            $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "Host:            $(hostname)"
        echo "SLURM_JOB_ID:    ${SLURM_JOB_ID:-n/a}"
        echo "SLURM_JOB_NAME:  ${SLURM_JOB_NAME:-n/a}"
        echo "Nodes:           ${SLURM_JOB_NUM_NODES:-1}"
        echo "Alloc ntasks:    ${SLURM_NTASKS:-?}"
        echo "MPI ntasks used: ${NTASKS_MPI}"
        echo "Env file:        ${NYCOPT_ENV_FILE:-<none>}"
        echo "Formulation:     ${FORMULATION}"
        echo "Scenario design: ${SCENARIO}"
        echo "MOEA config:     ${MOEA_CONFIG_NAME}"
        echo "Slug:            ${RUN_SLUG}"
        echo "Seed:            ${SEED}"
        echo "Ensemble draw:   ${ENSEMBLE_DRAW:-0}"
        echo "N islands:       ${N_ISLANDS}"
        echo "NFE/island:      ${NFE} (seed ${SEED})"
        echo "NFE by seed:     ${NYCOPT_MAX_EVALUATIONS_BY_SEED:-<config default>}"
        echo "Realiz. batch:   ${NYCOPT_SEARCH_REALIZATION_BATCH:-0}"
        echo "Runtime freq:    ${RUNTIME_FREQ}"
        echo "Debug sim:       ${DEBUG_SIM:-false}"
        echo "Checkpoint:      ${CHECKPOINT:-false}"
        echo "OBJECTIVES:      ${NYCOPT_OBJECTIVES:-<config default>}"
        echo "SCENARIO_DESIGN: ${NYCOPT_SCENARIO_DESIGN:-<config default>}"
        echo "MOEA_CONFIG:     ${NYCOPT_MOEA_CONFIG:-<config default>}"
        echo "TS_ON:           ${NYCOPT_TS_ON:-<config default>}"
        echo "CLUSTER:         ${NYCOPT_CLUSTER} (${NYCOPT_RANKS_PER_NODE} ranks/node, ${NYCOPT_NODE_MEMORY_GB} GB/node)"
        echo "Python:          $(which python3)"
        echo "Python version:  $(python3 --version 2>&1)"
        echo "---- git ----"
        git rev-parse HEAD 2>/dev/null || echo "(not a git repo)"
        git status --porcelain 2>/dev/null || true
    } > "${run_log_dir}/manifest.txt"

    cp config.py "${run_log_dir}/config_snapshot.py" 2>/dev/null || true
    [[ -n "${NYCOPT_ENV_FILE:-}" ]] && cp "${NYCOPT_ENV_FILE}" "${run_log_dir}/env_snapshot.env" 2>/dev/null
    git diff HEAD > "${run_log_dir}/uncommitted.diff" 2>/dev/null || true

    echo "=== Run manifest written to ${run_log_dir}/manifest.txt ==="
    cat "${run_log_dir}/manifest.txt"
}

# Config-derived pre-flight for the MM-Borg launcher: echo the resolved run
# identity for the job log, and fail fast only on genuine inconsistencies
# (unstaged scenario design, schema-only MOEA config, bad formulation name,
# out-of-range ensemble draw, or an already-completed (design, slug, seed)
# replicate — the last so no optimization is ever silently repeated;
# NYCOPT_OVERWRITE=1 overrides).
# Expectations come FROM config — nothing here hardcodes an experiment.
# Requires: FORMULATION, SEED exported.
nycopt_preflight_mmborg() {
    echo "=== Pre-flight verification (config-derived) ==="
    python3 -c "
import os
import config
from src.formulations import get_n_vars

f = os.environ['FORMULATION']
seed = int(os.environ.get('SEED', '1'))
cfg = config.ACTIVE_MOEA_CONFIG
spec = config.SEARCH_ENSEMBLE_SPEC
obj = config.get_objective_set()
design = config.ACTIVE_SCENARIO_DESIGN
draw = config.SCENARIO_ENSEMBLE_DRAW

print('Scenario design :', config.active_scenario_name())
print('Ensemble draw   :', draw, f'| design K = {design.n_ensemble_draws}')
print('Search ensemble :', None if spec is None else spec.preset_name,
      '| is_ensemble =', None if spec is None else spec.is_ensemble)
print('MOEA config     :', cfg.name, '| islands =', cfg.n_islands,
      '| NFE/island (this seed) =', cfg.max_evaluations_for_seed(seed),
      '| ranks =', cfg.total_ntasks_mpi, '| seeds =', cfg.n_seeds)
print('Realization batch:', config.SEARCH_REALIZATION_BATCH or 'off (one scenario block)')
print('Salinity LSTM   :', config.INCLUDE_SALINITY_MODEL)
print('Temperature LSTM:', config.INCLUDE_TEMPERATURE_MODEL)
print('Formulation     :', f, '| n_vars =', get_n_vars(f))
print('n_objs          :', obj.n_objs)
print('Objectives      :', obj.names)
print('Epsilons        :', obj.epsilons)

assert 0 <= draw < design.n_ensemble_draws, (
    f'NYCOPT_ENSEMBLE_DRAW={draw} is out of range for scenario design '
    f'{design.name!r} (valid draws: 0..{design.n_ensemble_draws - 1}).')
assert spec is not None, (
    'SEARCH_ENSEMBLE_SPEC is None: the scenario design '
    f'{config.active_scenario_name()!r} could not resolve its search ensemble. '
    'Stage it first (workflow steps 02-04) or pick a staged design in the env file.')
assert None not in (cfg.n_islands, cfg.n_workers_per_island,
                    cfg.max_evaluations_for_seed(seed)), (
    f'MOEA config {cfg.name!r} is schema-only (unset numbers) and cannot launch; '
    'set NYCOPT_MOEA_CONFIG to a concrete config (see src/moea_config.py).')

# Duplicate-run guard: the .set file is written once, at successful completion,
# so its existence means this exact (design, slug, seed) replicate already ran.
# (A crashed run leaves runtime/ files but no .set and may be relaunched.)
slug = config.derive_slug(f)
set_file = (config.OUTPUTS_DIR / config.active_scenario_name() / slug
            / 'sets' / f'seed_{seed:02d}_{slug}.set')
if set_file.exists() and os.environ.get('NYCOPT_OVERWRITE') != '1':
    raise SystemExit(
        f'REFUSING to relaunch: {set_file} already exists, so this '
        f'(design, draw, seed) optimization already completed. Pick an unused '
        f'DRAW=/--array seed, or pass NYCOPT_OVERWRITE=1 to overwrite it.')
print('Pre-flight OK.')
"
}

# Run a table of figure "studies" for the SI figure drivers
# (workflow/supplemental/si_figures_*.sh). Each study is one line on stdin:
#
#   <name>|<prerequisite path>|<command>
#
# A study whose prerequisite path is missing is SKIPPED with a message rather
# than failing the driver, so a partially-complete campaign still regenerates
# every figure it can. SI_ONLY=<comma,list> restricts the run to named studies.
# Blank lines and lines starting with '#' are ignored.
#
# Returns non-zero if any study that actually ran failed.
nycopt_run_figure_studies() {
    local tag="${1:-si}"
    local only="${SI_ONLY:-}"
    local name prereq cmd rc=0 ran=0 skipped=0

    while IFS='|' read -r name prereq cmd; do
        [[ -z "${name}" || "${name}" == \#* ]] && continue
        if [[ -n "${only}" && ",${only}," != *",${name},"* ]]; then
            continue
        fi
        if [[ -n "${prereq}" && ! -e "${prereq}" ]]; then
            echo "[${tag}] SKIP ${name} — prerequisite missing: ${prereq}"
            skipped=$(( skipped + 1 ))
            continue
        fi
        echo "[${tag}] RUN  ${name}"
        if eval "${cmd}"; then
            ran=$(( ran + 1 ))
        else
            echo "[${tag}] FAIL ${name}" >&2
            rc=1
        fi
    done

    echo "[${tag}] ${ran} study/studies run, ${skipped} skipped"
    return "${rc}"
}
