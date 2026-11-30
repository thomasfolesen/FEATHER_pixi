# Source only from a submitted job. Repository updates happen before sbatch.
set -eo pipefail
cd "${PROJECT_DIR:-$HOME/FEATHER_pixi}"
module load Anaconda3/2025.06-1
eval "$(conda shell.bash hook)"
conda activate osm-env
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export MPLCONFIGDIR
MPLCONFIGDIR=$(mktemp -d "${TMPDIR:-/tmp}/feather-mpl.XXXXXX")
trap 'rm -rf -- "$MPLCONFIGDIR"' EXIT
echo "Started: $(date) | Node: $(hostname) | Project: $PWD"
if command -v git >/dev/null 2>&1; then
    echo "Commit: $(git rev-parse --short HEAD)"
fi
python --version
