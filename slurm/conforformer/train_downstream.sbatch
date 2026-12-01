#!/bin/bash
#SBATCH --job-name=cf_downstream
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

set -euo pipefail

PROJECT_ROOT="${FLUORCAST_REPO:-${SLURM_SUBMIT_DIR:-$HOME/scratch/FluorCast}}"
cd "$PROJECT_ROOT"
mkdir -p outputs/slurm

module purge || true
module load python/3.11
module load gcc
module load rdkit

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

PYTHON="${FLUORCAST_PYTHON:-$HOME/scratch/venvs/fluorcast-conforformer/bin/python}"
: "${FLUORCAST_RUN_ROOT:?FLUORCAST_RUN_ROOT is required}"
RUN_ID="$(basename "$FLUORCAST_RUN_ROOT")"
SEED="${FLUORCAST_SEED:-0}"
SPLIT_TYPE="${FLUORCAST_SPLIT_TYPE:-molecule}"
# One output folder per split and seed so runs never overwrite each other.
# The molecule split keeps the original <run_id>_seed<N> name; other splits add the split name.
if [[ "$SPLIT_TYPE" == "molecule" ]]; then TAG="${RUN_ID}_seed${SEED}"; else TAG="${RUN_ID}_${SPLIT_TYPE}_seed${SEED}"; fi
DOWNSTREAM_ROOT="${FLUORCAST_DOWNSTREAM_ROOT:-outputs/conforformer/downstream/${TAG}}"
MODEL_ROOT="${FLUORCAST_MODEL_ROOT:-models/conforformer_downstream/${TAG}}"
DATASET="${FLUORCAST_DATASET:-data/processed/fluodb_lite/combined_deduplicated.csv}"
SOLVENT_DESCRIPTORS="${FLUORCAST_SOLVENT_DESCRIPTORS:-data/solvent_descriptors_expanded_deep4chem.csv}"

"$PYTHON" scripts/train_conforformer_downstream.py \
  --dataset "$DATASET" \
  --embedding-run-root "$FLUORCAST_RUN_ROOT" \
  --solvent-descriptors "$SOLVENT_DESCRIPTORS" \
  --out-dir "$DOWNSTREAM_ROOT" \
  --model-out-dir "$MODEL_ROOT" \
  --split-type "$SPLIT_TYPE" \
  --seed "$SEED" \
  --n-jobs "${SLURM_CPUS_PER_TASK}"

