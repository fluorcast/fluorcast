#!/bin/bash
#SBATCH --job-name=unimol_ft
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=h100:1
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Fine-tunes Uni-Mol (+ solvent descriptors) on the exact split of a ConforFormer
# downstream run, so results compare row by row with Morgan / ConforFormer.
#
# Required: FLUORCAST_SPLIT_DIR = a ConforFormer downstream folder, e.g.
#   outputs/conforformer/downstream/full_20261201T020605Z_seed0
#   outputs/conforformer/downstream/full_20261201T020605Z_scaffold_seed1
# Output: outputs/unimol/<that folder name>_<data type>/ and models/unimol/... .
# Build the conformer cache first with slurm/unimol/build_unimol_conformers.sbatch.

set -euo pipefail

PROJECT_ROOT="${FLUORCAST_REPO:-${SLURM_SUBMIT_DIR:-$HOME/scratch/FluorCast}}"
cd "$PROJECT_ROOT"
mkdir -p outputs/slurm

module purge || true
module load StdEnv/2023 python/3.11 gcc rdkit

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
# Compute nodes have no internet: weights must already be in this folder (see docs/unimol/UNIMOL_FINETUNE.md).
export UNIMOL_WEIGHT_DIR="${UNIMOL_WEIGHT_DIR:-$HOME/scratch/unimol_weights}"
export HF_HUB_OFFLINE=1
PYTHON="${FLUORCAST_UNIMOL_PYTHON:-$HOME/scratch/venvs/fluorcast-unimol/bin/python}"
: "${FLUORCAST_SPLIT_DIR:?FLUORCAST_SPLIT_DIR (a ConforFormer downstream folder) is required}"
DATA_TYPE="${FLUORCAST_UNIMOL_DATA_TYPE:-molecule}"
if [[ "$DATA_TYPE" == "oled" ]]; then H=noh; else H=allh; fi
CACHE="${FLUORCAST_UNIMOL_CONFORMER_CACHE:-outputs/unimol/conformers_${H}.pkl}"
SEED="${FLUORCAST_SEED:-0}"
TAG="$(basename "$FLUORCAST_SPLIT_DIR")_${DATA_TYPE}"

if [[ ! -f "$CACHE" ]]; then
  echo "ERROR: conformer cache $CACHE not found; run build_unimol_conformers.sbatch first" >&2
  exit 2
fi

"$PYTHON" scripts/train_unimol_finetune.py \
  --split-assignments "$FLUORCAST_SPLIT_DIR/split_assignments.csv" \
  --out-dir "outputs/unimol/$TAG" \
  --model-out-dir "models/unimol/$TAG" \
  --conformer-cache "$CACHE" \
  --data-type "$DATA_TYPE" \
  --seed "$SEED" \
  --epochs "${FLUORCAST_UNIMOL_EPOCHS:-40}" \
  --patience "${FLUORCAST_UNIMOL_PATIENCE:-8}" \
  --batch-size "${FLUORCAST_UNIMOL_BATCH_SIZE:-64}" \
  --num-workers $(( SLURM_CPUS_PER_TASK - 2 )) \
  --device cuda
