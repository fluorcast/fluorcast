#!/bin/bash
#SBATCH --job-name=unimol_conf
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Builds the Uni-Mol conformer cache (one RDKit conformer per dye) once, so all
# fine-tuning jobs reuse it. FLUORCAST_UNIMOL_DATA_TYPE=molecule keeps hydrogens,
# oled drops them, so each data type has its own cache file.

set -euo pipefail

PROJECT_ROOT="${FLUORCAST_REPO:-${SLURM_SUBMIT_DIR:-$HOME/scratch/FluorCast}}"
cd "$PROJECT_ROOT"
mkdir -p outputs/slurm outputs/unimol

module purge || true
module load StdEnv/2023 python/3.11 gcc rdkit

export OMP_NUM_THREADS=1
export UNIMOL_WEIGHT_DIR="${UNIMOL_WEIGHT_DIR:-$HOME/scratch/unimol_weights}"
export HF_HUB_OFFLINE=1
PYTHON="${FLUORCAST_UNIMOL_PYTHON:-$HOME/scratch/venvs/fluorcast-unimol/bin/python}"
DATA_TYPE="${FLUORCAST_UNIMOL_DATA_TYPE:-molecule}"
if [[ "$DATA_TYPE" == "oled" ]]; then H=noh; else H=allh; fi
CACHE="${FLUORCAST_UNIMOL_CONFORMER_CACHE:-outputs/unimol/conformers_${H}.pkl}"

"$PYTHON" scripts/train_unimol_finetune.py \
  --conformers-only \
  --data-type "$DATA_TYPE" \
  --conformer-cache "$CACHE" \
  --conformer-workers "${SLURM_CPUS_PER_TASK}"
