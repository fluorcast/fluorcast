#!/bin/bash
#SBATCH --job-name=unimol_case
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

# Predicts the case-study dyes with every finished fine-tuned Uni-Mol run of one
# ConforFormer run id (all splits, seeds and weight types found), on CPU.
# Seeds of the same split / weights are averaged in ensemble_predictions.csv.
#
# Optional: FLUORCAST_RUN_ID (default full_20261201T020605Z),
#           FLUORCAST_CASE_OUT (default outputs/case_studies/unimol).

set -euo pipefail

PROJECT_ROOT="${FLUORCAST_REPO:-${SLURM_SUBMIT_DIR:-$HOME/scratch/FluorCast}}"
cd "$PROJECT_ROOT"
mkdir -p outputs/slurm

module purge || true
module load StdEnv/2023 python/3.11 gcc rdkit

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export UNIMOL_WEIGHT_DIR="${UNIMOL_WEIGHT_DIR:-$HOME/scratch/unimol_weights}"
export HF_HUB_OFFLINE=1
PYTHON="${FLUORCAST_UNIMOL_PYTHON:-$HOME/scratch/venvs/fluorcast-unimol/bin/python}"
RUN_ID="${FLUORCAST_RUN_ID:-full_20261201T020605Z}"

RUNS=()
for d in outputs/unimol/${RUN_ID}_*; do
  [[ -f "models/unimol/$(basename "$d")/model.pt" ]] && RUNS+=("$d")
done
if [[ ${#RUNS[@]} -eq 0 ]]; then
  echo "ERROR: no finished Uni-Mol runs for ${RUN_ID} (models/unimol/<run>/model.pt)" >&2
  exit 2
fi
echo "Predicting with ${#RUNS[@]} runs: ${RUNS[*]}"

"$PYTHON" scripts/predict_unimol_case.py \
  --runs "${RUNS[@]}" \
  --out-dir "${FLUORCAST_CASE_OUT:-outputs/case_studies/unimol}" \
  --device cpu
