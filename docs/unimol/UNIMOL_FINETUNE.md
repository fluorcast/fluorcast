# Uni-Mol Fine-Tuning

Fine-tunes a pretrained 3D transformer (Uni-Mol, via the `unimol_tools` package)
end to end on absorption, emission, quantum yield and Stokes shift. This is the
"trained transformer" counterpart to the frozen ConforFormer features: the whole
encoder is updated, not only a model on top of fixed embeddings.

## Design

- **Model:** pretrained Uni-Mol encoder → 512-d molecule representation (CLS
  token), concatenated with the same solvent descriptors (plus missingness
  indicators) used by `scripts/train_conforformer_downstream.py`, then a small
  multi-task head (512 → 4 targets). Missing labels are masked out of the loss;
  targets and solvent features are standardized on training rows only.
- **Pretrained weights:** `--data-type molecule` (general molecules, keeps H) or
  `--data-type oled` (OLED emitters, no H).
- **Split:** read from a ConforFormer downstream run's `split_assignments.csv`, so
  train / model-selection / final-test rows are identical and every comparison
  with Morgan and ConforFormer is paired by `row_id`.
- **Training:** AdamW (encoder lr 1e-4, head lr 1e-3), warmup then linear decay,
  mixed precision on GPU, gradient clipping. The best epoch is chosen on the
  model-selection split (mean MAE in training-SD units over the four targets);
  the final-test split is scored once with that checkpoint.
- **Stokes shift:** emission − absorption on rows with both, positive only — the
  same definition as the ConforFormer trainer.
- **Conformers:** one RDKit conformer per dye (Uni-Mol's own generator), cached in
  a pickle and reused by every seed.

Outputs follow the ConforFormer downstream layout (`metrics.csv`,
`selection_results.csv`, `predictions/<target>__not_applicable__unimol_finetuned_solvent.csv`,
`training_log.csv`, `training_manifest.json`), so
`scripts/summarize_conforformer_results.py --extra-runs` adds Uni-Mol as a column
next to Morgan and ConforFormer, including the paired bootstrap test.

## Nibi setup (once, on a login node)

Uni-Mol uses its own virtual environment, separate from the ConforFormer one.

```bash
cd ~/scratch/FluorCast
module purge && module load StdEnv/2023 python/3.11 gcc rdkit
virtualenv --no-download --system-site-packages ~/scratch/venvs/fluorcast-unimol
source ~/scratch/venvs/fluorcast-unimol/bin/activate
python -m pip install --no-index --upgrade pip
# Do NOT install requirements.txt here: it pins numpy<2, but unimol_tools needs numpy>=2 (pandas/rdkit come from the modules).
python -m pip install --no-index scikit-learn pyyaml joblib
python -m pip install --no-index torch
python -m pip install "unimol_tools==0.1.6" huggingface_hub   # version tested on the laptop
python -c "import torch, unimol_tools; print(torch.__version__, 'cuda build', torch.version.cuda)"

# Compute nodes have no internet: download the pretrained weights now.
export UNIMOL_WEIGHT_DIR=$HOME/scratch/unimol_weights
python - <<'PY'
from unimol_tools.config import MODEL_CONFIG
from unimol_tools.weights import get_weight_dir, weight_download
for name in ["molecule_all_h", "oled"]:
    weight_download(MODEL_CONFIG["weight"][name], get_weight_dir())
    weight_download(MODEL_CONFIG["dict"][name], get_weight_dir())
PY
ls -lh $UNIMOL_WEIGHT_DIR
```

## Run on Nibi

1. Build the conformer cache once per data type (CPU job):

```bash
export SBATCH_ACCOUNT=def-yzhao
CONF=$(sbatch --parsable slurm/unimol/build_unimol_conformers.sbatch)
```

2. Fine-tune on the same splits as the ConforFormer runs (one GPU job each):

```bash
RUN=outputs/conforformer/downstream/full_20261201T020605Z
for s in 0 1 2; do
  FLUORCAST_SPLIT_DIR=${RUN}_seed$s FLUORCAST_SEED=$s \
    sbatch --dependency=afterok:$CONF slurm/unimol/train_unimol_finetune.sbatch
  FLUORCAST_SPLIT_DIR=${RUN}_scaffold_seed$s FLUORCAST_SEED=$s \
    sbatch --dependency=afterok:$CONF slurm/unimol/train_unimol_finetune.sbatch
done
```

Options: `FLUORCAST_UNIMOL_DATA_TYPE=oled`, `FLUORCAST_UNIMOL_EPOCHS` (40),
`FLUORCAST_UNIMOL_PATIENCE` (8), `FLUORCAST_UNIMOL_BATCH_SIZE` (64).
Outputs go to `outputs/unimol/<split folder name>_<data type>/`.

3. Compare (after downloading the folders):

```bash
python scripts/summarize_conforformer_results.py \
  --runs        outputs/conforformer/downstream/full_<id>_seed{0,1,2} \
  --extra-runs  outputs/unimol/full_<id>_seed{0,1,2}_molecule \
  --out-dir     outputs/plots/conforformer_vs_unimol
```

## Laptop (WSL) canary

A separate conda env `unimol` (Python 3.11, PyTorch cu124, `unimol_tools`) runs
the same script on the 256-dye canary split:

```bash
python scripts/train_unimol_finetune.py \
  --split-assignments outputs/conforformer/downstream/canary_laptop_rf/split_assignments.csv \
  --out-dir ~/unimol_runs/canary --model-out-dir ~/unimol_runs/models/canary \
  --epochs 40 --batch-size 16 --num-workers 2
```

Keep the laptop from sleeping during runs; WSL pauses while Windows sleeps.
