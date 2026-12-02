"""Fine-tune a pretrained Uni-Mol transformer (with solvent descriptors) on fluorescence targets.

Unlike the frozen ConforFormer pipeline, the whole Uni-Mol encoder is trained end to end.
The pretrained 512-d molecule representation (CLS token) is concatenated with the same
solvent descriptors used by ``train_conforformer_downstream.py`` and passed to a small
multi-task head predicting absorption, emission, quantum yield and Stokes shift together
(missing labels are masked out of the loss).

The split is read from a ConforFormer downstream run (``split_assignments.csv``), so the
train / model-selection / final-test rows are identical and the results can be compared
row by row with Morgan and ConforFormer (``scripts/summarize_conforformer_results.py``).
The best epoch is chosen on the model-selection split; the final-test split is scored once.

Needs the separate ``unimol`` environment (``pip install unimol_tools``) plus RDKit, pandas
and scikit-learn. Outputs mirror the ConforFormer downstream layout:

    <out-dir>/metrics.csv, selection_results.csv, training_log.csv, training_manifest.json
    <out-dir>/predictions/<target>__not_applicable__unimol_finetuned_solvent.csv
    <model-out-dir>/model.pt

Example (laptop canary):

    python scripts/train_unimol_finetune.py \
        --split-assignments outputs/conforformer/downstream/canary_laptop_rf/split_assignments.csv \
        --out-dir outputs/unimol/canary_seed0 --model-out-dir models/unimol/canary_seed0 \
        --epochs 20 --batch-size 16
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from chemfluor.conforformer.downstream import (  # noqa: E402
    TARGETS,
    load_solvent_descriptors,
    merge_solvent_descriptors,
)

FEATURE_SET = "unimol_finetuned_solvent"
POOLING = "not_applicable"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", type=Path, default=Path("data/processed/fluodb_lite/combined_deduplicated.csv"))
    p.add_argument("--split-assignments", type=Path, default=None,
                   help="split_assignments.csv from a ConforFormer downstream run (same rows and split). "
                        "Required unless --conformers-only.")
    p.add_argument("--conformers-only", action="store_true",
                   help="Only build the conformer cache for every dye in the dataset, then exit (CPU job).")
    p.add_argument("--solvent-descriptors", type=Path, default=Path("data/solvent_descriptors_expanded_deep4chem.csv"))
    p.add_argument("--out-dir", type=Path, default=None, help="Required for training.")
    p.add_argument("--model-out-dir", type=Path, default=None, help="Required for training.")
    p.add_argument("--data-type", choices=["molecule", "oled"], default="molecule",
                   help="Pretrained Uni-Mol weights: general molecules or OLED emitters.")
    p.add_argument("--remove-hs", choices=["auto", "yes", "no"], default="auto",
                   help="auto = keep H for 'molecule' (all-H weights), drop H for 'oled' (no-H weights).")
    p.add_argument("--conformer-cache", type=Path, default=None,
                   help="Pickle of RDKit coordinates per dye, reused across seeds (default: <out-dir>/conformers.pkl).")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4, help="Learning rate for the pretrained encoder.")
    p.add_argument("--head-lr", type=float, default=1e-3, help="Learning rate for the new prediction head.")
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--max-atoms", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--conformer-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--no-amp", action="store_true", help="Disable mixed precision on GPU.")
    return p.parse_args()


# ----------------------------------------------------------------------------- data

def load_rows(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str]]:
    """Dataset rows restricted to the given split, with targets and solvent descriptors."""
    data = pd.read_csv(args.dataset, low_memory=False)
    data = data.dropna(subset=["canonical_chromophore_smiles"]).reset_index(drop=True)
    data["row_id"] = np.arange(len(data))  # same row_id definition as the ConforFormer pipeline
    split = pd.read_csv(args.split_assignments)
    rows = data.merge(split[["row_id", "canonical_chromophore_smiles", "split"]], on="row_id",
                      suffixes=("", "_split"), validate="one_to_one")
    if not (rows["canonical_chromophore_smiles"] == rows["canonical_chromophore_smiles_split"]).all():
        raise ValueError("split_assignments.csv does not match the dataset row ids")
    rows = rows.drop(columns=["canonical_chromophore_smiles_split"])

    for t in ["absorption_nm", "emission_nm", "quantum_yield"]:
        rows[t] = pd.to_numeric(rows[t], errors="coerce")
    stokes = rows["emission_nm"] - rows["absorption_nm"]
    rows["stokes_shift_nm"] = stokes.where(stokes > 0)  # positive paired rows only, as in the ConforFormer trainer

    rows, solvent_columns = merge_solvent_descriptors(rows, load_solvent_descriptors(args.solvent_descriptors))
    values = rows[solvent_columns].apply(pd.to_numeric, errors="coerce")
    missing = values.isna().astype(np.float32)
    missing.columns = [f"{c}__missing" for c in solvent_columns]
    rows = pd.concat([rows.drop(columns=solvent_columns), values, missing], axis=1)
    return rows, solvent_columns + list(missing.columns)


def _coords(job: tuple[str, int, bool]):
    from unimol_tools.data.conformer import inner_smi2coords
    smiles, seed, remove_hs = job
    try:
        atoms, coords, _ = inner_smi2coords(smiles, seed=seed, mode="fast", remove_hs=remove_hs)
        return smiles, (list(atoms), np.asarray(coords, dtype=np.float32))
    except Exception:  # unparsable SMILES etc. -> dropped later
        return smiles, None


def conformers(smiles: list[str], cache: Path, remove_hs: bool, workers: int) -> dict[str, tuple]:
    """One RDKit conformer per dye (Uni-Mol's own generator), cached so seeds reuse it."""
    store: dict[str, tuple] = {}
    if cache.exists():
        with cache.open("rb") as fh:
            store = pickle.load(fh)
    todo = [s for s in smiles if s not in store]
    if todo:
        print(f"generating conformers for {len(todo)} dyes ({len(store)} cached)", flush=True)
        with Pool(processes=max(1, workers)) as pool:
            for i, (s, value) in enumerate(pool.imap_unordered(_coords, [(s, 42, remove_hs) for s in todo], chunksize=16)):
                store[s] = value
                if (i + 1) % 2000 == 0:
                    print(f"  {i + 1}/{len(todo)}", flush=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("wb") as fh:
            pickle.dump(store, fh)
    return store


class RowDataset:
    def __init__(self, rows, coords, solvent, targets, dictionary, max_atoms, remove_hs, data_type):
        self.smiles = rows["canonical_chromophore_smiles"].to_numpy()
        self.coords, self.solvent, self.targets = coords, solvent, targets
        self.dictionary, self.max_atoms, self.remove_hs, self.data_type = dictionary, max_atoms, remove_hs, data_type

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, i):
        from unimol_tools.data.conformer import coords2unimol
        atoms, xyz = self.coords[self.smiles[i]]
        feat = coords2unimol(atoms, xyz, self.dictionary, self.max_atoms, remove_hs=self.remove_hs,
                             data_type=self.data_type)
        return feat, self.solvent[i], self.targets[i]


# ----------------------------------------------------------------------------- model

def build_model(data_type: str, remove_hs: bool, n_solvent: int, n_targets: int):
    import torch.nn as nn
    from unimol_tools.models.unimol import UniMolModel

    class SolventUniMol(nn.Module):
        def __init__(self):
            super().__init__()
            import torch
            # The OLED checkpoint stores its training args as argparse.Namespace, which torch>=2.6
            # refuses under weights_only loading; allow exactly that class (official Uni-Mol weights).
            with torch.serialization.safe_globals([argparse.Namespace]):
                self.unimol = UniMolModel(output_dim=1, data_type=data_type, remove_hs=remove_hs)  # loads pretrained weights
            dim = self.unimol.args.encoder_embed_dim
            self.head = nn.Sequential(nn.Linear(dim + n_solvent, 512), nn.GELU(), nn.Dropout(0.1),
                                      nn.Linear(512, n_targets))

        def forward(self, batch, solvent):
            import torch
            rep = self.unimol(**batch, return_repr=True)
            return self.head(torch.cat([rep, solvent.to(rep.dtype)], dim=1))

    return SolventUniMol()


def main() -> int:
    args = parse_args()
    import torch
    from torch.utils.data import DataLoader

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    remove_hs = args.data_type == "oled" if args.remove_hs == "auto" else args.remove_hs == "yes"
    if args.conformers_only:
        if args.conformer_cache is None:
            raise SystemExit("--conformers-only needs --conformer-cache")
        data = pd.read_csv(args.dataset, low_memory=False, usecols=["canonical_chromophore_smiles"])
        store = conformers(sorted(data["canonical_chromophore_smiles"].dropna().unique()), args.conformer_cache,
                           remove_hs, args.conformer_workers)
        print(f"conformer cache {args.conformer_cache}: {len(store)} dyes, "
              f"{sum(v is None for v in store.values())} failed", flush=True)
        return 0
    if args.split_assignments is None or args.out_dir is None or args.model_out_dir is None:
        raise SystemExit("--split-assignments, --out-dir and --model-out-dir are required for training")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "predictions").mkdir(exist_ok=True)
    args.model_out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    rows, solvent_cols = load_rows(args)
    cache = args.conformer_cache or args.out_dir / f"conformers_{'noh' if remove_hs else 'allh'}.pkl"
    coords = conformers(sorted(rows["canonical_chromophore_smiles"].unique()), cache, remove_hs, args.conformer_workers)
    failed = rows["canonical_chromophore_smiles"].map(lambda s: coords.get(s) is None)
    excluded = rows[failed]
    rows = rows[~failed].reset_index(drop=True)
    print(f"rows {len(rows)} (excluded {len(excluded)} without a conformer); "
          f"{rows['split'].value_counts().to_dict()}", flush=True)

    train_mask = (rows["split"] == "base_train").to_numpy()
    # Solvent features: impute with the training median, then standardize on training rows.
    sol = rows[solvent_cols].to_numpy(dtype=np.float64)
    med = np.nanmedian(sol[train_mask], axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    sol = np.where(np.isnan(sol), med, sol)
    s_mean, s_std = sol[train_mask].mean(axis=0), sol[train_mask].std(axis=0)
    s_std = np.where(s_std < 1e-8, 1.0, s_std)
    sol = ((sol - s_mean) / s_std).astype(np.float32)
    # Targets: standardize on training rows; NaN = missing label (masked in the loss).
    y = rows[TARGETS].to_numpy(dtype=np.float64)
    t_mean, t_std = np.nanmean(y[train_mask], axis=0), np.nanstd(y[train_mask], axis=0)
    y_norm = ((y - t_mean) / t_std).astype(np.float32)

    model = build_model(args.data_type, remove_hs, sol.shape[1], len(TARGETS)).to(device)
    dictionary = model.unimol.dictionary
    pad_idx = model.unimol.padding_idx

    def loader(mask: np.ndarray, shuffle: bool) -> DataLoader:
        from unimol_tools.utils import pad_1d_tokens, pad_2d, pad_coords

        idx = np.flatnonzero(mask)
        ds = RowDataset(rows.iloc[idx], coords, sol[idx], y_norm[idx], dictionary, args.max_atoms, remove_hs, args.data_type)

        def collate(samples):  # same padding as UniMolModel.batch_collate_fn, without touching the model
            feats = [s[0] for s in samples]
            batch = {
                "src_tokens": pad_1d_tokens([torch.tensor(f["src_tokens"]).long() for f in feats], pad_idx=pad_idx),
                "src_distance": pad_2d([torch.tensor(f["src_distance"]).float() for f in feats], pad_idx=0.0),
                "src_coord": pad_coords([torch.tensor(f["src_coord"]).float() for f in feats], pad_idx=0.0),
                "src_edge_type": pad_2d([torch.tensor(f["src_edge_type"]).long() for f in feats], pad_idx=pad_idx),
            }
            return batch, torch.tensor(np.stack([s[1] for s in samples])), torch.tensor(np.stack([s[2] for s in samples]))

        g = torch.Generator()
        g.manual_seed(args.seed)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate,
                          num_workers=args.num_workers, generator=g, persistent_workers=args.num_workers > 0)

    masks = {name: (rows["split"] == name).to_numpy() for name in ["base_train", "model_selection", "final_test"]}
    train_dl, val_dl, test_dl = loader(masks["base_train"], True), loader(masks["model_selection"], False), loader(masks["final_test"], False)

    head_params = list(model.head.parameters())
    optimizer = torch.optim.AdamW([
        {"params": model.unimol.parameters(), "lr": args.lr},
        {"params": head_params, "lr": args.head_lr},
    ], weight_decay=1e-4)
    total_steps = max(1, args.epochs * len(train_dl))
    warmup = max(1, int(args.warmup_frac * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / warmup) * max(0.0, (total_steps - step) / max(1, total_steps - warmup)))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def to_device(batch):
        return {k: v.to(device, non_blocking=True) for k, v in batch.items()}

    def predict(dl: DataLoader) -> np.ndarray:
        model.eval()
        out = []
        with torch.no_grad(), torch.autocast(device.type, enabled=use_amp):
            for batch, s, _ in dl:
                out.append(model(to_device(batch), s.to(device)).float().cpu().numpy())
        return np.concatenate(out) * t_std + t_mean

    def per_target_mae(pred: np.ndarray, mask: np.ndarray) -> np.ndarray:
        truth = y[mask]
        return np.array([np.nanmean(np.abs(pred[:, j] - truth[:, j])) if np.isfinite(truth[:, j]).any() else np.nan
                         for j in range(len(TARGETS))])

    best_score, best_epoch, best_state, bad, log = np.inf, -1, None, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for batch, s, target in train_dl:
            target = target.to(device)
            valid = torch.isfinite(target)
            with torch.autocast(device.type, enabled=use_amp):
                pred = model(to_device(batch), s.to(device)).float()
            loss = ((pred - torch.nan_to_num(target)) ** 2 * valid).sum() / valid.sum().clamp(min=1)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
        val_mae = per_target_mae(predict(val_dl), masks["model_selection"])
        score = float(np.nanmean(val_mae / t_std))  # targets weighted equally (MAE in training-SD units)
        log.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_score": score,
                    **{f"val_mae_{t}": m for t, m in zip(TARGETS, val_mae)}, "seconds": time.time() - t0})
        print(f"epoch {epoch}: loss {log[-1]['train_loss']:.4f} val_score {score:.4f} "
              f"val_mae {np.round(val_mae, 3).tolist()} ({log[-1]['seconds']:.0f}s)", flush=True)
        if score < best_score:
            best_score, best_epoch, bad = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: no improvement for {args.patience} epochs", flush=True)
                break
    pd.DataFrame(log).to_csv(args.out_dir / "training_log.csv", index=False)

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "data_type": args.data_type, "remove_hs": remove_hs,
                "solvent_columns": solvent_cols, "solvent_median": med, "solvent_mean": s_mean, "solvent_std": s_std,
                "target_names": TARGETS, "target_mean": t_mean, "target_std": t_std, "best_epoch": best_epoch},
               args.model_out_dir / "model.pt")

    best_val = log[best_epoch - 1]
    test_pred = predict(test_dl)
    test_rows = rows[masks["final_test"]]
    candidate = f"unimol_{args.data_type}"
    metric_rows, selection_rows = [], []
    for j, target in enumerate(TARGETS):
        keep = np.isfinite(y[masks["final_test"], j])
        truth, pred = y[masks["final_test"], j][keep], test_pred[keep, j]
        pred_path = args.out_dir / "predictions" / f"{target}__{POOLING}__{FEATURE_SET}.csv"
        out = test_rows.loc[keep, ["row_id", "canonical_chromophore_smiles", "canonical_solvent_smiles", "split"]].copy()
        out["target"], out["y_true"], out["y_pred"] = target, truth, pred
        out["residual"] = out["y_true"] - out["y_pred"]
        out.to_csv(pred_path, index=False)
        err = pred - truth
        ss_tot = float(np.sum((truth - truth.mean()) ** 2))
        metric_rows.append({
            "target": target, "pooling_method": POOLING, "feature_set": FEATURE_SET,
            "comparison_cohort": "full_primary", "model": candidate, "split": "final_test",
            "count": int(len(truth)), "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "r2": float(1 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
            "median_absolute_error": float(np.median(np.abs(err))), "mean_signed_error_bias": float(np.mean(err)),
            "prediction_path": str(pred_path),
        })
        selection_rows.append({"target": target, "pooling_method": POOLING, "feature_set": FEATURE_SET,
                               "comparison_cohort": "full_primary", "candidate": candidate,
                               "validation_mae": best_val[f"val_mae_{target}"]})
    pd.DataFrame(metric_rows).to_csv(args.out_dir / "metrics.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(args.out_dir / "selection_results.csv", index=False)
    excluded[["row_id", "canonical_chromophore_smiles"]].assign(exclusion_reason="conformer_failed").to_csv(
        args.out_dir / "excluded_rows.csv", index=False)

    import unimol_tools
    manifest = {
        "script": "scripts/train_unimol_finetune.py", "args": {k: str(v) for k, v in vars(args).items()},
        "unimol_tools_version": getattr(unimol_tools, "__version__", None), "torch_version": torch.__version__,
        "device": str(device), "amp": use_amp, "remove_hs": remove_hs, "best_epoch": best_epoch,
        "epochs_run": len(log), "best_val_score": best_score, "rows": int(len(rows)),
        "excluded_rows": int(len(excluded)), "split_counts": rows["split"].value_counts().to_dict(),
        "n_solvent_features": int(sol.shape[1]), "minutes": (time.time() - t_start) / 60,
    }
    (args.out_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(pd.DataFrame(metric_rows)[["target", "count", "mae", "rmse", "r2"]].round(4).to_string(index=False))
    print(f"best epoch {best_epoch}; wrote {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
