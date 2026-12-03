"""Predict the case-study dyes with fine-tuned Uni-Mol models and compare with measured values.

Loads every trained model given with ``--runs`` (folders written by
``scripts/train_unimol_finetune.py``; the weights are read from
``models/unimol/<run name>/model.pt``), builds the dye conformer with the same
generator and seed as in training, scales the solvent descriptors exactly as in
training, and predicts absorption, emission, quantum yield and Stokes shift.
Runs of the same kind that differ only in seed (``..._seed0_molecule``,
``..._seed1_molecule``, ...) are averaged into one ensemble prediction.

Also checks whether each dye (or a near-copy) was in that run's training data,
because a dye the model was trained on is not a fair test.

Outputs (``--out-dir``):

per_model_predictions.csv   one row per dye x model run
ensemble_predictions.csv    one row per dye x model group: mean and SD over seeds,
                            measured values, signed error (predicted - measured)
training_overlap.csv        per dye x run: in training? in the dataset at all?
                            nearest training-dye similarity (Tanimoto, Morgan r=2)
report.md                   the tables in readable form

Example (Nibi, CPU is enough for a handful of dyes):

    python scripts/predict_unimol_case.py \
        --runs outputs/unimol/full_20261201T020605Z_seed0_molecule \
               outputs/unimol/full_20261201T020605Z_seed1_molecule \
               outputs/unimol/full_20261201T020605Z_seed2_molecule \
        --out-dir outputs/case_studies/unimol
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))
from chemfluor.conforformer.downstream import load_solvent_descriptors, merge_solvent_descriptors  # noqa: E402
from scripts.train_unimol_finetune import _coords, build_model  # noqa: E402

REFERENCE_COLUMNS = {  # target -> column in the reference CSV
    "absorption_nm": "experimental_absorption_nm",
    "emission_nm": "experimental_emission_nm",
    "quantum_yield": "experimental_quantum_yield",
    "stokes_shift_nm": "experimental_stokes_nm",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=Path, nargs="+", required=True,
                   help="Uni-Mol output folders (outputs/unimol/<run>); weights from <model-root>/<run>/model.pt.")
    p.add_argument("--model-root", type=Path, default=Path("models/unimol"))
    p.add_argument("--molecules", type=Path, default=Path("inputs/case_studies/zhao_fluorophores.csv"),
                   help="CSV with name, smiles, solvent_smiles.")
    p.add_argument("--reference", type=Path, default=Path("inputs/case_studies/zhao_reference.csv"),
                   help="CSV with measured values (experimental_*); optional.")
    p.add_argument("--label-prefix", default="Dye",
                   help="Relabel molecules as <prefix>_1, <prefix>_2, ... (input order); '' keeps input names.")
    p.add_argument("--dataset", type=Path, default=Path("data/processed/fluodb_lite/combined_deduplicated.csv"))
    p.add_argument("--solvent-descriptors", type=Path, default=Path("data/solvent_descriptors_expanded_deep4chem.csv"))
    p.add_argument("--max-atoms", type=int, default=256)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/case_studies/unimol"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return p.parse_args()


def canonical(smiles: str) -> str | None:
    from rdkit import Chem
    mol = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(mol) if mol is not None else None


def group_name(run: str) -> str:
    """Run name without its seed: ..._seed2_molecule -> 'molecule-split / molecule weights'."""
    m = re.search(r"_(scaffold_)?seed\d+_(\w+)$", run)
    if not m:
        return run
    return f"{'scaffold' if m.group(1) else 'molecule'}-split / {m.group(2)} weights"


def solvent_features(molecules: pd.DataFrame, descriptor_path: Path, ckpt: dict) -> np.ndarray:
    """Same features and scaling as training: descriptors + missing flags, train median, train mean/SD."""
    rows = molecules[["canonical_solvent_smiles"]].copy()
    rows["solvent_original"] = pd.NA
    rows, cols = merge_solvent_descriptors(rows, load_solvent_descriptors(descriptor_path))
    values = rows[cols].apply(pd.to_numeric, errors="coerce")
    missing = values.isna().astype(np.float32)
    missing.columns = [f"{c}__missing" for c in cols]
    feats = pd.concat([values, missing], axis=1)
    absent = [c for c in ckpt["solvent_columns"] if c not in feats.columns]
    if absent:
        raise SystemExit(f"solvent columns missing compared with training: {absent[:5]} ...")
    sol = feats[ckpt["solvent_columns"]].to_numpy(dtype=np.float64)
    sol = np.where(np.isnan(sol), ckpt["solvent_median"], sol)
    return ((sol - ckpt["solvent_mean"]) / ckpt["solvent_std"]).astype(np.float32)


def predict_run(run: Path, args: argparse.Namespace, molecules: pd.DataFrame) -> pd.DataFrame:
    import torch
    from unimol_tools.data.conformer import coords2unimol
    from unimol_tools.utils import pad_1d_tokens, pad_2d, pad_coords

    ckpt_path = args.model_root / run.name / "model.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # our own checkpoint (numpy arrays inside)
    model = build_model(ckpt["data_type"], ckpt["remove_hs"], len(ckpt["solvent_columns"]), len(ckpt["target_names"]))
    model.load_state_dict(ckpt["state_dict"])
    model.to(args.device).eval()
    sol = solvent_features(molecules, args.solvent_descriptors, ckpt)
    pad_idx = model.unimol.padding_idx

    out = []
    for i, row in molecules.reset_index(drop=True).iterrows():
        np.random.seed(0)  # coords2unimol crops atoms at random only above --max-atoms; keep it reproducible
        _, conf = _coords((row["canonical_smiles"], 42, ckpt["remove_hs"]))  # same generator + seed as training
        record = {"name": row["name"], "run": run.name, "group": group_name(run.name),
                  "data_type": ckpt["data_type"], "best_epoch": ckpt.get("best_epoch")}
        if conf is None:
            out.append({**record, "status": "conformer_failed"})
            continue
        atoms, xyz = conf
        feat = coords2unimol(atoms, xyz, model.unimol.dictionary, args.max_atoms, remove_hs=ckpt["remove_hs"],
                             data_type=ckpt["data_type"])
        batch = {
            "src_tokens": pad_1d_tokens([torch.tensor(feat["src_tokens"]).long()], pad_idx=pad_idx),
            "src_distance": pad_2d([torch.tensor(feat["src_distance"]).float()], pad_idx=0.0),
            "src_coord": pad_coords([torch.tensor(feat["src_coord"]).float()], pad_idx=0.0),
            "src_edge_type": pad_2d([torch.tensor(feat["src_edge_type"]).long()], pad_idx=pad_idx),
        }
        with torch.no_grad():
            pred = model({k: v.to(args.device) for k, v in batch.items()},
                         torch.tensor(sol[i:i + 1]).to(args.device)).float().cpu().numpy()[0]
        pred = pred * ckpt["target_std"] + ckpt["target_mean"]
        record.update({f"pred_{t}": float(v) for t, v in zip(ckpt["target_names"], pred)})
        record["n_atoms_input"] = len(atoms)
        record["status"] = "ok"
        out.append(record)
    return pd.DataFrame(out)


def training_overlap(runs: list[Path], molecules: pd.DataFrame, dataset: Path) -> pd.DataFrame:
    """Was the dye (or a near-copy) in each run's training data?"""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = lambda s: gen.GetFingerprint(Chem.MolFromSmiles(s))  # noqa: E731
    all_dyes = set(pd.read_csv(dataset, usecols=["canonical_chromophore_smiles"])["canonical_chromophore_smiles"].dropna())
    rows = []
    for run in runs:
        manifest = json.loads((run / "training_manifest.json").read_text(encoding="utf-8"))
        split = pd.read_csv(manifest["args"]["split_assignments"])
        by_split = split.groupby("canonical_chromophore_smiles")["split"].first()
        train = split.loc[split["split"] == "base_train", "canonical_chromophore_smiles"].unique()
        train_fps = [fp(s) for s in train if Chem.MolFromSmiles(s) is not None]
        for _, m in molecules.iterrows():
            sims = DataStructs.BulkTanimotoSimilarity(fp(m["canonical_smiles"]), train_fps)
            j = int(np.argmax(sims))
            rows.append({"name": m["name"], "run": run.name, "in_dataset": m["canonical_smiles"] in all_dyes,
                         "split_in_this_run": by_split.get(m["canonical_smiles"], "not in dataset"),
                         "nearest_train_similarity": round(float(sims[j]), 3)})
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    molecules = pd.read_csv(args.molecules)
    reference = pd.read_csv(args.reference) if args.reference and args.reference.exists() else None
    if args.label_prefix:
        labels = {n: f"{args.label_prefix}_{i}" for i, n in enumerate(molecules["name"], start=1)}
        molecules["name"] = molecules["name"].map(labels)
        if reference is not None:
            reference["name"] = reference["name"].map(labels)
            reference = reference.dropna(subset=["name"])
    molecules["canonical_smiles"] = molecules["smiles"].map(canonical)
    molecules["canonical_solvent_smiles"] = molecules["solvent_smiles"].map(canonical)
    bad = molecules[molecules["canonical_smiles"].isna()]
    if len(bad):
        print(f"skipping unparsable SMILES: {bad['name'].tolist()}")
        molecules = molecules.dropna(subset=["canonical_smiles"]).reset_index(drop=True)

    runs = [r for r in args.runs if (args.model_root / r.name / "model.pt").exists()]
    for r in sorted(set(args.runs) - set(runs)):
        print(f"skipping {r.name}: no {args.model_root / r.name / 'model.pt'}")
    if not runs:
        raise SystemExit("no model.pt found for any --runs folder")

    per_model = pd.concat([predict_run(r, args, molecules) for r in runs], ignore_index=True)
    per_model.to_csv(args.out_dir / "per_model_predictions.csv", index=False)

    targets = [c.removeprefix("pred_") for c in per_model.columns if c.startswith("pred_")]
    ok = per_model[per_model["status"] == "ok"]
    ens = ok.groupby(["name", "group"])[[f"pred_{t}" for t in targets]].agg(["mean", "std", "count"])
    ens.columns = [f"{a}_{b}" for a, b in ens.columns]
    ens = ens.reset_index()
    ens["pred_stokes_from_abs_em"] = ens["pred_emission_nm_mean"] - ens["pred_absorption_nm_mean"]
    if reference is not None:
        ref = reference[["name", "solvent_name", *[c for c in REFERENCE_COLUMNS.values() if c in reference]]]
        ens = ens.merge(ref, on="name", how="left")
        for t, col in REFERENCE_COLUMNS.items():
            if col in ens and f"pred_{t}_mean" in ens:
                ens[f"error_{t}"] = ens[f"pred_{t}_mean"] - ens[col]
    ens.to_csv(args.out_dir / "ensemble_predictions.csv", index=False)

    overlap = training_overlap(runs, molecules, args.dataset)
    overlap.to_csv(args.out_dir / "training_overlap.csv", index=False)

    lines = ["# Case-study dyes: fine-tuned Uni-Mol predictions", "",
             f"Runs: {', '.join(r.name for r in runs)}", "",
             "Mean over seeds of each model group; error = predicted - measured.", ""]
    show = ["name", "group"] + [c for c in ens.columns if c.startswith("experimental_") or c.startswith("error_")
                                or (c.startswith("pred_") and c.endswith("_mean"))]
    lines += ["```", ens[show].round(3).to_string(index=False), "```", "", "## Training overlap", "", "```",
              overlap.groupby("name").agg(in_dataset=("in_dataset", "first"),
                                          splits=("split_in_this_run", lambda s: ", ".join(sorted(set(s)))),
                                          nearest_train_similarity_min=("nearest_train_similarity", "min"),
                                          nearest_train_similarity_max=("nearest_train_similarity", "max"))
              .reset_index().to_string(index=False), "```", "",
              "A dye whose split is `base_train` was seen in training for that run: not a fair test there."]
    (args.out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {args.out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
