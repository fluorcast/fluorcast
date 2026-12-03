"""Where does a feature set beat or lose to Morgan? Error breakdown by dye group.

Uses the same downstream runs (one per seed) and the same pooling choice (by
validation MAE) as ``scripts/summarize_conforformer_results.py``, then splits the
test dyes into groups and repeats the paired comparison with Morgan inside each
group:

dye_class    FluoDB class tag of the chromophore (BODIPY, Coumarin, ...);
             "Untagged" for dyes from sources without tags.
size         heavy-atom count of the chromophore.
flexibility  rotatable-bond count of the chromophore.
novelty      highest Tanimoto similarity (Morgan r=2, 2048 bits) of the test dye to
             any training dye of the same seed. Low = unlike anything trained on.
solvent      the most common test solvents; the rest are "Other".

Outputs (``--out-dir``):

errors_by_group.csv
    One row per target, grouping, group and feature set: test rows, MAE of the
    feature set and of Morgan, difference with 95% CI (paired bootstrap; dyes
    resampled within each seed, seed means averaged), verdict.
errors_by_<grouping>.png
    Dot + 95% CI of MAE(feature set) - MAE(Morgan) per group and target.
mae_by_similarity.csv / .png
    MAE of every feature set (Morgan included) per finer similarity bin: shows
    where fingerprints stop winning as test dyes become unlike the training set.

Example:

    python scripts/analyze_feature_set_errors.py \
        --runs outputs/conforformer/downstream/full_<id>_seed0 ..._seed1 ..._seed2 \
        --out-dir outputs/conforformer/errors_molecule_3seeds

Needs RDKit. ``--extra-runs`` adds other models on the same split (e.g. fine-tuned
Uni-Mol), as in the summary script.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import Descriptors, rdFingerprintGenerator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.plot_model_comparison_heatmaps import SURFACE, TEXT_PRIMARY, TEXT_SECONDARY  # noqa: E402
from scripts.summarize_conforformer_results import (  # noqa: E402
    FEATURE_COLORS,
    FEATURE_LABELS,
    TARGETS,
    feature_set_table,
    load,
    present_feature_sets,
)

RDLogger.DisableLog("rdApp.*")

GROUPINGS = {
    "dye_class": "Dye class (FluoDB tag)",
    "size": "Chromophore size (heavy atoms)",
    "flexibility": "Chromophore flexibility (rotatable bonds)",
    "novelty": "Similarity to nearest training dye (Tanimoto)",
    "solvent": "Solvent",
}
SIZE_BINS = ([0, 20, 30, 45, 70, np.inf], ["≤20", "21–30", "31–45", "46–70", ">70"])
FLEX_BINS = ([-1, 2, 5, 10, np.inf], ["0–2", "3–5", "6–10", ">10"])
NOVELTY_BINS = ([-0.01, 0.4, 0.6, 0.8, 1.01], ["<0.4", "0.4–0.6", "0.6–0.8", "≥0.8"])
MIN_GROUP_ROWS = 100  # pooled over seeds; smaller groups are listed in the CSV but not plotted
TOP_SOLVENTS = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Downstream output folders, one per seed.")
    parser.add_argument("--extra-runs", type=Path, nargs="*", default=[],
                        help="Extra model folders on the same split, one per seed in --runs order.")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/fluodb_lite/combined_deduplicated.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/conforformer/errors"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    return parser.parse_args()


def dye_classes(dataset: Path) -> dict[str, str]:
    """Most common FluoDB tag per canonical chromophore (a dye can appear in several rows)."""
    d = pd.read_csv(dataset, usecols=["canonical_chromophore_smiles", "fluodb_tag_name"], low_memory=False).dropna()
    return d.groupby("canonical_chromophore_smiles")["fluodb_tag_name"].agg(lambda s: s.mode().iat[0]).to_dict()


_FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def molecule_info(smiles: list[str]) -> pd.DataFrame:
    rows = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        rows.append({
            "smiles": smi,
            "heavy_atoms": mol.GetNumHeavyAtoms() if mol else np.nan,
            "rotatable_bonds": Descriptors.NumRotatableBonds(mol) if mol else np.nan,
            "fp": _FPGEN.GetFingerprint(mol) if mol else None,
        })
    return pd.DataFrame(rows).set_index("smiles")


def nearest_train_similarity(run: Path, info: pd.DataFrame) -> dict[str, float]:
    """Max Tanimoto of every test dye to the training dyes of this seed."""
    split = pd.read_csv(run / "split_assignments.csv", usecols=["canonical_chromophore_smiles", "split"])
    train = [info.at[s, "fp"] for s in split.loc[split["split"] == "base_train", "canonical_chromophore_smiles"].unique()
             if s in info.index and info.at[s, "fp"] is not None]
    test = split.loc[split["split"] == "final_test", "canonical_chromophore_smiles"].unique()
    out = {}
    for smi in test:
        fp = info.at[smi, "fp"] if smi in info.index else None
        out[smi] = max(DataStructs.BulkTanimotoSimilarity(fp, train)) if fp is not None and train else np.nan
    return out


def per_dye_errors(per_run: pd.DataFrame) -> pd.DataFrame:
    """Long table: run, target, feature_set, row_id, smiles, solvent, abs_error (test rows only)."""
    parts = []
    for _, r in per_run.iterrows():
        path = Path(r["prediction_file"])
        if not path.exists():
            continue
        p = pd.read_csv(path)
        p = p[p["split"] == "final_test"]
        parts.append(pd.DataFrame({
            "run": r["run"], "target": r["target"], "feature_set": r["feature_set"], "row_id": p["row_id"],
            "smiles": p["canonical_chromophore_smiles"], "solvent": p["canonical_solvent_smiles"].fillna("(none)"),
            "abs_error": (p["y_true"] - p["y_pred"]).abs(),
        }))
    return pd.concat(parts, ignore_index=True)


def add_groups(errors: pd.DataFrame, info: pd.DataFrame, classes: dict[str, str],
               novelty: dict[int, dict[str, float]]) -> pd.DataFrame:
    e = errors.copy()
    e["dye_class"] = e["smiles"].map(classes).fillna("Untagged")
    e["size"] = pd.cut(e["smiles"].map(info["heavy_atoms"]), bins=SIZE_BINS[0], labels=SIZE_BINS[1]).astype(str)
    e["flexibility"] = pd.cut(e["smiles"].map(info["rotatable_bonds"]), bins=FLEX_BINS[0], labels=FLEX_BINS[1]).astype(str)
    sim = pd.Series([novelty[r].get(s, np.nan) for r, s in zip(e["run"], e["smiles"])], index=e.index)
    e["novelty"] = pd.cut(sim, bins=NOVELTY_BINS[0], labels=NOVELTY_BINS[1]).astype(str)
    e["nearest_train_similarity"] = sim
    top = e.drop_duplicates(["run", "row_id"])["solvent"].value_counts().head(TOP_SOLVENTS).index
    e["solvent_group"] = e["solvent"].where(e["solvent"].isin(top), "Other")
    return e


def group_table(e: pd.DataFrame, feature_sets: list[str], n_boot: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = e[e["feature_set"] == "morgan_solvent"].set_index(["run", "target", "row_id"])["abs_error"]
    rows = []
    for grouping in GROUPINGS:
        col = "solvent_group" if grouping == "solvent" else grouping
        for fs in feature_sets:
            if fs == "morgan_solvent":
                continue
            other = e[e["feature_set"] == fs].set_index(["run", "target", "row_id"])
            joined = other.join(base.rename("morgan_error"), how="inner")
            for (target, group), g in joined.groupby([joined.index.get_level_values("target"), col]):
                diff_by_run = [d["abs_error"].to_numpy() - d["morgan_error"].to_numpy()
                               for _, d in g.groupby(level="run")]
                point = float(np.mean([d.mean() for d in diff_by_run]))
                draws = np.mean([d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
                                 for d in diff_by_run], axis=0)
                lo, hi = float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))
                rows.append({
                    "target": target, "grouping": grouping, "group": group, "feature_set": fs,
                    "n_test_rows": len(g), "n_dyes": g["smiles"].nunique(),
                    "mae": g["abs_error"].mean(), "mae_morgan": g["morgan_error"].mean(),
                    "mae_minus_morgan": point, "ci95_low": lo, "ci95_high": hi,
                    "verdict": "better than Morgan" if hi < 0 else "worse than Morgan" if lo > 0 else "no clear difference",
                })
    return pd.DataFrame(rows)


def group_order(grouping: str, groups: list[str]) -> list[str]:
    fixed = {"size": SIZE_BINS[1], "flexibility": FLEX_BINS[1], "novelty": NOVELTY_BINS[1]}.get(grouping)
    if fixed:
        return [g for g in fixed if g in groups]
    last = [g for g in ("Other", "Untagged") if g in groups]
    return sorted(g for g in groups if g not in last) + last


def plot_grouping(table: pd.DataFrame, grouping: str, feature_sets: list[str], out: Path) -> None:
    sub = table[(table["grouping"] == grouping) & (table["n_test_rows"] >= MIN_GROUP_ROWS)]
    if sub.empty:
        return
    shown = [fs for fs in feature_sets if fs != "morgan_solvent" and fs in set(sub["feature_set"])]
    groups = group_order(grouping, list(sub["group"].unique()))
    offsets = np.linspace(-0.18, 0.18, len(shown)) if len(shown) > 1 else [0.0]
    targets = [t for t in TARGETS if t[0] in set(sub["target"])]
    fig, axes = plt.subplots(1, len(targets), figsize=(3.2 * len(targets) + 1.6, 0.42 * len(groups) + 1.6),
                             facecolor=SURFACE, squeeze=False)
    for ax, (target, label, _) in zip(axes[0], targets):
        t = sub[sub["target"] == target]
        ax.axvline(0, color=TEXT_SECONDARY, linewidth=1)
        for fs, off in zip(shown, offsets):
            f = t[t["feature_set"] == fs].set_index("group")
            for i, g in enumerate(groups):
                if g not in f.index:
                    continue
                r = f.loc[g]
                ax.plot([r["ci95_low"], r["ci95_high"]], [i + off] * 2, color=FEATURE_COLORS[fs], linewidth=2,
                        solid_capstyle="round")
                ax.scatter([r["mae_minus_morgan"]], [i + off], s=36, color=FEATURE_COLORS[fs], edgecolor=SURFACE,
                           linewidth=1.5, zorder=3)
        counts = t.drop_duplicates("group").set_index("group")["n_test_rows"]
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels([f"{g}  (n={int(counts.get(g, 0)):,})" for g in groups] if ax is axes[0][0]
                           else [""] * len(groups), fontsize=9, color=TEXT_PRIMARY)
        ax.set_ylim(len(groups) - 0.5, -0.5)
        ax.set_title(label, loc="left", fontsize=11, color=TEXT_PRIMARY)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.tick_params(axis="x", labelsize=9, colors=TEXT_SECONDARY, length=0)
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x", color="#e6e6e6")
        ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], color=FEATURE_COLORS[fs], marker="o", linewidth=2, label=FEATURE_LABELS[fs])
               for fs in shown]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=9, ncol=len(shown))
    fig.suptitle(f"{GROUPINGS[grouping]}: MAE difference vs Morgan, 95% CI — left of 0 = better than Morgan",
                 x=0.01, ha="left", fontsize=12, color=TEXT_PRIMARY)
    fig.text(0.01, 0.01, f"n = test rows pooled over seeds; groups with < {MIN_GROUP_ROWS} rows omitted (see CSV).",
             fontsize=8, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


CURVE_BINS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
MORGAN_COLOR = "#5f6368"  # neutral reference line; the categorical slots stay with the compared feature sets


def similarity_curve(e: pd.DataFrame, feature_sets: list[str]) -> pd.DataFrame:
    """MAE of every feature set per similarity-to-training bin (pooled over seeds)."""
    e = e.assign(bin=pd.cut(e["nearest_train_similarity"], bins=CURVE_BINS))
    out = (e.groupby(["target", "bin", "feature_set"], observed=True)["abs_error"].agg(["mean", "size"])
           .reset_index().rename(columns={"mean": "mae", "size": "n_test_rows"}))
    out["bin_mid"] = [iv.mid if iv.right <= 1 else 0.95 for iv in out["bin"]]
    out["bin"] = [f"{iv.left:.1f}–{min(iv.right, 1.0):.1f}" for iv in out["bin"]]
    return out[out["feature_set"].isin(feature_sets)]


def plot_similarity_curve(curve: pd.DataFrame, feature_sets: list[str], out: Path) -> None:
    targets = [t for t in TARGETS if t[0] in set(curve["target"])]
    fig, axes = plt.subplots(1, len(targets), figsize=(3.4 * len(targets) + 0.4, 3.4), facecolor=SURFACE,
                             squeeze=False)
    for ax, (target, label, _) in zip(axes[0], targets):
        t = curve[curve["target"] == target]
        for fs in feature_sets:
            f = t[t["feature_set"] == fs].sort_values("bin_mid")
            color = MORGAN_COLOR if fs == "morgan_solvent" else FEATURE_COLORS[fs]
            ax.plot(f["bin_mid"], f["mae"], color=color, linewidth=2, linestyle="--" if fs == "morgan_solvent" else "-",
                    marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5, label=FEATURE_LABELS[fs])
        ax.set_title(label, loc="left", fontsize=11, color=TEXT_PRIMARY)
        ax.set_xlabel("similarity to nearest training dye", fontsize=9, color=TEXT_SECONDARY)
        if ax is axes[0][0]:
            ax.set_ylabel("test MAE", fontsize=9, color=TEXT_SECONDARY)
        ax.set_xlim(0.1, 1.0)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.tick_params(labelsize=9, colors=TEXT_SECONDARY, length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6")
        ax.set_axisbelow(True)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9, ncol=len(labels))
    fig.suptitle("Test error vs how similar the dye is to the training set (Tanimoto, Morgan r=2)",
                 x=0.01, ha="left", fontsize=12, color=TEXT_PRIMARY)
    n = curve[(curve["target"] == targets[0][0]) & (curve["feature_set"] == "morgan_solvent")].sort_values("bin_mid")
    fig.text(0.01, 0.01, f"{targets[0][1]} test rows per bin (pooled over seeds): "
             + ", ".join(f"{b} n={k:,}" for b, k in zip(n["bin"], n["n_test_rows"])), fontsize=7.5,
             color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 0.88))
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics, selection = load(args.runs, args.extra_runs)
    per_run = feature_set_table(metrics, selection)
    feature_sets = present_feature_sets(per_run)
    errors = per_dye_errors(per_run)

    all_smiles = set(errors["smiles"])
    for run in args.runs:
        all_smiles |= set(pd.read_csv(run / "split_assignments.csv", usecols=["canonical_chromophore_smiles"])
                          ["canonical_chromophore_smiles"])
    print(f"computing descriptors for {len(all_smiles):,} dyes ...", flush=True)
    info = molecule_info(sorted(all_smiles))
    novelty = {}
    for i, run in enumerate(args.runs):
        print(f"nearest-training-dye similarity, seed folder {run.name} ...", flush=True)
        novelty[i] = nearest_train_similarity(run, info)

    e = add_groups(errors, info, dye_classes(args.dataset), novelty)
    table = group_table(e, feature_sets, args.bootstrap)
    table.to_csv(args.out_dir / "errors_by_group.csv", index=False)
    for grouping in GROUPINGS:
        plot_grouping(table, grouping, feature_sets, args.out_dir / f"errors_by_{grouping}.png")
    curve = similarity_curve(e, feature_sets)
    curve.to_csv(args.out_dir / "mae_by_similarity.csv", index=False)
    plot_similarity_curve(curve, feature_sets, args.out_dir / "mae_by_similarity.png")

    pd.set_option("display.width", 200)
    show = table[(table["target"] == "absorption_nm") & (table["n_test_rows"] >= MIN_GROUP_ROWS)]
    print(show[["grouping", "group", "feature_set", "n_test_rows", "mae_morgan", "mae", "mae_minus_morgan",
                "ci95_low", "ci95_high"]].round(2).to_string(index=False))
    wins = table[(table["verdict"] == "better than Morgan") & (table["n_test_rows"] >= MIN_GROUP_ROWS)]
    print(f"\ngroups where a feature set beats Morgan (CI < 0, n ≥ {MIN_GROUP_ROWS}): {len(wins)}")
    if len(wins):
        print(wins[["target", "grouping", "group", "feature_set", "n_test_rows", "mae_minus_morgan", "ci95_low",
                    "ci95_high"]].round(3).to_string(index=False))
    print(f"\nWrote {args.out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
