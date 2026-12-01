"""Compare ConforFormer, Morgan and combined features from downstream training runs.

Reads one or more downstream output folders (one per seed) written by
``scripts/train_conforformer_downstream.py`` and writes:

feature_set_comparison.csv / .md / .png
    Per target, the test MAE of each feature set (ConforFormer, Morgan, both).
    For ConforFormer feature sets the pooling method is chosen per seed by the
    lowest validation MAE, never by the test set. Mean ± SD over seeds; "≈" marks
    a feature set tied with the best one (the best did not win on every seed).

model_by_features_validation.png
    Validation MAE of every candidate model for every feature set / pooling
    (mean over seeds), one panel per target.

Example (seed folders from the Nibi run):

    python scripts/summarize_conforformer_results.py \
        --runs outputs/conforformer/downstream/full_<id>_seed0 \
               outputs/conforformer/downstream/full_<id>_seed1 \
               outputs/conforformer/downstream/full_<id>_seed2 \
        --out-dir outputs/plots/conforformer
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.plot_model_comparison_heatmaps import (  # noqa: E402
    MODEL_LABELS,
    SURFACE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    add_colorbar,
    draw_heatmap,
    ordered_models,
)

TARGETS = [  # (target, label, mean±sd format)
    ("absorption_nm", "Absorption (nm)", "{:.1f}±{:.1f}"),
    ("emission_nm", "Emission (nm)", "{:.1f}±{:.1f}"),
    ("stokes_shift_nm", "Stokes shift (nm)", "{:.1f}±{:.1f}"),
    ("quantum_yield", "Quantum yield", "{:.3f}±{:.3f}"),
]
FEATURE_SETS = ["morgan_solvent", "conforformer_solvent", "conforformer_morgan_solvent"]
FEATURE_LABELS = {
    "morgan_solvent": "Morgan",
    "conforformer_solvent": "ConforFormer",
    "conforformer_morgan_solvent": "ConforFormer + Morgan",
}
POOLING_LABELS = {"mean": "mean", "lowest_energy": "lowest-E", "boltzmann_298k": "Boltzmann", "not_applicable": "—"}
LABELS = {**MODEL_LABELS, "ridge_alpha_0.1": "Ridge α0.1", "ridge_alpha_1": "Ridge α1", "ridge_alpha_10": "Ridge α10"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Downstream output folders, one per seed.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/plots/conforformer"))
    parser.add_argument("--vmax", type=float, default=50.0, help="Cap for the '%% worse than best' colour scale.")
    return parser.parse_args()


def load(runs: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics, selection = [], []
    for seed_index, run in enumerate(runs):
        m = pd.read_csv(run / "metrics.csv")
        m = m[(m["split"] == "final_test") & (m["model"] != "absorption_emission_derived")]
        metrics.append(m.assign(run=seed_index))
        selection.append(pd.read_csv(run / "selection_results.csv").assign(run=seed_index))
    return pd.concat(metrics, ignore_index=True), pd.concat(selection, ignore_index=True)


def feature_set_table(metrics: pd.DataFrame, selection: pd.DataFrame) -> pd.DataFrame:
    """One row per (run, target, feature set): pooling picked by validation MAE, then its test MAE."""
    val = (selection.groupby(["run", "target", "feature_set", "pooling_method"])["validation_mae"].min()
           .rename("validation_mae").reset_index())
    picked = val.loc[val.groupby(["run", "target", "feature_set"])["validation_mae"].idxmin()]
    return picked.merge(metrics[["run", "target", "feature_set", "pooling_method", "model", "count", "mae"]],
                        on=["run", "target", "feature_set", "pooling_method"], how="left")


def summarize(per_run: pd.DataFrame) -> tuple[pd.DataFrame, list[list[str]], list[int], set[tuple[int, int]], np.ndarray]:
    rows, cell_text, best_cols, ties, pct = [], [], [], set(), []
    for target, label, fmt in TARGETS:
        sub = per_run[per_run["target"] == target]
        if sub.empty:
            continue
        wide = sub.pivot(index="run", columns="feature_set", values="mae").reindex(columns=FEATURE_SETS)
        mean, sd = wide.mean(), wide.std()
        best = int(np.nanargmin(mean.to_numpy()))
        r = len(cell_text)
        for c, fs in enumerate(FEATURE_SETS):
            if c != best and not (wide[FEATURE_SETS[best]] < wide[fs]).all():
                ties.add((r, c))
        cell_text.append([fmt.format(mu, s) if not np.isnan(s) else fmt.split("±")[0].format(mu)
                          for mu, s in zip(mean, sd)])
        best_cols.append(best)
        pct.append(((mean - mean.iloc[best]) / mean.iloc[best] * 100).to_numpy())
        for c, fs in enumerate(FEATURE_SETS):
            picks = sub[sub["feature_set"] == fs]
            rows.append({
                "target": target,
                "feature_set": fs,
                "n_seeds": int(wide[fs].notna().sum()),
                "test_mae_mean": mean[fs],
                "test_mae_sd": sd[fs],
                "delta_vs_morgan": mean[fs] - mean["morgan_solvent"],
                "pct_vs_morgan": (mean[fs] / mean["morgan_solvent"] - 1) * 100,
                "best": c == best,
                "tied_with_best": (r, c) in ties,
                "pooling_picked": ",".join(sorted(picks["pooling_method"].unique())),
                "model_picked": ",".join(sorted(picks["model"].astype(str).unique())),
                "test_rows": int(picks["count"].max()) if picks["count"].notna().any() else 0,
            })
    return pd.DataFrame(rows), cell_text, best_cols, ties, np.vstack(pct)


def plot_feature_sets(cell_text, best_cols, ties, pct, labels, n_seeds, vmax, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(2.6 + 2.3 * len(FEATURE_SETS) + 1.0, 0.62 * len(cell_text) + 2.6), facecolor=SURFACE)
    draw_heatmap(ax, pct, cell_text, labels, [FEATURE_LABELS[f] for f in FEATURE_SETS], best_cols, vmax, tie_cells=ties)
    add_colorbar(fig, ax, vmax, f"% worse than the best feature set in that row (capped at {vmax:.0f}%)", "%.0f%%")
    fig.suptitle("Test MAE by feature set — ★ best, ≈ tied with it", x=0.01, ha="left", fontsize=12.5, color=TEXT_PRIMARY)
    note = (f"Mean ± SD over {n_seeds} seeds. ConforFormer pooling picked per seed by validation MAE. "
            f"≈ = the best did not win on all {n_seeds} seeds.") if n_seeds > 1 else \
        "Single seed: no spread and no tie test — run more seeds before drawing conclusions."
    fig.text(0.01, 0.005, note, fontsize=9, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_validation(selection: pd.DataFrame, vmax: float, out: Path) -> None:
    targets = [t for t in TARGETS if t[0] in set(selection["target"])]
    models = ordered_models(selection["candidate"].unique().tolist())
    fig, axes = plt.subplots(len(targets), 1, figsize=(3.4 + 1.25 * len(models), 3.1 * len(targets) + 1.0),
                             facecolor=SURFACE, squeeze=False)
    for ax, (target, label, fmt) in zip(axes[:, 0], targets):
        sub = selection[selection["target"] == target]
        grid = sub.groupby(["feature_set", "pooling_method", "candidate"])["validation_mae"].mean().unstack("candidate")
        order = [(fs, p) for fs in FEATURE_SETS for p in ["not_applicable", "mean", "lowest_energy", "boltzmann_298k"]
                 if (fs, p) in grid.index]
        grid = grid.reindex(index=order, columns=models)
        best = grid.min(axis=1)
        pct = grid.sub(best, axis=0).div(best, axis=0).to_numpy() * 100
        cell_fmt = fmt.split("±")[0]
        text = [[cell_fmt.format(v) for v in row] for row in grid.to_numpy()]
        row_labels = [f"{FEATURE_LABELS[fs]} · {POOLING_LABELS[p]}" for fs, p in order]
        draw_heatmap(ax, pct, text, row_labels, [LABELS.get(m, m) for m in models],
                     [int(np.nanargmin(r)) for r in grid.to_numpy()], vmax)
        ax.set_title(label, loc="left", fontsize=11.5, color=TEXT_PRIMARY, pad=24)
    fig.suptitle("Validation MAE of every model for every feature set — ★ best model per row (colour: % worse, "
                 f"capped at {vmax:.0f}%)", x=0.01, ha="left", fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=170, facecolor=SURFACE)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics, selection = load(args.runs)
    per_run = feature_set_table(metrics, selection)
    table, cell_text, best_cols, ties, pct = summarize(per_run)
    labels = [label for target, label, _ in TARGETS if target in set(per_run["target"])]
    n_seeds = len(args.runs)

    table.to_csv(args.out_dir / "feature_set_comparison.csv", index=False)
    shown = table.assign(feature_set=table["feature_set"].map(FEATURE_LABELS)).round(4)
    try:
        md = shown.to_markdown(index=False)
    except ImportError:  # 'tabulate' is optional
        md = "```\n" + shown.to_string(index=False) + "\n```"
    (args.out_dir / "feature_set_comparison.md").write_text(
        f"# ConforFormer vs Morgan feature sets ({n_seeds} seed(s))\n\n{md}\n", encoding="utf-8")
    plot_feature_sets(cell_text, best_cols, ties, pct, labels, n_seeds, args.vmax,
                      args.out_dir / "feature_set_comparison.png")
    plot_validation(selection, args.vmax, args.out_dir / "model_by_features_validation.png")

    print(shown[["target", "feature_set", "test_mae_mean", "test_mae_sd", "pct_vs_morgan", "best",
                 "tied_with_best", "pooling_picked", "model_picked"]].to_string(index=False))
    print(f"\nWrote results to {args.out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
