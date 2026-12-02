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

paired_bootstrap_vs_morgan.csv / .png
    Is a feature set really better than Morgan? All feature sets in a run are
    tested on the same dyes, so the per-dye absolute errors are paired by row_id
    and resampled (bootstrap) to get a 95% confidence interval for
    MAE(feature set) - MAE(Morgan). Negative = better than Morgan. Given per seed
    and for all seeds together (each bootstrap draw resamples dyes within every
    seed and averages the seed means). Needs the run's ``predictions/`` folder.

Example (seed folders from the Nibi run):

    python scripts/summarize_conforformer_results.py \
        --runs outputs/conforformer/downstream/full_<id>_seed0 \
               outputs/conforformer/downstream/full_<id>_seed1 \
               outputs/conforformer/downstream/full_<id>_seed2 \
        --out-dir outputs/plots/conforformer

Other models trained on the same split (e.g. fine-tuned Uni-Mol from
``scripts/train_unimol_finetune.py``) are added as extra columns with
``--extra-runs <folder per seed, same order as --runs>``.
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
FEATURE_SETS = ["morgan_solvent", "conforformer_solvent", "conforformer_morgan_solvent", "unimol_finetuned_solvent"]
FEATURE_LABELS = {
    "morgan_solvent": "Morgan",
    "conforformer_solvent": "ConforFormer",
    "conforformer_morgan_solvent": "ConforFormer + Morgan",
    "unimol_finetuned_solvent": "Uni-Mol fine-tuned",
}
FEATURE_COLORS = {  # categorical slots 1-3, fixed per feature set
    "conforformer_solvent": "#257de0",
    "conforformer_morgan_solvent": "#f47230",
    "unimol_finetuned_solvent": "#00b894",
}
POOLING_LABELS = {"mean": "mean", "lowest_energy": "lowest-E", "boltzmann_298k": "Boltzmann", "not_applicable": "—"}
LABELS = {**MODEL_LABELS, "ridge_alpha_0.1": "Ridge α0.1", "ridge_alpha_1": "Ridge α1", "ridge_alpha_10": "Ridge α10",
          "unimol_molecule": "Uni-Mol", "unimol_oled": "Uni-Mol (OLED)"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Downstream output folders, one per seed.")
    parser.add_argument("--extra-runs", type=Path, nargs="*", default=[],
                        help="Optional extra model folders on the same split (e.g. scripts/train_unimol_finetune.py "
                             "outputs), one per seed in the same order as --runs; merged into each seed.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/plots/conforformer"))
    parser.add_argument("--vmax", type=float, default=50.0, help="Cap for the '%% worse than best' colour scale.")
    parser.add_argument("--bootstrap", type=int, default=2000, help="Bootstrap draws for the paired test (0 = skip).")
    return parser.parse_args()


def load(runs: list[Path], extra_runs: list[Path] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    extra_runs = extra_runs or []
    if extra_runs and len(extra_runs) != len(runs):
        raise SystemExit(f"--extra-runs needs one folder per seed ({len(runs)}), got {len(extra_runs)}")
    metrics, selection = [], []
    for seed_index, run in enumerate(runs):
        folders = [run] + ([extra_runs[seed_index]] if extra_runs else [])
        for folder in folders:
            m = pd.read_csv(folder / "metrics.csv")
            m = m[(m["split"] == "final_test") & (m["model"] != "absorption_emission_derived")]
            # Prediction files are found by name inside the run folder, so downloaded copies work too.
            m["prediction_file"] = [folder / "predictions" / f"{t}__{p}__{f}.csv"
                                    for t, p, f in zip(m["target"], m["pooling_method"], m["feature_set"])]
            metrics.append(m.assign(run=seed_index))
            selection.append(pd.read_csv(folder / "selection_results.csv").assign(run=seed_index))
    return pd.concat(metrics, ignore_index=True), pd.concat(selection, ignore_index=True)


def feature_set_table(metrics: pd.DataFrame, selection: pd.DataFrame) -> pd.DataFrame:
    """One row per (run, target, feature set): pooling picked by validation MAE, then its test MAE."""
    val = (selection.groupby(["run", "target", "feature_set", "pooling_method"])["validation_mae"].min()
           .rename("validation_mae").reset_index())
    picked = val.loc[val.groupby(["run", "target", "feature_set"])["validation_mae"].idxmin()]
    return picked.merge(metrics[["run", "target", "feature_set", "pooling_method", "model", "count", "mae",
                                 "prediction_file"]],
                        on=["run", "target", "feature_set", "pooling_method"], how="left")


def paired_differences(per_run: pd.DataFrame) -> dict[tuple[str, str], dict[int, np.ndarray]]:
    """Per (target, feature set): per-dye |error| minus Morgan's |error| on the same test rows, per run."""
    out: dict[tuple[str, str], dict[int, np.ndarray]] = {}
    for (run, target), group in per_run.groupby(["run", "target"]):
        files = dict(zip(group["feature_set"], group["prediction_file"]))
        if "morgan_solvent" not in files or not Path(files["morgan_solvent"]).exists():
            continue

        def abs_error(path: Path) -> pd.Series:
            p = pd.read_csv(path)
            p = p[p["split"] == "final_test"]
            return (p["y_true"] - p["y_pred"]).abs().set_axis(p["row_id"])

        base = abs_error(files["morgan_solvent"])
        for fs, path in files.items():
            if fs == "morgan_solvent" or not Path(path).exists():
                continue
            other = abs_error(path)
            common = base.index.intersection(other.index)
            out.setdefault((target, fs), {})[run] = (other[common] - base[common]).to_numpy()
    return out


def bootstrap_table(diffs: dict[tuple[str, str], dict[int, np.ndarray]], n_boot: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []

    def ci(samples_by_run: list[np.ndarray]) -> tuple[float, float, float]:
        point = float(np.mean([d.mean() for d in samples_by_run]))
        draws = np.mean([d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1) for d in samples_by_run], axis=0)
        return point, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))

    for target, _, _ in TARGETS:
        for fs in FEATURE_SETS[1:]:
            by_run = diffs.get((target, fs))
            if not by_run:
                continue
            groups = [(str(r), [d]) for r, d in sorted(by_run.items())]
            if len(by_run) > 1:
                groups.append(("all", [d for _, d in sorted(by_run.items())]))
            for label, samples in groups:
                point, lo, hi = ci(samples)
                rows.append({
                    "target": target, "feature_set": fs, "seed": label,
                    "n_test_rows": int(sum(len(d) for d in samples)),
                    "mae_minus_morgan": point, "ci95_low": lo, "ci95_high": hi,
                    "verdict": "better than Morgan" if hi < 0 else "worse than Morgan" if lo > 0 else "no clear difference",
                })
    return pd.DataFrame(rows)


def plot_bootstrap(table: pd.DataFrame, out: Path) -> None:
    """Dot + 95% CI per target and feature set (all seeds if available); 0 = same as Morgan."""
    show = table[table["seed"] == "all"] if (table["seed"] == "all").any() else table
    targets = [t for t in TARGETS if t[0] in set(show["target"])]
    colors = FEATURE_COLORS
    fig, axes = plt.subplots(1, len(targets), figsize=(3.3 * len(targets) + 0.6, 3.0), facecolor=SURFACE, squeeze=False)
    for ax, (target, label, fmt) in zip(axes[0], targets):
        sub = show[show["target"] == target].reset_index(drop=True)
        ax.axvline(0, color=TEXT_SECONDARY, linewidth=1)
        for i, row in sub.iterrows():
            ax.plot([row["ci95_low"], row["ci95_high"]], [i, i], color=colors[row["feature_set"]], linewidth=2,
                    solid_capstyle="round")
            ax.scatter([row["mae_minus_morgan"]], [i], s=70, color=colors[row["feature_set"]], edgecolor=SURFACE,
                       linewidth=2, zorder=3)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels([FEATURE_LABELS[f] for f in sub["feature_set"]] if ax is axes[0][0] else [""] * len(sub),
                           fontsize=10, color=TEXT_PRIMARY)
        ax.set_ylim(len(sub) - 0.5, -0.5)
        ax.set_title(label, loc="left", fontsize=11, color=TEXT_PRIMARY)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.tick_params(axis="x", labelsize=9, colors=TEXT_SECONDARY, length=0)
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x", color="#e6e6e6")
        ax.set_axisbelow(True)
    fig.suptitle("MAE difference vs Morgan with 95% CI (paired bootstrap) — left of 0 = better than Morgan",
                 x=0.01, ha="left", fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def present_feature_sets(per_run: pd.DataFrame) -> list[str]:
    found = set(per_run["feature_set"])
    return [fs for fs in FEATURE_SETS if fs in found]


def summarize(per_run: pd.DataFrame) -> tuple[pd.DataFrame, list[list[str]], list[int], set[tuple[int, int]], np.ndarray]:
    feature_sets = present_feature_sets(per_run)
    rows, cell_text, best_cols, ties, pct = [], [], [], set(), []
    for target, label, fmt in TARGETS:
        sub = per_run[per_run["target"] == target]
        if sub.empty:
            continue
        wide = sub.pivot(index="run", columns="feature_set", values="mae").reindex(columns=feature_sets)
        mean, sd = wide.mean(), wide.std()
        best = int(np.nanargmin(mean.to_numpy()))
        r = len(cell_text)
        for c, fs in enumerate(feature_sets):
            if c != best and not (wide[feature_sets[best]] < wide[fs]).all():
                ties.add((r, c))
        cell_text.append([fmt.format(mu, s) if not np.isnan(s) else fmt.split("±")[0].format(mu)
                          for mu, s in zip(mean, sd)])
        best_cols.append(best)
        pct.append(((mean - mean.iloc[best]) / mean.iloc[best] * 100).to_numpy())
        for c, fs in enumerate(feature_sets):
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


def plot_feature_sets(cell_text, best_cols, ties, pct, labels, feature_sets, n_seeds, vmax, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(2.6 + 2.3 * len(feature_sets) + 1.0, 0.62 * len(cell_text) + 2.6), facecolor=SURFACE)
    draw_heatmap(ax, pct, cell_text, labels, [FEATURE_LABELS[f] for f in feature_sets], best_cols, vmax, tie_cells=ties)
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
    metrics, selection = load(args.runs, args.extra_runs)
    per_run = feature_set_table(metrics, selection)
    table, cell_text, best_cols, ties, pct = summarize(per_run)
    feature_sets = present_feature_sets(per_run)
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
    plot_feature_sets(cell_text, best_cols, ties, pct, labels, feature_sets, n_seeds, args.vmax,
                      args.out_dir / "feature_set_comparison.png")
    plot_validation(selection, args.vmax, args.out_dir / "model_by_features_validation.png")

    if args.bootstrap > 0:
        boot = bootstrap_table(paired_differences(per_run), args.bootstrap)
        if boot.empty:
            print("Paired bootstrap skipped: no predictions/ folders found in the runs.")
        else:
            boot.to_csv(args.out_dir / "paired_bootstrap_vs_morgan.csv", index=False)
            plot_bootstrap(boot, args.out_dir / "paired_bootstrap_vs_morgan.png")
            shown_boot = boot.assign(feature_set=boot["feature_set"].map(FEATURE_LABELS)).round(4)
            print("\nPaired bootstrap (MAE - Morgan MAE, 95% CI):\n" + shown_boot.to_string(index=False))

    print(shown[["target", "feature_set", "test_mae_mean", "test_mae_sd", "pct_vs_morgan", "best",
                 "tied_with_best", "pooling_picked", "model_picked"]].to_string(index=False))
    print(f"\nWrote results to {args.out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
