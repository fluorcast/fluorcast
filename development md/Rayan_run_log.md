# Rayan — FluorCast Run Log

Cluster: Nibi (Alliance / Compute Canada) · user `rayan` · account `def-yzhao`
Repo on Nibi: `~/scratch/FluorCast` (cloned from `github.com/fluorcast/fluorcast`)
Environment: `~/scratch/chemfluor_env` (python/3.11 + gcc + rdkit modules)

---

## 2026-11-21 — Setup on Nibi + baseline tree-model run

### Setup
- Generated SSH key on Nibi, added to GitHub; cloned org repo to `~/scratch/FluorCast`.
- Created venv `~/scratch/chemfluor_env`, installed `requirements.txt`; imports check `ALL OK`.
- Code version: `main @ ccee29b` (includes merged PRs #1 violin-graphs, #2 uniprop-3d, #3 reproducible-remote-provisioning).

### Test suite (`pytest -q`)
- Result: **511 passed, 26 skipped, 4 failed** (none affect the base workflow).
- `test_fluodb_lite_dataset_frozen` — expected SHA-256 was computed on a Windows (CRLF) copy; repo/Nibi copy is LF. Data content identical → test bug.
- `test_provision_environment_reports_missing_module_command` — `scripts/remote/provision_environment.sh` committed without executable bit (100644) → "Permission denied" on Linux.
- `test_audit_missing_checkpoint_report_json_schema` — UniProp environment audit; fails because `third_party/nablacolors/` is not present.
- `test_hundred_row_lmdb_loads_through_upstream_lmdb_dataset` — needs `third_party/nablacolors/` (gitignored, must be fetched separately; pinned in `third_party/nablacolors.REVISION`, v1.0.0 / 3909538).
- TODO later: fix CRLF hash test + chmod provisioning script; fetch nablacolors before UniProp/transformer work.

### Job: baseline tree models (reproduce previous student)
- Script: `slurm/base_models/run_model_experiments_fluodb.sbatch`
- Command: `sbatch --account=def-yzhao slurm/base_models/run_model_experiments_fluodb.sbatch`
- Job ID: 28351510
- Resources requested: 12 h, 12 CPUs, 96 GB
- Models / targets: rf, extratrees, histgb, gbdt × absorption_nm, emission_nm, quantum_yield
- Outputs: `models/experiments_fluodb/`, `outputs/model_experiments_fluodb/`
- Status: **COMPLETED** (exit 0:0), checked 2026-11-23 via `sacct`
- Wall time: 01:21:38 · Max memory (MaxRSS): ~8.3 GB (8,681,420 K) of 96 GB requested
- Notes: SSH connection dropped during `tail -f`; job unaffected. Next time can request
  less (e.g. 3 h / 16 GB) to queue faster.

### Results (checked 2026-11-23)
Reference from README (previous student):

| Model | Emission MAE (nm) | QY MAE |
|---|---:|---:|
| RF | 23.85 | 0.1505 |
| ExtraTrees | 28.20 | 0.1464 |
| HistGB | 29.31 | 0.1749 |
| GBDT | 40.10 | 0.2087 |

My run:

Source: `outputs/model_experiments_fluodb/model_comparison.md` (on Nibi)

| Model | Absorption MAE (nm) | Emission MAE (nm) | QY MAE |
|---|---:|---:|---:|
| RF | **20.3774** (R² 0.8865) | **23.8493** (R² 0.8375) | 0.1505 (R² 0.5448) |
| ExtraTrees | 24.3980 (R² 0.8075) | 28.2001 (R² 0.7369) | **0.1464** (R² 0.5052) |
| HistGB | 25.5583 (R² 0.8670) | 29.3118 (R² 0.8145) | 0.1749 (R² 0.4818) |
| GBDT | 36.8045 (R² 0.7693) | 40.1038 (R² 0.6956) | 0.2087 (R² 0.3420) |

Train/test rows: absorption 36753/9253 · emission 33105/8166 · QY 24824/6482

- `sacct` → wall time: 01:21:38 , max memory: ~8.3 GB
- Reproduced? **Yes — emission and QY MAE match README exactly for all 4 models.**
  Baseline to beat for transformer work: RF abs 20.38 nm, RF em 23.85 nm, ExtraTrees QY 0.146.

---

## 2026-11-26 — Case-study dyes predicted with baseline models

### Job
- Script: `slurm/run_case_study_baseline.sbatch` → `scripts/run_case_study_baseline.py`
- Command: `sbatch --account=def-yzhao slurm/run_case_study_baseline.sbatch`
- Branch: `feature/case-study-baseline`
- Input: the 5 lab fluorophores with measured values in `inputs/case_studies/` (relabelled Dye_1–Dye_5 in outputs)
- Models: trained tree models from job 28351510 (`models/experiments_fluodb`)
- Outputs (Nibi): `outputs/case_studies/baseline/` — `report.md`, `measured_vs_predicted.csv`,
  `mean_error_by_model.csv`, `all_model_predictions.csv`
- Figure: `scripts/plot_case_study_baseline.py` → `measured_vs_predicted_rf.png`

### Results

All 4 baseline models were evaluated (full per-model table: `measured_vs_predicted.csv`; per-dye/per-model
heatmap below). RF shown here as the reference for emission (best emission model on the full test set).

| Dye | Solvent | Em. measured | Em. RF | Em. error | QY measured | QY RF | Similarity to training |
|---|---|---:|---:|---:|---:|---:|---|
| Dye_1 | CH3CN | 506 | 517 | 11 nm | 0.55 | 0.20 | 0.65 medium |
| Dye_2 | DMF | 451 | 467 | 16 nm | 0.82 | 0.20 | 0.47 low — outside domain |
| Dye_3 | CH2Cl2 | 569 | 530 | **39 nm** | 0.76 | 0.74 | 0.86 high |
| Dye_4 | Toluene | 453 | 460 | 7 nm | 0.98 | 0.64 | 0.71 high |
| Dye_5 | DMSO | 786 | 798 | 12 nm | 0.10 | 0.11 | 0.80 high |

Mean error over the 5 dyes:

| Model | Absorption (nm) | Emission (nm) | QY |
|---|---:|---:|---:|
| RF | 17.8 | **16.9** | 0.268 |
| HistGB | 12.5 | 29.2 | **0.219** |
| GBDT | 27.7 | 32.6 | 0.286 |
| ExtraTrees | 12.4 | 65.6 | 0.276 |

### What this means (plain language)
- RF predicts emission within ~17 nm on average for these dyes — in line with its ~24 nm test-set error.
- **Dye_3** (largest Stokes shift, 158 nm; donor–acceptor structure) is underpredicted by every model
  (~500–530 vs 569 nm) despite similar training molecules → 2D fingerprints likely miss
  charge-transfer / excited-state effects. Motivation for 3D transformer features.
- **QY is underpredicted for bright dyes** (0.55 / 0.82 / 0.98) — models pull toward the dataset average.
- **Dye_2** is outside the applicability domain; ExtraTrees jumps to 672 nm (221 nm error), RF stays reasonable.
  The domain flag works as a warning.
- Caveat: 5 molecules = a demonstration, not a statistical benchmark.

### Comparison rule (decided 2026-11-26)
- Always show **all models**, never one model alone.
- **Reference ("best") model is chosen per property on the full test set**, not on the 5 dyes
  (ranking on 5 molecules is mostly luck): RF for absorption and emission, ExtraTrees for QY.
- When seeds/CIs are available (paper comparison), call a winner only if it is clearly ahead; otherwise mark a tie.
- The transformer will be compared against all baseline models + hybrid on the same splits and seeds.

### Model-comparison heatmaps
Script: `scripts/plot_model_comparison_heatmaps.py` (modes `region`, `case-study`; ★ = best model per row).
Local copies: `outputs/plots/heatmaps/`.

**Region heatmap** (`region`, input `error_by_region_comparison.csv`, emission, ~8,166 test points):

| Region | RF | ExtraTrees | HistGB | GBDT |
|---|---:|---:|---:|---:|
| UV (<400) | **33.7** | 37.6 | 42.0 | 67.5 |
| Blue (400–500) | **21.4** | 26.9 | 26.2 | 34.0 |
| Green (500–550) | **17.2** | 23.3 | 22.6 | 26.5 |
| Yellow/orange (550–600) | **20.4** | 23.8 | 25.2 | 33.9 |
| Red/NIR (≥600) | **34.5** | 35.7 | 40.5 | 59.6 |
| All | **23.8** | 28.2 | 29.3 | 40.1 |

- RF is best in every region for emission.
- Error doubles at the spectral edges (~17 nm green vs ~34 nm UV and red/NIR). Residual signs show
  UV emitters predicted too long and red/NIR too short → predictions pulled toward mid-spectrum.
- ExtraTrees is within ~4% of RF only in red/NIR; GBDT weakest everywhere.
- Emission only for now (baseline job saves region errors for emission); absorption needs the raw predictions.

**Case-study heatmap** (`case-study`, signed error predicted − measured; wavelength colour capped at 60 nm):
- Best on average: ExtraTrees for absorption (12.4 nm), RF for emission (16.9 nm), HistGB for QY (0.22).
- No model wins every dye; in absorption each dye has a different winner.
- QY underpredicted by every model for the bright dyes (Dye_1–Dye_4); only the dim NIR dye (Dye_5) is right.
- Dye_3 emission too short for every model (−39 to −69 nm).

### Questions for Prof. Zhao (chemistry)
- Is Dye_3's large Stokes shift due to charge transfer?
- More dyes with measured values available to grow this test set?
- Priority: emission wavelength or QY?

---

## 2026-11-26 — Regenerating previous manuscript results

### Why
`scripts/manuscript/MAE_Accuracy_Bar_Graphs.py` redraws the manuscript figures from numbers typed into the
script (recorded 2026-07-20). Redrawn locally → `outputs/plots/bar_graphs/` (identical to `manuscript images/`).
To reproduce the numbers themselves and get the raw per-model/split/seed predictions (needed for a fair
transformer comparison), the source experiments are rerun. Code and data have not changed since the numbers
were recorded, so results are expected to match (small differences possible from package versions / MLP).

### Jobs (submitted 2026-11-26 19:35 EST, commit `5c8186f` on main)
Job IDs also saved on Nibi in `outputs/regeneration_job_ids.txt`.

| Job | ID | Regenerates | Output |
|---|---|---|---|
| Paper comparison (5 models × 3 targets × 3 splits × 3 seeds) | 28789514 | fig1, fig2 | `outputs/paper_comparison/` |
| QY binary from regression (after 28789514) | 28789515 | fig4 | `outputs/paper_comparison/qy_binary_from_regression/` |
| Stokes paper comparison | 28789516 | fig1 Stokes bars | `outputs/paper_comparison_stokes/` |
| Hybrid molecule / absorption | 28789518 | fig3a–d | `outputs/hybrid_three_way/molecule/absorption_nm/seed_0/` |
| Hybrid molecule / emission | 28789519 | fig3a–d | `outputs/hybrid_three_way/molecule/emission_nm/seed_0/` |
| Hybrid molecule / QY | 28789523 | fig3a–d | `outputs/hybrid_three_way/molecule/quantum_yield/seed_0/` |
| Hybrid scaffold / absorption | 28789524 | fig3a–d | `outputs/hybrid_three_way/scaffold/absorption_nm/seed_0/` |
| Hybrid scaffold / emission | 28789525 | fig3a–d | `outputs/hybrid_three_way/scaffold/emission_nm/seed_0/` |
| Hybrid scaffold / QY | 28789526 | fig3a–d | `outputs/hybrid_three_way/scaffold/quantum_yield/seed_0/` |

- Status at submit: paper comparison and Stokes running; hybrids pending (resources); QY binary pending (dependency).
- Note: the Stokes job rewrites tracked file `data/processed/fluodb_lite/combined_deduplicated_with_stokes.csv`;
  check `git status` on Nibi afterwards — should be unchanged.

### Outcome of first submission
- All 6 hybrid jobs **COMPLETED** (12–18 min each, nodes c690/c192).
- Paper comparison 28789514 and Stokes 28789516 **FAILED** with `Bus error (core dumped)`
  after 24 and 19 min. Both were on the **same node, c354**; the hybrids (same code and environment) ran fine elsewhere.
  Diagnosis: faulty node, not the code.
- QY binary 28789515 was stuck at `DependencyNeverSatisfied` → cancelled.

### Resubmission (2026-11-26, `--exclude=c354`)
| Job | ID | Node | Status |
|---|---|---|---|
| Paper comparison | 28800822 | c139 | COMPLETED (10:43:52) |
| Stokes paper comparison | 28800829 | c143 | COMPLETED (3:53:40) |
| QY binary from regression | 28800823 | c60 | COMPLETED (0:00:14 — scoring only, check output exists) |

Lesson: if a job dies with a Bus error/segfault early and other jobs with the same code are fine,
check `NodeList` in `sacct` and resubmit with `--exclude=<node>`.

### Results (2026-11-27) — compared with hard-coded values in `MAE_Accuracy_Bar_Graphs.py`
Downloaded to laptop `outputs/` (tar + scp). Best model per target/split = lowest mean MAE over seeds 0,1,2; std = sample std.

- **fig1/fig2 (paper comparison, 9 cases): reproduced exactly** — same best model, MAE, std, RMSE, R² to the
  printed precision (e.g. emission molecule RF 24.85 ± 0.66, R² 0.8250).
- **fig1 Stokes (3 cases): reproduced exactly** (random ET 11.05, molecule RF 17.85, scaffold RF 23.00).
- **fig4 QY classification: reproduced exactly** (accuracy 0.8770 / 0.8015 / 0.7316).
- **fig3 hybrid:** best base model MAE reproduced exactly; hybrid-ensemble MAE differs slightly:

| Case | Hybrid MAE (paper) | Hybrid MAE (mine) | Improvement paper → mine |
|---|---|---|---|
| Absorption / molecule | 22.1534 | 22.1047 | 0.457 → 0.506 |
| Emission / molecule | 26.6456 | 26.6596 | 0.408 → 0.394 |
| QY / molecule | 0.1574 | 0.1584 | 0.0076 → 0.0066 |
| Absorption / scaffold | 35.7370 | 35.7341 | −4.447 → −4.444 |
| Emission / scaffold | 34.5058 | 34.4126 | 1.845 → 1.938 |
| QY / scaffold | 0.1965 | 0.1971 | 0.0051 → 0.0044 |

  Differences are ≤0.1 nm / ≤0.001 QY; conclusions unchanged (hybrid helps slightly except absorption/scaffold,
  where it is ~4.4 nm worse). Likely cause: run-to-run nondeterminism in the hybrid's MLP/meta-learner
  (multi-threaded training), not a code or data change.
- [ ] `git status` on Nibi after the Stokes job: still to confirm clean.

- [x] Compare with values in `MAE_Accuracy_Bar_Graphs.py`; reproduced? **Yes** (hybrid within ~0.1 nm).
- [ ] Redraw figures from own runs.
- [ ] Add property × split heatmap (random/molecule/scaffold, ties from 3 seeds) and absorption-by-region.

---

## ConforFormer setup decisions (2026-11-30)
- **Goal:** test whether frozen 3D-transformer (ConforFormer) embeddings beat Morgan fingerprints for
  absorption / emission / QY / Stokes. Fair comparison = ConforFormer vs the Morgan baseline *inside the same
  ConforFormer run* (its own 60/20/20 molecule split, seed 0), not vs the paper-comparison numbers.
- **Where:** laptop (WSL2 Ubuntu, RTX 3060 6 GB, conda env `fluorcast-cf`, repo cloned to `~/fluorcast`)
  for setup, one-molecule GPU smoke test and 256-dye canary; **Nibi for the full run**
  (venv `~/scratch/venvs/fluorcast-conforformer`, H100 jobs).
- **Python 3.11 everywhere.** All `slurm/conforformer/*` scripts `module load python/3.11`; a venv must match
  the Python the job loads. (Previous student used 3.12 in a separate clone `FluorCast-conforformer`;
  not reusable and not needed.) Also matches `chemfluor_env`.
- Pinned versions: Uni-Core `ace6fae1`, ConforFormer submodule `f3095c5`, checkpoint `ConforFormer.pt`
  from Hugging Face, dictionary `configs/conforformer/OMOL_full_dict.txt`.
- Slurm account: `export SBATCH_ACCOUNT=def-yzhao` before `submit_full_pipeline.sh` (scripts set none).
- [x] Laptop setup (Phase 1, 2026-11-30)  - [x] Laptop GPU smoke test (Phase 2, 2026-11-30)  - [x] Laptop canary (Phase 3, 2026-11-30)  - [x] Nibi setup (2026-11-30)  - [ ] Nibi full run (submitted 2026-11-30)

### Phase 1 result (laptop, 2026-11-30)
- Python 3.11.18, PyTorch 2.6.0+cu124 (CUDA available, RTX 3060), Uni-Core 0.0.1 @ `ace6fae`, lmdb 3.0.0.
- Checkpoint `ConforFormer.pt` 546 MB, sha256 `161c09f4e1784665c9230922bc9cc95ee90a8a8002f34f0f5d2198cbcc848f4a`.
- `--inspect-only`: `compatible: true` (unimol_contrast, 15 layers, 512-dim, 64 heads, vocab 79 = 78 + runtime `[MASK]`).
- `--env-report`: `upstream_import_succeeded: true` (HMDB + OMol shims applied, as designed).
- Setup fixes found (apply on Nibi too):
  - Uni-Core at `ace6fae` has no `--disable-cuda-ext` flag (CUDA ext is off by default) →
    `python -m pip install --no-build-isolation --no-deps .` inside `~/src/Uni-Core`.
  - Missing dependency `torchmetrics` (imported by `unimol/losses/contrast.py`) → `pip install torchmetrics`.
  - A direct `import unimol...` fails on `HugeMDB_dataset`; expected — FluorCast's adapter registers the shim.

### Phase 2 result (laptop GPU smoke test, 2026-11-30)
- Conformers built with `scripts/build_conformer_cache.py` (the encoder smoke script only reads the cache).
- Ethanol `CCO` and coumarin `O=c1ccc2ccccc2o1`, 1 conformer each, `--device cuda --repeat-check`:
  status ok, embedding shape [1, 512], finite values, deterministic repeat = true for both.
- (`canonical_smiles: null` in the report is a reporting quirk for batched input, not an error.)

### Phase 3 result (laptop canary, 256 dyes, 2026-11-30)
Run root `outputs/conforformer/full_dataset/canary_laptop` (WSL `~/fluorcast`).

| Step | Time | Result |
|---|---|---|
| Inventory | 1.5 s | 256 molecules, 2 shards of 128 |
| Conformers (16 per dye, RDKit) | 6 min 59 s | single core (user ≈ real) → ~1.6 s/dye |
| Embeddings (RTX 3060, batch 64) | 30 s | both shards embedded |
| Finalize | seconds | 256 successes, 0 failures |
| Downstream training (8 jobs) | 38 s | metrics.csv (20 rows), predictions, reports |

- Leakage check: 0 leaked groups (molecule split). Rows: 258 train / 87 model-selection / 86 final test.
- MAEs from the canary are not meaningful (~50–60 test rows per target); it only proves the pipeline runs.
- Full dataset: 66,820 rows, **33,965 unique chromophores** → 266 shards of 128.
  Rough compute: conformers ≈ 15 CPU-hours total (≈3.5 min per shard), embeddings ≈ 15 s per shard on a 3060.
- Findings to decide before the full run:
  - Default downstream feature sets are only `conforformer_solvent` and `morgan_solvent`; the combined
    `conforformer_morgan_solvent` exists in code (`FEATURE_SETS`) but is not run and the CLI has no option for it.
    `scripts/predict_conforformer_case.py` defaults to the combined set.
  - Downstream models are Ridge (α 0.1/1/10), ExtraTrees (200 trees) and HistGB — **no RF**, which is the best
    baseline model elsewhere.
  - Conformer job requests 8 CPUs per shard but the step ran on one core.
- Decisions (2026-11-30, PR #7): add RF (500 trees, same as baseline), train all three feature sets, 3 seeds via
  `FLUORCAST_SEED` (`<run_id>_seed<N>` folders), training limit 48 h. Laptop re-check: training 2 min 24 s,
  `rf` among 7 candidates, all three feature sets present; RF selected in 10 of 28 combinations.

### Model-comparison figures (2026-11-30, PR #8)
- `plot_model_comparison_heatmaps.py split`: all 5 models × 4 properties × 3 splits, mean ± SD over 3 seeds,
  ties = best model did not win on every seed. RF best in 8/12, ExtraTrees 4/12; ties: absorption/scaffold and
  emission/scaffold (RF ≈ HistGB), QY/molecule (ExtraTrees ≈ RF). GBDT worst everywhere.
- `scripts/summarize_conforformer_results.py`: Morgan vs ConforFormer vs combined per target (pooling chosen by
  validation MAE), plus validation MAE of every model × feature set. Tested on the canary.

### Phase 4: Nibi setup and full run (2026-11-30)
- Venv `~/scratch/venvs/fluorcast-conforformer` (Python 3.11.5, `--system-site-packages`), PyTorch 2.14.1 with
  CUDA 13.2 (Alliance wheel; laptop has 2.6.0 — the full run is entirely on Nibi so results are consistent).
- Checkpoint sha256 identical to laptop (`161c09f4…848f4a`); backup in `~/projects/def-yzhao/rayan/conforformer/`.
  `upstream_import_succeeded: true`, `compatible: true`.
- Nibi notes: `scratch` was very slow that day — `python -m venv` hung; **use `virtualenv --no-download`**
  (took 4 min instead of seconds); `pip install -r requirements.txt` took ~45 min (plotly has thousands of files).
  ssh with `-o ServerAliveInterval=60` to avoid dropped connections.
- H100 smoke test (`salloc --gpus=h100:1`, node g7): ethanol and coumarin, status ok, finite, deterministic.
- **Full run submitted** with `submit_full_pipeline.sh`, `SBATCH_ACCOUNT=def-yzhao`, `FLUORCAST_SEED=0`:
  run ID `full_20261201T020605Z`, 266 shards.

| Job | ID | Stage |
|---|---|---|
| Conformers (array 0–265, 16 at a time) | 29160264 | first shards written, no errors |
| Embeddings (H100, 4 at a time) | 29160281 | waits for conformers |
| Finalize | 29160282 | waits |
| Downstream training, seed 0 (48 h) | 29160283 | waits |

- Case-study prediction test (laptop, canary models): `predict_conforformer_case.py` on the 5 case-study dyes →
  all `status ok`. Its default feature set is the combined one, so this only works after PR #7. Values are
  meaningless (256-dye model). On Nibi after the run:
  `--model-root models/conforformer_downstream/full_20261201T020605Z_seed0`.
- [x] Full run finished  - [ ] Seeds 1 and 2 (training only)  - [x] Download + `summarize_conforformer_results.py` (seed 0)
  - [ ] Case-study dyes with ConforFormer

### Seed 0 result (molecule split, 2026-12-02)
- Embedding: 33,929 / 33,965 dyes (36 terminal failures, `failed_molecules.csv`). Finalize 29160282 COMPLETED (50 s);
  training 29160283 COMPLETED in 9 h 22 min. Split 40,058 / 13,353 / 13,353 rows, leakage 0.
- Test MAE (best model per feature set; pooling chosen by validation MAE):

| Target | Morgan | ConforFormer | ConforFormer + Morgan |
|---|---|---|---|
| Absorption (nm) | **22.0** (RF) | 28.9 (MLP) | 23.6 (ExtraTrees) |
| Emission (nm) | **25.6** (RF) | 30.2 (MLP) | 27.6 (ExtraTrees) |
| Stokes shift (nm) | **17.6** (RF) | 21.7 (MLP) | 18.0 (ExtraTrees) |
| Quantum yield | **0.140** (RF) | 0.175 (ExtraTrees) | 0.151 (ExtraTrees) |

- Paired bootstrap (95% CI of MAE − Morgan MAE): every ConforFormer and combined feature set is **significantly worse
  than Morgan** (CI excludes 0), e.g. absorption ConforFormer +6.9 nm [6.2, 7.6], combined +1.6 nm [1.3, 2.0].
- Interpretation: frozen generic 3D embeddings carry signal (MLP on them reaches 30.2 nm validation for absorption vs
  46 nm for Ridge) but less than fingerprints. Combining hurts RF specifically: RF validation absorption MAE 22.8 nm
  with Morgan vs 31.4 nm with ConforFormer + Morgan — the 512 dense values dominate RF splits over the 2,048 bits.
  A PCA-compressed embedding would test whether the combined result is a mixing artifact.
- Figures: `outputs/plots/conforformer_seed0/` (feature-set heatmap, paired bootstrap, model × feature set).

### More training jobs (submitted 2026-12-02)
| Job | Split / seed |
|---|---|
| 29274170 | molecule, seed 1 |
| 29274171 | molecule, seed 2 |
| 29274172 | scaffold, seed 0 |
| 29274173 | scaffold, seed 1 |
| 29274174 | scaffold, seed 2 |

- The same 5 jobs were accidentally submitted again (29274752–29274756) and cancelled ~30 s after they started; they may
  have rewritten the first small files (e.g. `split_assignments.csv`) in the same folders with identical content
  (deterministic split). **Check when done:** split counts in `leakage_check.json` match the prediction files.
- Lesson: run `squeue -u rayan` before submitting to avoid duplicates.
- Status 2026-12-02: 29274170 / 171 / 173 COMPLETED (2 h 46 min, 3 h 11 min, 3 h 24 min). 172 and 174 still running
  on c267 / c278 at ~8 h (8/28 and 14/28 prediction files at 07:57 EST). Per-file timestamps show the slow runs are
  uniformly ~3× slower on every file (node speed), not stuck; estimated finish the same day.
- Duplicate check (molecule seeds 0–2): every prediction file's rows are `final_test` rows of its own
  `split_assignments.csv`; test sets of different seeds overlap ~22% (as expected for independent 20% splits);
  leakage 0 for all three. **Caveat cleared.**

### 3-seed result (molecule split, 2026-12-02)
`python scripts/summarize_conforformer_results.py --runs <run>_seed0 <run>_seed1 <run>_seed2 --out-dir
outputs/conforformer/summary_molecule_3seeds` (local, not committed).

Test MAE, mean ± SD over seeds 0–2 (% vs Morgan; model picked by validation MAE):

| Target | Morgan | ConforFormer | ConforFormer + Morgan |
|---|---|---|---|
| Absorption (nm) | **21.6 ± 0.3** (RF) | 29.7 ± 0.7 (+37%, MLP) | 23.9 ± 0.3 (+10%, ExtraTrees) |
| Emission (nm) | **25.8 ± 0.3** (RF) | 31.6 ± 1.2 (+22%, MLP) | 28.2 ± 0.5 (+9%, ExtraTrees) |
| Stokes shift (nm) | **18.0 ± 0.5** (RF) | 22.4 ± 0.6 (+24%, MLP) | 18.7 ± 0.7 (+4%, ExtraTrees) |
| Quantum yield | **0.144 ± 0.004** (RF) | 0.178 ± 0.003 (+23%, ExtraTrees/MLP) | 0.154 ± 0.004 (+7%, ExtraTrees/MLP) |

- Paired bootstrap, pooled over the 3 test sets (MAE − Morgan MAE, 95% CI): ConforFormer absorption +8.0 [7.6, 8.4] nm,
  emission +5.8 [5.4, 6.2], Stokes +4.4 [4.1, 4.7], QY +0.034 [0.031, 0.036]; combined absorption +2.2 [2.0, 2.5],
  emission +2.4 [2.2, 2.6], Stokes +0.7 [0.6, 0.8], QY +0.010 [0.009, 0.012]. **All 24 per-seed CIs exclude 0.**
- Conclusion (molecule split): seed 0 was representative. Frozen ConforFormer embeddings are consistently worse than
  Morgan fingerprints, and adding them to Morgan makes tree models worse, not better.

### Error breakdown (molecule split, 3 seeds, 2026-12-02, PR #11)
`scripts/analyze_feature_set_errors.py` (WSL `fluorcast-cf`, ~3.5 min) → `outputs/conforformer/errors_molecule_3seeds/`.
Same paired bootstrap vs Morgan, inside groups of test dyes.
- Dye class (FluoDB tag), size, flexibility, solvent: ConforFormer alone is worse than Morgan in essentially every
  group; its deficit grows with size and flexibility (absorption +3 nm for ≤20 heavy atoms, +12 nm for >70; +5 nm
  for 0–2 rotatable bonds, +12 nm for >10) — the frozen 3D embedding handles large, floppy dyes worst.
- **Exception: dyes unlike the training set.** Similarity to the nearest training dye (Tanimoto, Morgan r=2) < 0.4
  (~85 dyes / ~200 rows per seed): ConforFormer beats Morgan on all 3 seeds — absorption −6.4 nm [−11.0, −1.9]
  (MAE 60 vs 66), emission −20.6 nm [−25.0, −16.3] (MAE ~50 vs ~70). Crossover near similarity 0.5; above it Morgan's
  lead grows with similarity (emission 0.9–1.0: Morgan 14.5 vs ConforFormer 22.4 nm).
- Reading: fingerprints win by recognising near-copies of training dyes (most of a random molecule split);
  the 3D transformer generalises better to genuinely new chemistry, though both errors are large there. The scaffold
  split (more novel test dyes) and fine-tuned Uni-Mol should be judged with this curve
  (`mae_by_similarity.png`; `--extra-runs` adds Uni-Mol).
- Caveat: ~250 group comparisons, so isolated small wins (e.g. Coumarin/Carbazole Stokes for the combined set) may be
  chance; the low-similarity result is large and holds on every seed.
- Test suite (WSL on the Windows checkout): 614 pass; 5 UniProp-only failures (no local `third_party/nablacolors`
  clone; CRLF in a bash script's JSON) — unrelated to current work, left as is.

### Uni-Mol fine-tuning (2026-12-02, PR #10)
- Why: frozen ConforFormer lost to Morgan; the real test of transformer training is fine-tuning. UniProp audit (D1):
  no real UniProp model ever ran (dummy training, environment never working on Nibi) → set aside for now.
- `unimol_tools` 0.1.6 (separate WSL conda env `unimol`): pretrained Uni-Mol, full fine-tuning, general (`molecule`) and
  OLED-emitter (`oled`) weights; no native solvent input.
- New `scripts/train_unimol_finetune.py`: Uni-Mol CLS representation + same solvent descriptors → multi-task head
  (absorption, emission, QY, Stokes; NaN labels masked); exact ConforFormer split via `split_assignments.csv`; best epoch
  on model-selection; ConforFormer-style outputs. `summarize_conforformer_results.py --extra-runs` adds it as a column.
- Laptop canary (RTX 3060): molecule weights ~7 s/epoch, OLED ~1–2 s/epoch (no H). Works end to end; accuracy not
  meaningful at 256 dyes (canary QY validation mean 0.61 vs test 0.17 → epoch selection misleads on tiny data).
- Fix found: the OLED checkpoint needs `argparse.Namespace` allow-listed for `torch.load` (PyTorch ≥ 2.6).
- Nibi plan (`docs/unimol/UNIMOL_FINETUNE.md`): venv `fluorcast-unimol`, pre-download weights to
  `~/scratch/unimol_weights` (compute nodes are offline), conformer-cache CPU job, then 6 H100 jobs on the same
  molecule/scaffold seed splits.
- Nibi setup done 2026-12-02: venv `~/scratch/venvs/fluorcast-unimol` (torch 2.14.1, CUDA 13.2, unimol_tools 0.1.6,
  numpy 2.2.2, pandas 3.0.0 from scipy-stack), weights in `~/scratch/unimol_weights`; 30-dye conformer test on the
  login node: 30/30 OK. Gotcha: the repo `requirements.txt` pins `numpy<2.0`, which breaks unimol_tools — do not
  install it in this venv (doc fixed). "Failed to patch pandas" (RDKit PandasTools vs pandas 3) is harmless.
- Submitted 2026-12-02 (molecule weights, 40 epochs max, patience 8, batch 64):

| Job | What |
|---|---|
| 29319587 | conformer cache (CPU, 16 cores) |
| 29319588 | fine-tune, molecule seed 0 |
| 29319589 | fine-tune, scaffold seed 0 |
| 29319590 | fine-tune, molecule seed 1 |
| 29319591 | fine-tune, scaffold seed 1 |
| 29319592 | fine-tune, molecule seed 2 |
| 29319593 | fine-tune, scaffold seed 2 |

  Fine-tuning jobs depend on 29319587 (`afterok`). Outputs: `outputs/unimol/full_20261201T020605Z_<split>_molecule/`.
- All 7 COMPLETED: conformers 7 min 18 s (33,965 dyes, 0 failed); each fine-tune ~1 h 21 min on H100 (~2 min/epoch,
  40 epochs; best epochs 34–40 — validation flat at the end as the learning rate decays to 0).
- ConforFormer scaffold seed 2 (29274174) COMPLETED in 13 h 55 min; scaffold seed 0 (29274172) still running.

### Uni-Mol fine-tuned vs Morgan (2026-12-02) — first transformer that beats fingerprints
Test MAE mean ± SD; paired bootstrap pooled over seeds (Uni-Mol − Morgan, 95% CI).

| Target | Morgan (RF) | Uni-Mol fine-tuned | Δ vs Morgan [95% CI] |
|---|---|---|---|
| **Molecule split, 3 seeds** | | | |
| Absorption (nm) | 21.6 ± 0.3 | **18.0 ± 0.4** (−17%) | −3.7 [−4.0, −3.3] |
| Emission (nm) | 25.8 ± 0.3 | **22.2 ± 0.3** (−14%) | −3.6 [−4.0, −3.3] |
| Stokes shift (nm) | 18.0 ± 0.5 | 17.9 ± 0.4 (−1%) | −0.2 [−0.4, 0.04] (no clear difference) |
| Quantum yield | 0.144 ± 0.004 | **0.131 ± 0.005** (−9%) | −0.013 [−0.015, −0.011] |
| **Scaffold split, seeds 1–2** (seed 0 pending) | | | |
| Absorption (nm) | 33.3 ± 1.5 | **26.1 ± 0.0** (−22%) | −7.3 [−7.8, −6.7] |
| Emission (nm) | 36.1 ± 1.2 | **29.2 ± 0.4** (−19%) | −7.0 [−7.5, −6.4] |
| Stokes shift (nm) | 25.8 ± 0.0 | **24.1 ± 0.3** (−6%) | −1.6 [−2.0, −1.3] |
| Quantum yield | 0.188 ± 0.001 | **0.168 ± 0.002** (−11%) | −0.020 [−0.023, −0.017] |

- Every per-seed CI excludes 0 for absorption, emission and QY on both splits. Scaffold split (frozen
  ConforFormer for reference): absorption 41.5, emission 41.1, Stokes 30.4, QY 0.214 — still worse than Morgan; split
  sizes 40,058 / 13,353 / 13,353, leakage 0.
- The advantage doubles on the scaffold split (new ring systems) — consistent with the similarity analysis.
- Error breakdown (`errors_*_unimol/`): Uni-Mol beats Morgan in 98 of 145 groups (molecule split) and 115 of 141
  (scaffold), across nearly every dye class (e.g. molecule-split emission: Naphthalimide −16.6 nm, PAHs −5.7, BODIPY
  −3.9). Morgan still wins on: (1) near-copies of training dyes (similarity ≥ 0.8; molecule-split absorption
  12.2 vs 13.5 nm), (2) very large dyes (> 70 heavy atoms: Stokes +4.6 / +5.1 nm, QY +0.025), (3) Stokes shift for
  some classes (5n6, 6n6, Benz). Similarity curve (molecule split, absorption): Uni-Mol is best from 0.0 to 0.9;
  Morgan only in 0.9–1.0 (9.8 vs 13.2 nm).
- Large-dye weakness is not the 256-atom crop: only 110 dyes (0.32% of rows) exceed 256 atoms with H. More likely the
  pretraining set (drug-sized molecules). Candidate tests: OLED weights (no H, emitter pretraining), more epochs.
- OLED run submitted 2026-12-02 ~22:30 EST (`FLUORCAST_UNIMOL_DATA_TYPE=oled`, H-free conformers
  `outputs/unimol/conformers_noh.pkl`; outputs `outputs/unimol/full_20261201T020605Z_<split>_oled/`): conformer job
  finished within minutes; fine-tune jobs 29353367, 29353371, 29353373, 29353376, 29353377, 29353378 (molecule and
  scaffold, seeds 0–2) all running at once on g12/g19/g20.

### Final 3-seed results and case-study dyes (2026-12-03)
- ConforFormer scaffold seed 0 (29274172) COMPLETED in 26 h 17 min (leakage 0, 28/28 files). OLED fine-tunes
  29353367–378 COMPLETED in ~25 min each. Case-study job 29382448 (`slurm/unimol/predict_unimol_case.sbatch`, PR #12).
- Summaries (local): `outputs/conforformer/summary_{molecule,scaffold}_3seeds_unimol_{molecule,oled}/`;
  breakdowns `outputs/conforformer/errors_scaffold_3seeds_unimol/`, `errors_molecule_3seeds_unimol_oled/`.

Test MAE, mean ± SD over seeds 0–2 (Uni-Mol = molecule weights):

| Target | Split | Morgan (RF) | ConforFormer | CF + Morgan | Uni-Mol | Uni-Mol OLED |
|---|---|---|---|---|---|---|
| Absorption (nm) | molecule | 21.6 ± 0.3 | 29.7 | 23.9 | **18.0 ± 0.4** (−17%) | 26.3 (+22%) |
| Emission (nm) | molecule | 25.8 ± 0.3 | 31.6 | 28.2 | **22.2 ± 0.3** (−14%) | 30.5 (+18%) |
| Stokes (nm) | molecule | 18.0 ± 0.5 | 22.4 | 18.7 | 17.9 ± 0.4 (tie) | 21.9 (+21%) |
| QY | molecule | 0.144 ± 0.004 | 0.178 | 0.154 | **0.131 ± 0.005** (−9%) | 0.165 (+15%) |
| Absorption (nm) | scaffold | 33.0 ± 1.2 | 40.4 | 34.8 | **24.8 ± 2.2** (−25%) | 34.5 (+5%) |
| Emission (nm) | scaffold | 36.5 ± 1.0 | 41.4 | 40.6 | **28.8 ± 0.7** (−21%) | 38.3 (+5%) |
| Stokes (nm) | scaffold | 25.6 ± 0.4 | 29.9 | 26.5 | **23.7 ± 0.8** (−7%) | 27.1 (+6%) |
| QY | scaffold | 0.187 ± 0.003 | 0.212 | 0.198 | **0.168 ± 0.001** (−10%) | 0.195 (+4%) |

- Uni-Mol (molecule weights) better than Morgan on every seed for all 4 targets on the scaffold split and for
  absorption / emission / QY on the molecule split (Stokes molecule: no clear difference on any seed). Pooled CIs
  e.g. scaffold absorption −8.2 [−8.6, −7.7] nm, emission −7.7 [−8.2, −7.3] nm.
- OLED weights: worse than Morgan everywhere (every seed). Training was normal (best epoch 40, steady curve) but it
  plateaus higher (seed 0 validation absorption 25.6 vs 18.2 nm). Likely: no hydrogens + much smaller pretraining
  set. It does not fix the large-dye weakness either (> 70 heavy atoms: absorption +12.5 nm vs Morgan).
  Conclusion: general all-H Uni-Mol weights are the right choice.
- Scaffold error breakdown: Uni-Mol beats Morgan in 126 of 147 groups, worse only for cyanine QY (+0.02); best in
  every similarity bin, including 0.9–1.0 (emission 26.4 vs 27.0 nm).
- Comparison with the previous student's paper numbers (own 80/20 splits, 3 seeds, best model; not the same split,
  indicative only): molecule split absorption RF 20.7, emission RF 24.9, QY ExtraTrees 0.147, Stokes RF 17.9;
  scaffold absorption RF 32.1, emission RF 37.7 (hybrid 34.4), QY RF 0.196, Stokes RF 23.0. Uni-Mol is lower on
  every one except Stokes (similar).

Case-study dyes (ensemble of 3 seeds, molecule split, molecule weights; none of the 5 is in the dataset; nearest
training similarity 0.47–0.86):

| Dye | Emission meas. | RF error | Uni-Mol pred. | Uni-Mol error | QY meas. | RF pred. | Uni-Mol pred. |
|---|---|---|---|---|---|---|---|
| Dye_1 | 506 | 11 | 506 | 0.3 | 0.55 | 0.20 | 0.31 |
| Dye_2 | 451 | 16 | 467 | 16 | 0.82 | 0.20 | 0.38 |
| Dye_3 | 569 | −39 | 550 | −19 | 0.76 | 0.74 | 0.62 |
| Dye_4 | 453 | 7 | 487 | 34 | 0.98 | 0.64 | 0.74 |
| Dye_5 | 786 | 12 | 779 | −7 | 0.10 | 0.11 | 0.20 |

- Emission mean absolute error 15.2 nm (RF 16.9); Dye_3 error halved (39 → 19 nm; Stokes predicted 122 vs 158 nm);
  Dye_4 worse (7 → 34 nm). QY mean absolute error 0.230 (RF 0.268): bright dyes predicted higher but still too low.
  OLED weights get Dye_3 emission closest (578 nm, +9.5) but are worse overall. 5 dyes = demonstration only.
- RF error signs for Dye_1/2/4/5 from the 2026-11-26 table are magnitudes; Dye_3 is an underprediction.

## Next steps
- [x] Record job ID and results above; compare with README. (Reproduced exactly.)
- [x] Commit this log to the org repo. (PR #4)
- [x] Predict case-study dyes with baseline models.
- [ ] Meet Prof. Zhao: show baseline + case-study figure; agree on chemistry priorities.
- [ ] Phase 2: set up ConforFormer (3D transformer) on Nibi; canary run, then full dataset; compare with RF
  on the same molecule split and on the case-study dyes. (Molecule split, 3 seeds, done 2026-12-02: worse than
  Morgan; scaffold seeds 0 and 2 still running.)
- [ ] Phase 3: transformer fine-tuning — Uni-Mol (PR #10, merged 2026-12-02) on Nibi; optional 2D transformer
  comparison later.
