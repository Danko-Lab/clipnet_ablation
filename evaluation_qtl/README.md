# QTL prediction benchmark

This directory contains notebooks for evaluating the ablated models at predicting QTL effects. The notebooks contained in the base directory will generate the plots used in the paper.

Python scripts in `diqtl_predict/` and `tiqtl_predict/` were used to actually generate the predictions, but these still need quite a bit of cleaning up.

## Published CLIPNET benchmark

`benchmark_published_clipnet.py` runs the current QTL pipeline against the
published models from [Zenodo record 10408623](https://zenodo.org/records/10408623).
Download `fold_1.h5` through `fold_9.h5` and
`data_fold_assignments.csv` into one directory, then run:

```bash
python evaluation_qtl/benchmark_published_clipnet.py all PATH_TO_MODELS \
  --qtl tiqtl \
  --mode composite \
  --data_root PATH_TO_DATA \
  --qtl_data_dir PATH_TO_DATA/tiqtl \
  --predictions_root PATH_TO_PREDICTIONS \
  --gpu
```

Repeat with `--qtl diqtl` for the divergent-initiation benchmark. Composite
mode creates both the across-model ensemble and the held-out-fold predictions,
then reports the legacy composite log-L2 Pearson correlation alongside the
published reference value (0.477 for tiQTLs or 0.542 for diQTLs). Raw-L2
Pearson is retained as a separate diagnostic. The fold summary also includes
`fold_macro`, `fold_standardized_pooled`, `pooled_folds`, and the calibration
penalty, using the same definitions as the ablation benchmarks. Outputs are
isolated under:

```text
PATH_TO_PREDICTIONS/{qtl}/published_clipnet_benchmark/{run_name}/
```

## Published experimental L2 targets

All three benchmark entrypoints can score model predictions against the
canonical observed per-SNP L2 values in the official `qtl_analysis.tar.gz`:

```bash
python evaluation_qtl/benchmark_published_clipnet.py score PATH_TO_MODELS \
  --qtl diqtl \
  --mode composite \
  --data_root PATH_TO_DATA \
  --qtl_data_dir PATH_TO_DATA/diqtl \
  --predictions_root PATH_TO_PREDICTIONS \
  --experimental_l2_archive PATH_TO/qtl_analysis.tar.gz
```

The same option works with `benchmark_best_model.py` and
`benchmark_epoch_checkpoints.py`. It reuses existing split prediction joblibs,
joins predicted L2 values to canonical experimental L2 values by SNP ID, and
does not require prediction or split regeneration.

Archive-backed outputs are kept separate:

```text
scores_published_l2/
best_model_qtl_benchmark_summary_published_l2.csv
epoch_qtl_benchmark_summary_published_l2.csv
published_clipnet_qtl_benchmark_summary_published_l2.csv
```

Summary rows record `experimental_source=published_archive`. Without the
option, benchmarks continue to use generated PRO-cap tracks and write their
existing output paths.

To add fold-calibrated rows to an existing published benchmark without
regenerating predictions or allele splits, rerun only scoring:

```bash
python evaluation_qtl/benchmark_published_clipnet.py score PATH_TO_MODELS \
  --qtl tiqtl \
  --mode composite \
  --data_root PATH_TO_DATA \
  --qtl_data_dir PATH_TO_DATA/tiqtl \
  --predictions_root PATH_TO_PREDICTIONS \
  --experimental_l2_archive PATH_TO/qtl_analysis.tar.gz
```

Repeat with `--qtl diqtl`. The command rewrites the published summary CSV and
prints the fold macro, standardized pooled, ordinary pooled, calibration
penalty, and usable-fold count.

## Quantity/shape decomposition of the L2 effect size

The counts-scaled L2 effect size (`l2_score` in `benchmark_epoch_checkpoints.py`)
is the Euclidean distance between the two alleles' full predicted or observed
profiles, each already scaled by the model's separately predicted total
quantity. That conflates two sources of variation: the quantity head's own
(often noisy, especially early in training) scalar output, and genuine
differences in profile shape between alleles. `epoch_*_l2_scores.csv.gz` (and
the equivalent best-model/published-model score files) now also include:

- `pred_quantity_effect` / `expt_quantity_effect`: `|quantity_ref - quantity_alt|`,
  isolating the quantity-head contribution to the effect size.
- `pred_shape_jsd` / `expt_shape_jsd`: Jensen-Shannon distance between the two
  alleles' row-normalized (quantity-independent) profile shapes.

These are useful for diagnosing whether epoch-to-epoch noise in the combined
L2 metric traces back to quantity-head instability rather than the profile
shape itself. Rerunning scoring with `--skip_existing` will **not** add these
columns to score files generated before this change; delete or move existing
`*_l2_scores.csv.gz` files first to force recomputation.

## Fold-calibrated summaries

Fold-mode scoring for best-model, epoch-checkpoint, and published-model
benchmarks also writes:

- `fold0_ensemble`: the fold-averaged model prediction on the fold-0
  chromosome remainder (`chr9`, `chr13`, `chr20`, and `chr21`). This is the
  clearest epoch-by-epoch held-out QTL curve when responding to reviewer
  questions about QTL performance over training.
- `fold_macro`: the primary model-comparison statistic, using an equal-fold
  Fisher average of held-out fold log-L2 Pearson correlations.
- `fold_mean`: available in aggregate reports as the arithmetic mean of
  per-fold log-L2 Pearson correlations, with SEM. This is useful as an
  intuitive training-fold checkpoint-selection diagnostic.
- `fold_standardized_pooled`: z-scores observed and predicted log-L2 values
  within each held-out fold before pooling, removing fold-specific offsets and
  scales.
- `pooled_folds`: retains sensitivity to cross-fold calibration.
- `legacy_composite`: retains manuscript comparability by adding the fold-0
  ensemble remainder.
- `train_fold_selected_fold0_ensemble`: for epoch-checkpoint benchmarks, selects
  one epoch using training-fold QTL performance and evaluates that same epoch on
  the fold-0 ensemble remainder. The default selector is `fold_mean`; override
  with `--qtl_selection_metric fold_macro` or `--qtl_selection_metric
  pooled_folds`.

The summary includes fold median, IQR, minimum, folds below `r=0.2`,
across-fold prediction calibration variability, and
`calibration_penalty = fold_standardized_pooled - pooled_folds`. These rows use
folds 1-9 only; fold 0 is never included in the fold-calibrated statistics.

For reviewer-response analyses of QTL performance as a function of training
epoch, use `fold0_ensemble` as the primary curve and `fold_mean`/`fold_macro` as
training-fold diagnostics. Treat `best_per_fold_*` rows as oracle diagnostics
only; they choose checkpoints using each held-out fold's own QTL scores and are
therefore not appropriate as headline performance estimates.

## Aggregate reports and plots

Combine best-model and epoch summaries from multiple ablations into one wide
CSV and a set of PNG/PDF plots:

```bash
python evaluation_qtl/summarize_qtl_benchmarks.py \
  clipnet=PATH_TO_CLIPNET/epoch_qtl_benchmark_summary_published_l2.csv \
  ref_model=PATH_TO_REF/epoch_qtl_benchmark_summary_published_l2.csv \
  mean_model=PATH_TO_MEAN/epoch_qtl_benchmark_summary_published_l2.csv \
  clipnet_best=PATH_TO_CLIPNET/best_model_qtl_benchmark_summary_published_l2.csv \
  --output_dir PATH_TO_REPORT
```

The aggregate table has one row per model checkpoint or training epoch. It
places `fold_macro`, fold-standardized pooled, pooled-fold, and legacy
correlations in adjacent columns along with fold stability and calibration
diagnostics. Use `--no_plots` when Matplotlib is unavailable.

The command also writes `{output_prefix}_best_model_comparison.csv`: a small
table comparing best-checkpoint (validation-loss selected) QTL performance
across every pair of labeled models, e.g. `clipnet` (personal genome +
personal readout), `mean_model` (average genome + personal readout), and
`ref_model` (reference genome). For each pair, per-fold log-L2 Pearson
correlations are Fisher z-transformed and compared with a paired t-test
matched by fold, reporting `mean_r_a`, `mean_r_b`, `mean_diff_r`,
`paired_t_stat`, and `paired_t_pvalue`. This requires `best_model_*` summary
inputs with per-fold rows (fold mode) and SciPy; use `--no_stats` to skip it.

## Composite score comparison across models

`compare_composite_qtl_models.py` compares the manuscript-reported
**composite** log-L2 Pearson correlation (fold-heldout predictions stitched
with the ensemble remainder — see "Fold-calibrated summaries" above) across
two or more labeled models, using whichever data source applies to each:

- `--published_archive LABEL=PATH`: the official `qtl_analysis.tar.gz` from
  [Zenodo record 10597358](https://zenodo.org/records/10597358) (the CLIPNET
  manuscript's own archived per-SNP scores).
- `--headerless_composite LABEL=PATH`: a single header-less `(snp, expt,
  pred)` file, as deposited for the reference-trained ablation model in
  `qtl_metrics.tar` on [Zenodo record
  14037356](https://zenodo.org/records/14037356).
- `--split_composite LABEL=ENSEMBLE_PATH:FOLD_DIR`: a
  `benchmark_best_model.py`-style output tree — one ensemble score CSV plus a
  directory of `best_model_fold_*_l2_scores.csv.gz` files to stitch.

```bash
python evaluation_qtl/compare_composite_qtl_models.py \
  --qtl tiqtl \
  --published_archive clipnet=qtl_analysis.tar.gz \
  --headerless_composite ref_model=qtl_metrics/tiqtl/tiqtls_l2_scores_ref_model.csv.gz \
  --split_composite mean_model=predictions/.../best_model_l2_scores.csv.gz:predictions/.../folds/scores_published_l2 \
  --output_dir predictions/revision_qtl_predictions
```

Because every model is scored against the same experimental SNP set (the
script verifies observed values agree across sources before comparing), the
correlations are compared pairwise with **Williams' (1959) t-test** for two
dependent, overlapping correlations that share one variable — using the
correlation between the two models' own predictions rather than assuming
independence. This is a stronger, exact test than the unpaired Fisher
z-approximation used elsewhere in this README when per-SNP data isn't
available for every model being compared.

## Retrained-model diagnostics

Use `diagnose_retrained_qtl.py` when retrained ablation results look odd. It
audits model fold directories, `dataset_params.json` path patterns, training
history best epochs, QTL summary rows, low-performing folds, and calibration
diagnostics:

```bash
python evaluation_qtl/diagnose_retrained_qtl.py \
  --models_root ../models \
  --predictions_root ../predictions \
  --qtl tiqtl \
  --output_dir evaluation_qtl/tiqtl_retrain_diagnostics
```

If the benchmark was written with a fresh `--run_name`, map the model directory
name to that prediction namespace:

```bash
python evaluation_qtl/diagnose_retrained_qtl.py \
  --models_root ../models \
  --predictions_root ../predictions \
  --qtl tiqtl \
  --runs clipnet:clipnet_2gpu_retrain,mean_model:mean_model_2gpu_retrain,ref_model:ref_model_2gpu_retrain \
  --output_dir evaluation_qtl/tiqtl_retrain_diagnostics
```

The companion command file `retrained_diagnostic_commands.sh` lists the full
remote-server workflow for regenerating fold-mode best-model summaries,
published CLIPNET controls, diagnostics, and aggregate plots in clean output
namespaces.


Example: aggregate the epoch and best-model fold summaries for each QTL set:

```bash
time python evaluation_qtl/summarize_qtl_benchmarks.py \
  published=predictions/tiqtl/published_clipnet_benchmark/zenodo_10408623/folds/published_clipnet_qtl_benchmark_summary_published_l2.csv \
  clipnet=predictions/tiqtl/epoch_checkpoint_benchmark/clipnet/folds/epoch_qtl_benchmark_summary_published_l2.csv \
  ref_model=predictions/tiqtl/epoch_checkpoint_benchmark/ref_model/folds/epoch_qtl_benchmark_summary_published_l2.csv \
  mean_model=predictions/tiqtl/epoch_checkpoint_benchmark/mean_model/folds/epoch_qtl_benchmark_summary_published_l2.csv \
  clipnet_best=predictions/tiqtl/best_model_benchmark/clipnet/folds/best_model_qtl_benchmark_summary_published_l2.csv \
  ref_best=predictions/tiqtl/best_model_benchmark/ref_model/folds/best_model_qtl_benchmark_summary_published_l2.csv \
  mean_best=predictions/tiqtl/best_model_benchmark/mean_model/folds/best_model_qtl_benchmark_summary_published_l2.csv \
  --output_dir predictions/tiqtl_summaries/

time python evaluation_qtl/summarize_qtl_benchmarks.py \
  published=predictions/diqtl/published_clipnet_benchmark/zenodo_10408623/folds/published_clipnet_qtl_benchmark_summary_published_l2.csv \
  clipnet=predictions/diqtl/epoch_checkpoint_benchmark/clipnet/folds/epoch_qtl_benchmark_summary_published_l2.csv \
  ref_model=predictions/diqtl/epoch_checkpoint_benchmark/ref_model/folds/epoch_qtl_benchmark_summary_published_l2.csv \
  mean_model=predictions/diqtl/epoch_checkpoint_benchmark/mean_model/folds/epoch_qtl_benchmark_summary_published_l2.csv \
  clipnet_best=predictions/diqtl/best_model_benchmark/clipnet/folds/best_model_qtl_benchmark_summary_published_l2.csv \
  ref_best=predictions/diqtl/best_model_benchmark/ref_model/folds/best_model_qtl_benchmark_summary_published_l2.csv \
  mean_best=predictions/diqtl/best_model_benchmark/mean_model/folds/best_model_qtl_benchmark_summary_published_l2.csv \
  --output_dir predictions/diqtl_summaries/
```

## Non-retraining clipnet vs ref_model analyses

These reuse existing checkpoints and predictions; no model is retrained.

1. `nonretraining_gpu_queue.sh GPU` (one worker per GPU, in `screen`) runs
   inference for the main `ensemble_models` / `reference_models` (composite
   mode) and every 5-epoch checkpoint of the 100-epoch `five_epoch` runs. The
   clipnet run uses `models/five_epoch_clipnet_clean`, a symlink view with one
   run per fold (f3/f4 also hold a second run with a different loss scale).
2. `nonretraining_cpu.sh` then, for each comparison set, runs:
   - `alternative_qtl_scores.py`: from the raw prediction HDF5s, writes score
     tables for the published log-L2 (recomputed; checked against the
     benchmark), shape-only L2 (count head excluded), log-L2 partial r given
     observed coverage, expression-only baselines, and checkpoint-window
     ensembles, plus a per-checkpoint audit of SNPs with predicted L2 = 0
     (the ReLU count head outputs exactly 0);
   - `bootstrap_qtl_ci.py`: paired SNP-bootstrap CIs (SNPs resampled within
     held-out folds) for fold_macro, fold_macro Spearman, and
     fold_standardized_pooled, and for clipnet - ref_model differences;
   - `summarize_nonretraining.py`: `nonretraining_results/README.md`, summary
     CSVs, and epoch-trace plots.

`nonretraining_cpu.sh` skips sets whose GPU jobs have not finished, so rerun it
after they do.
