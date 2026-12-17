#!/usr/bin/env python3

"""Compare composite QTL log-L2 Pearson correlations across labeled models.

A "composite" score stitches each held-out fold's own predictions together
with the remaining SNPs' ensemble (all-fold) predictions, and is the metric
this project's notebooks plot and its manuscript reports (see
``evaluation_qtl/README.md``). This script loads composite per-SNP scores
for two or more labeled models from whichever of three sources applies to
each:

- ``--published_archive LABEL=PATH``: the official ``qtl_analysis.tar.gz``
  from Zenodo record 10597358 (the CLIPNET manuscript's own archived scores).
- ``--headerless_composite LABEL=PATH``: a single file with no header and
  columns (snp, expt, pred), as deposited in ``qtl_metrics.tar`` (Zenodo
  record 14037356) for the reference-trained ablation model.
- ``--split_composite LABEL=ENSEMBLE_PATH:FOLD_DIR``: a
  ``benchmark_best_model.py``-style output tree, with one ensemble score CSV
  and a directory of ``best_model_fold_*_l2_scores.csv.gz`` files to stitch.

Because every model is scored against the same experimental SNP set, this
lets the correlations be compared with Williams' (1959) t-test for two
dependent, overlapping correlations that share one variable, using the
correlation between the two models' own predictions rather than assuming
independence. (Steiger's 1980 review of this problem recommends the
Williams-based statistic over his own asymptotic Z as better-calibrated;
that is the test implemented here, not Steiger's Z.)
"""

import argparse
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

try:
    from compare_published_qtl_scores import (
        ARCHIVE_NAMES,
        composite_scores,
        log_l2,
        read_archived_score,
    )
except ImportError:
    from evaluation_qtl.compare_published_qtl_scores import (
        ARCHIVE_NAMES,
        composite_scores,
        log_l2,
        read_archived_score,
    )


def parse_label_path(spec):
    if "=" not in spec:
        raise ValueError(f"Expected LABEL=PATH, got: {spec}")
    label, value = spec.split("=", 1)
    if not label or not value:
        raise ValueError(f"Invalid LABEL=PATH specification: {spec}")
    return label, value


def load_score_csv(path):
    score = pd.read_csv(path, index_col=0)
    required = {"expt", "pred"}
    missing = required - set(score.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if score.index.has_duplicates:
        raise ValueError(f"{path} contains duplicate SNP labels.")
    return score.loc[:, ["expt", "pred"]]


def load_published_archive_composite(path, qtl):
    names = ARCHIVE_NAMES[qtl]
    with tarfile.open(path, "r:gz") as archive:
        ensemble = read_archived_score(archive, names["ensemble"])
        folds = read_archived_score(archive, names["folds"])
    return composite_scores(ensemble, folds)


def load_headerless_composite(path):
    score = pd.read_csv(path, header=None, names=["snp", "expt", "pred"], index_col=0)
    if score.index.has_duplicates:
        raise ValueError(f"{path} contains duplicate SNP labels.")
    return score.loc[:, ["expt", "pred"]]


def load_split_composite(ensemble_path, fold_dir, fold_pattern="best_model_fold_*_l2_scores.csv.gz"):
    ensemble = load_score_csv(ensemble_path)
    fold_paths = sorted(Path(fold_dir).glob(fold_pattern))
    if not fold_paths:
        raise FileNotFoundError(
            f"No fold score files matching {fold_pattern!r} under {fold_dir}."
        )
    folds = pd.concat([load_score_csv(path) for path in fold_paths])
    if folds.index.has_duplicates:
        duplicates = folds.index[folds.index.duplicated()].unique()
        raise ValueError(
            f"Fold score files contain duplicate SNPs: {list(duplicates[:5])}."
        )
    return composite_scores(ensemble, folds)


def load_composites(args):
    composites = {}
    for spec in args.published_archive:
        label, path = parse_label_path(spec)
        composites[label] = load_published_archive_composite(Path(path), args.qtl)
    for spec in args.headerless_composite:
        label, path = parse_label_path(spec)
        composites[label] = load_headerless_composite(Path(path))
    for spec in args.split_composite:
        label, value = parse_label_path(spec)
        ensemble_path, fold_dir = value.split(":", 1)
        composites[label] = load_split_composite(Path(ensemble_path), Path(fold_dir))
    if len(composites) < 2:
        raise ValueError("At least two labeled model composites are required.")
    return composites


def align_composites(composites):
    """Intersect every composite's SNP index and verify the observed values
    agree across sources, returning per-label (expt_log, pred_log) series
    that all share an identical index."""
    labels = list(composites)
    shared = composites[labels[0]].index
    for label in labels[1:]:
        shared = shared.intersection(composites[label].index)
    if len(shared) < 4:
        raise ValueError("Fewer than four shared SNPs; cannot compare models.")

    reference_expt = log_l2(composites[labels[0]].loc[shared, "expt"])
    aligned = {}
    for label in labels:
        frame = composites[label].loc[shared]
        expt = log_l2(frame["expt"])
        mismatch = np.abs(np.asarray(expt) - np.asarray(reference_expt)).max()
        if mismatch > 1e-3:
            raise ValueError(
                f"{label}'s observed values disagree with {labels[0]}'s by up "
                f"to {mismatch:.4g} on shared SNPs; these composites do not "
                "score the same experimental targets."
            )
        aligned[label] = (
            pd.Series(expt, index=shared),
            pd.Series(log_l2(frame["pred"]), index=shared),
        )
    return aligned, shared


def williams_test(r_y1, r_y2, r_12, n):
    """Williams' (1959) t-test for two dependent, overlapping correlations
    that share one variable (here: observed log-L2 vs. each model's
    predicted log-L2, over the same SNPs)."""
    det = 1 - r_y1**2 - r_y2**2 - r_12**2 + 2 * r_y1 * r_y2 * r_12
    numerator = (r_y1 - r_y2) * np.sqrt((n - 1) * (1 + r_12))
    denominator = np.sqrt(
        2 * ((n - 1) / (n - 3)) * det + ((r_y1 + r_y2) ** 2 / 4) * (1 - r_12) ** 3
    )
    t_stat = numerator / denominator
    df = n - 3
    p_value = 2 * student_t.sf(abs(t_stat), df)
    return t_stat, df, p_value


def compare_composite_models(composites):
    aligned, shared = align_composites(composites)
    n = len(shared)
    labels = list(aligned)
    expt = aligned[labels[0]][0]
    preds = {label: pred for label, (_, pred) in aligned.items()}
    correlations = {label: expt.corr(preds[label]) for label in labels}

    table = pd.DataFrame(
        [{"label": label, "n": n, "log_l2_pearson": correlations[label]} for label in labels]
    )

    rows = []
    for i, label_a in enumerate(labels):
        for label_b in labels[i + 1 :]:
            r_cross = preds[label_a].corr(preds[label_b])
            t_stat, df, p_value = williams_test(
                correlations[label_a], correlations[label_b], r_cross, n
            )
            rows.append(
                {
                    "model_a": label_a,
                    "model_b": label_b,
                    "n": n,
                    "log_l2_pearson_a": correlations[label_a],
                    "log_l2_pearson_b": correlations[label_b],
                    "cross_model_pred_pearson": r_cross,
                    "diff": correlations[label_a] - correlations[label_b],
                    "williams_t_stat": t_stat,
                    "williams_df": df,
                    "williams_pvalue": p_value,
                }
            )
    return table, pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qtl", choices=("tiqtl", "diqtl"), required=True)
    parser.add_argument(
        "--published_archive",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Official qtl_analysis.tar.gz from Zenodo record 10597358, labeled via LABEL=PATH.",
    )
    parser.add_argument(
        "--headerless_composite",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="A single headerless (snp,expt,pred) composite score file, labeled via LABEL=PATH.",
    )
    parser.add_argument(
        "--split_composite",
        action="append",
        default=[],
        metavar="LABEL=ENSEMBLE_PATH:FOLD_DIR",
        help=(
            "A benchmark_best_model.py-style output: an ensemble score CSV "
            "and a directory of best_model_fold_*_l2_scores.csv.gz files, "
            "labeled via LABEL=ENSEMBLE_PATH:FOLD_DIR."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("qtl_composite_report"),
        help="Directory for the comparison table and Williams' test.",
    )
    parser.add_argument(
        "--output_prefix",
        default="qtl_composite",
        help="Prefix for generated output files.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    composites = load_composites(args)
    table, comparison = compare_composite_models(composites)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    table_path = args.output_dir / f"{args.output_prefix}_{args.qtl}_table.csv"
    table.to_csv(table_path, index=False, float_format="%.6g")
    print(f"Saved composite comparison table to {table_path}")
    print(table.to_string(index=False))

    comparison_path = args.output_dir / f"{args.output_prefix}_{args.qtl}_williams_test.csv"
    comparison.to_csv(comparison_path, index=False, float_format="%.6g")
    print(f"\nSaved Williams' paired test to {comparison_path}")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
