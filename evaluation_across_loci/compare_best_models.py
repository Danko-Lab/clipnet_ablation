#!/usr/bin/env python3

"""Compare across-loci best-model performance for CLIPNET, mean, and ref models.

Reads the aggregate summary CSVs written by ``evaluate_best_model.py`` (one
row per model, labeled via LABEL=PATH) and writes a small side-by-side
comparison table. If every input reports ``n_loci``, also runs an approximate
Welch's t-test on ``profile_pearson`` between each pair of models. The
per-locus profile_pearson values are actually paired across models (same
held-out loci), but the aggregate CSVs only retain the mean/std/n, so the
test here is an unpaired approximation and will be conservative relative to
the true paired test.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind_from_stats

METRIC_COLUMNS = (
    "profile_pearson_median",
    "profile_pearson_mean",
    "profile_pearson_std",
    "profile_js_distance_median",
    "profile_js_distance_mean",
    "profile_js_distance_std",
    "directionality_pearson",
    "tss_pos_pearson",
    "quantity_log_pearson",
    "quantity_spearman",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "summaries",
        nargs="+",
        help="Best-model summary CSV paths, optionally written as LABEL=PATH.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("across_loci_report"),
        help="Directory for the comparison table and significance test.",
    )
    parser.add_argument(
        "--output_prefix",
        default="across_loci_best_model",
        help="Prefix for generated output files.",
    )
    parser.add_argument(
        "--no_stats",
        action="store_true",
        help="Skip the profile_pearson significance test.",
    )
    return parser.parse_args()


def parse_summary_spec(spec):
    if "=" in spec:
        label, path = spec.split("=", 1)
        if not label or not path:
            raise ValueError(f"Invalid LABEL=PATH summary specification: {spec}")
        return label, Path(path)
    path = Path(spec)
    return path.stem, path


def load_best_models(specs):
    rows = []
    seen = set()
    for spec in specs:
        label, path = parse_summary_spec(spec)
        if not path.exists():
            raise FileNotFoundError(f"Summary does not exist: {path}")
        if label in seen:
            raise ValueError(f"Duplicate label: {label}")
        seen.add(label)
        summary = pd.read_csv(path)
        row = summary.iloc[-1].to_dict()
        row["label"] = label
        rows.append(row)

    table = pd.DataFrame(rows)
    leading = [c for c in ("label", "n_models", "n_loci") if c in table.columns]
    metrics = [c for c in METRIC_COLUMNS if c in table.columns]
    return table[leading + metrics]


def welch_t_test(mean_a, std_a, n_a, mean_b, std_b, n_b):
    if std_a == 0 and std_b == 0 or n_a < 2 or n_b < 2:
        return np.nan, np.nan
    result = ttest_ind_from_stats(
        mean_a, std_a, n_a, mean_b, std_b, n_b, equal_var=False
    )
    return result.statistic, result.pvalue


def compare_profile_pearson(table):
    if "n_loci" not in table.columns or table["n_loci"].isna().any():
        return pd.DataFrame()

    rows = []
    labels = list(table["label"])
    for i, label_a in enumerate(labels):
        for label_b in labels[i + 1 :]:
            a = table[table["label"] == label_a].iloc[0]
            b = table[table["label"] == label_b].iloc[0]
            t_stat, p_value = welch_t_test(
                a["profile_pearson_mean"],
                a["profile_pearson_std"],
                a["n_loci"],
                b["profile_pearson_mean"],
                b["profile_pearson_std"],
                b["n_loci"],
            )
            rows.append(
                {
                    "model_a": label_a,
                    "model_b": label_b,
                    "n_loci_a": a["n_loci"],
                    "n_loci_b": b["n_loci"],
                    "mean_profile_pearson_a": a["profile_pearson_mean"],
                    "mean_profile_pearson_b": b["profile_pearson_mean"],
                    "mean_diff": a["profile_pearson_mean"] - b["profile_pearson_mean"],
                    "welch_t_stat": t_stat,
                    "welch_t_pvalue": p_value,
                }
            )
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    table = load_best_models(args.summaries)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    table_path = args.output_dir / f"{args.output_prefix}_table.csv"
    table.to_csv(table_path, index=False, float_format="%.6g")
    print(f"Saved across-loci best-model comparison table to {table_path}")
    print(table.to_string(index=False))

    if args.no_stats:
        return

    comparison = compare_profile_pearson(table)
    if comparison.empty:
        print(
            "\nSkipping profile_pearson significance test: inputs are missing "
            "n_loci (rerun evaluate_best_model.py to include it, or pass "
            "--no_stats to silence this)."
        )
        return

    comparison_path = (
        args.output_dir / f"{args.output_prefix}_profile_pearson_ttest.csv"
    )
    comparison.to_csv(comparison_path, index=False, float_format="%.6g")
    print(f"\nSaved profile Pearson significance test to {comparison_path}")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
