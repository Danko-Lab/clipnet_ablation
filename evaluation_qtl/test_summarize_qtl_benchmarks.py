import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from summarize_qtl_benchmarks import (
        aggregate_summary,
        compare_best_models,
        load_aggregate,
        load_fold_values,
        parse_summary_spec,
    )
except ImportError:
    from evaluation_qtl.summarize_qtl_benchmarks import (
        aggregate_summary,
        compare_best_models,
        load_aggregate,
        load_fold_values,
        parse_summary_spec,
    )


def example_summary():
    return pd.DataFrame(
        [
            {
                "epoch": 5,
                "aggregation": "fold_macro",
                "log_l2_pearson": 0.6,
                "fold_log_l2_pearson_median": 0.59,
                "fold_log_l2_pearson_iqr": 0.1,
                "fold_log_l2_pearson_min": 0.3,
                "n_folds": 9,
                "n_usable_folds": 9,
                "n_low_folds": 0,
                "low_fold_correlation_threshold": 0.2,
                "pred_log_l2_fold_mean_sd": 0.4,
                "pred_log_l2_fold_std_sd": 0.2,
            },
            {
                "epoch": 5,
                "aggregation": "fold",
                "fold": 1,
                "log_l2_pearson": 0.3,
            },
            {
                "epoch": 5,
                "aggregation": "fold",
                "fold": 2,
                "log_l2_pearson": 0.5,
            },
            {
                "epoch": 5,
                "aggregation": "fold",
                "fold": 3,
                "log_l2_pearson": 0.7,
            },
            {
                "epoch": 5,
                "aggregation": "fold_standardized_pooled",
                "log_l2_pearson": 0.58,
                "calibration_penalty": 0.12,
            },
            {
                "epoch": 5,
                "aggregation": "pooled_folds",
                "log_l2_pearson": 0.46,
            },
            {
                "epoch": 5,
                "aggregation": "fold0_ensemble",
                "log_l2_pearson": 0.48,
            },
            {
                "epoch": np.nan,
                "aggregation": "train_fold_selected_fold0_ensemble",
                "log_l2_pearson": 0.52,
                "selected_epoch": 5,
                "selection_metric": "fold_macro",
                "selection_log_l2_pearson": 0.6,
            },
            {
                "epoch": 5,
                "aggregation": "legacy_composite",
                "log_l2_pearson": 0.47,
            },
        ]
    )


def best_model_summary(fold_r_values):
    rows = [
        {
            "aggregation": "fold_macro",
            "log_l2_pearson": float(np.mean(fold_r_values)),
        }
    ]
    for fold_id, value in enumerate(fold_r_values, start=1):
        rows.append({"aggregation": "fold", "fold": fold_id, "log_l2_pearson": value})
    return pd.DataFrame(rows)


class SummarizeQtlBenchmarksTest(unittest.TestCase):
    def test_parses_labeled_path(self):
        label, path = parse_summary_spec("clipnet=/tmp/summary.csv")
        self.assertEqual(label, "clipnet")
        self.assertEqual(path, Path("/tmp/summary.csv"))

    def test_pivots_aggregation_rows(self):
        records = aggregate_summary(
            example_summary(),
            "clipnet",
            Path("/tmp/tiqtl/epoch_qtl_benchmark_summary.csv"),
        )
        self.assertEqual(len(records), 2)
        record = [item for item in records if item["epoch"] == 5][0]
        self.assertEqual(record["qtl"], "tiqtl")
        self.assertEqual(record["epoch"], 5)
        self.assertEqual(record["fold_macro_r"], 0.6)
        self.assertEqual(record["fold_standardized_pooled_r"], 0.58)
        self.assertEqual(record["pooled_folds_r"], 0.46)
        self.assertEqual(record["fold0_ensemble_r"], 0.48)
        self.assertEqual(record["legacy_composite_r"], 0.47)
        self.assertAlmostEqual(record["fold_mean_r"], 0.5)
        self.assertAlmostEqual(record["fold_sd_r"], 0.2)
        self.assertAlmostEqual(record["fold_sem_r"], 0.2 / np.sqrt(3))
        self.assertEqual(record["calibration_penalty"], 0.12)
        best_record = [item for item in records if np.isnan(item["epoch"])][0]
        self.assertEqual(best_record["train_fold_selected_fold0_ensemble_r"], 0.52)
        self.assertEqual(best_record["train_fold_selected_epoch"], 5)
        self.assertEqual(best_record["train_fold_selection_metric"], "fold_macro")
        self.assertEqual(best_record["train_fold_selection_log_l2_pearson"], 0.6)

    def test_calculates_missing_calibration_penalty(self):
        summary = example_summary().drop(columns="calibration_penalty")
        record = aggregate_summary(
            summary, "clipnet", Path("/tmp/summary.csv")
        )[0]
        self.assertAlmostEqual(record["calibration_penalty"], 0.12)

    def test_loads_multiple_inputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            first = root / "first.csv"
            second = root / "second.csv"
            example_summary().to_csv(first, index=False)
            second_summary = example_summary()
            second_summary["epoch"] = 10
            second_summary.to_csv(second, index=False)

            result = load_aggregate([f"a={first}", f"b={second}"])

            self.assertEqual(result["label"].tolist(), ["a", "a", "b"])
            self.assertEqual(result["epoch"].iloc[0], 5)
            self.assertTrue(pd.isna(result["epoch"].iloc[1]))
            self.assertEqual(result["epoch"].iloc[2], 10)
            self.assertTrue(np.isfinite(result["fold_macro_r"].dropna()).all())

    def test_load_fold_values_reads_best_model_folds(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "tiqtl"
            root.mkdir()
            path = root / "best_model_qtl_benchmark_summary.csv"
            best_model_summary([0.5, 0.6, 0.7]).to_csv(path, index=False)

            result = load_fold_values([f"clipnet={path}"])

            self.assertEqual(len(result), 3)
            self.assertEqual(set(result["label"]), {"clipnet"})
            self.assertEqual(set(result["qtl"]), {"tiqtl"})
            self.assertEqual(set(result["benchmark"]), {"best_model"})
            self.assertEqual(sorted(result["fold"]), [1, 2, 3])

    def test_compare_best_models_detects_consistent_difference(self):
        fold_values = pd.DataFrame(
            [
                {
                    "label": label,
                    "qtl": "tiqtl",
                    "benchmark": "best_model",
                    "epoch": np.nan,
                    "fold": fold,
                    "log_l2_pearson": r,
                }
                for fold, (r_a, r_b) in enumerate(
                    zip([0.6, 0.62, 0.58, 0.65, 0.6], [0.4, 0.38, 0.42, 0.45, 0.41]),
                    start=1,
                )
                for label, r in (("clipnet", r_a), ("ref_model", r_b))
            ]
        )

        comparison = compare_best_models(fold_values)

        self.assertEqual(len(comparison), 1)
        row = comparison.iloc[0]
        self.assertEqual(row["qtl"], "tiqtl")
        self.assertEqual({row["model_a"], row["model_b"]}, {"clipnet", "ref_model"})
        self.assertEqual(row["n_folds"], 5)
        self.assertGreater(row["mean_diff_r"], 0)
        self.assertLess(row["paired_t_pvalue"], 0.05)

    def test_compare_best_models_ignores_non_best_model_rows(self):
        fold_values = pd.DataFrame(
            [
                {
                    "label": "clipnet",
                    "qtl": "tiqtl",
                    "benchmark": "epoch",
                    "epoch": 5,
                    "fold": 1,
                    "log_l2_pearson": 0.5,
                },
                {
                    "label": "ref_model",
                    "qtl": "tiqtl",
                    "benchmark": "epoch",
                    "epoch": 5,
                    "fold": 1,
                    "log_l2_pearson": 0.4,
                },
            ]
        )

        comparison = compare_best_models(fold_values)

        self.assertTrue(comparison.empty)


if __name__ == "__main__":
    unittest.main()
