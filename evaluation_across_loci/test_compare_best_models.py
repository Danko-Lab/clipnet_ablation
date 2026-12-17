import tempfile
import unittest
from pathlib import Path

import pandas as pd

try:
    from compare_best_models import (
        compare_profile_pearson,
        load_best_models,
        parse_summary_spec,
        welch_t_test,
    )
except ImportError:
    from evaluation_across_loci.compare_best_models import (
        compare_profile_pearson,
        load_best_models,
        parse_summary_spec,
        welch_t_test,
    )


def best_model_row(n_loci=None, **overrides):
    row = {
        "checkpoint": "best_model",
        "n_models": 9,
        "profile_pearson_median": 0.75,
        "profile_pearson_mean": 0.72,
        "profile_pearson_std": 0.17,
        "profile_js_distance_median": 0.41,
        "profile_js_distance_mean": 0.42,
        "profile_js_distance_std": 0.08,
        "directionality_pearson": 0.80,
        "tss_pos_pearson": 0.74,
        "quantity_log_pearson": 0.74,
        "quantity_spearman": 0.73,
    }
    if n_loci is not None:
        row["n_loci"] = n_loci
    row.update(overrides)
    return pd.DataFrame([row])


class CompareBestModelsTest(unittest.TestCase):
    def test_parses_labeled_path(self):
        label, path = parse_summary_spec("clipnet=/tmp/clipnet_best.csv")
        self.assertEqual(label, "clipnet")
        self.assertEqual(path, Path("/tmp/clipnet_best.csv"))

    def test_falls_back_to_filename_stem(self):
        label, path = parse_summary_spec("/tmp/clipnet_best.csv")
        self.assertEqual(label, "clipnet_best")

    def test_load_best_models_builds_one_row_per_label(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            clipnet_path = root / "clipnet_best.csv"
            ref_path = root / "ref_best.csv"
            best_model_row().to_csv(clipnet_path, index=False)
            best_model_row(profile_pearson_mean=0.70).to_csv(ref_path, index=False)

            table = load_best_models([f"clipnet={clipnet_path}", f"ref_model={ref_path}"])

            self.assertEqual(list(table["label"]), ["clipnet", "ref_model"])
            self.assertAlmostEqual(
                table.loc[table["label"] == "ref_model", "profile_pearson_mean"].iloc[0],
                0.70,
            )

    def test_load_best_models_rejects_duplicate_labels(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "clipnet_best.csv"
            best_model_row().to_csv(path, index=False)

            with self.assertRaises(ValueError):
                load_best_models([f"clipnet={path}", f"clipnet={path}"])

    def test_compare_profile_pearson_returns_empty_without_n_loci(self):
        table = pd.concat(
            [best_model_row().assign(label="clipnet"), best_model_row().assign(label="ref_model")],
            ignore_index=True,
        )

        self.assertTrue(compare_profile_pearson(table).empty)

    def test_compare_profile_pearson_detects_large_difference(self):
        table = pd.concat(
            [
                best_model_row(n_loci=5000, profile_pearson_mean=0.75).assign(
                    label="clipnet"
                ),
                best_model_row(n_loci=5000, profile_pearson_mean=0.60).assign(
                    label="ref_model"
                ),
            ],
            ignore_index=True,
        )

        comparison = compare_profile_pearson(table)

        self.assertEqual(len(comparison), 1)
        row = comparison.iloc[0]
        self.assertAlmostEqual(row["mean_diff"], 0.15)
        self.assertLess(row["welch_t_pvalue"], 0.05)

    def test_welch_t_test_handles_identical_means(self):
        t_stat, p_value = welch_t_test(0.7, 0.1, 100, 0.7, 0.1, 100)
        self.assertAlmostEqual(t_stat, 0.0)
        self.assertAlmostEqual(p_value, 1.0)


if __name__ == "__main__":
    unittest.main()
