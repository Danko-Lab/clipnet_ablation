import gzip
import io
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from compare_composite_qtl_models import (
        align_composites,
        compare_composite_models,
        load_headerless_composite,
        load_published_archive_composite,
        load_split_composite,
        parse_label_path,
        williams_test,
    )
except ImportError:
    from evaluation_qtl.compare_composite_qtl_models import (
        align_composites,
        compare_composite_models,
        load_headerless_composite,
        load_published_archive_composite,
        load_split_composite,
        parse_label_path,
        williams_test,
    )


def make_composite(n, seed, expt=None):
    rng = np.random.default_rng(seed)
    if expt is None:
        expt = rng.uniform(0.1, 5.0, size=n)
    pred = expt * rng.uniform(0.8, 1.2, size=n) + rng.normal(0, 0.05, size=n)
    index = [f"rs{i}" for i in range(n)]
    return pd.DataFrame({"expt": expt, "pred": np.abs(pred)}, index=index)


class ParseLabelPathTest(unittest.TestCase):
    def test_parses_label_and_path(self):
        label, path = parse_label_path("clipnet=/tmp/a.csv")
        self.assertEqual(label, "clipnet")
        self.assertEqual(path, "/tmp/a.csv")

    def test_rejects_missing_equals(self):
        with self.assertRaises(ValueError):
            parse_label_path("/tmp/a.csv")


class WilliamsTestTest(unittest.TestCase):
    def test_identical_correlations_give_zero_statistic(self):
        t_stat, df, p_value = williams_test(0.5, 0.5, 0.3, 100)
        self.assertAlmostEqual(t_stat, 0.0)
        self.assertEqual(df, 97)
        self.assertAlmostEqual(p_value, 1.0)

    def test_matches_known_reference_value(self):
        # Cross-checked against a manual Williams (1959) computation.
        t_stat, df, p_value = williams_test(0.4769, 0.3725, 0.3074, 2057)
        self.assertAlmostEqual(t_stat, 4.646, places=2)
        self.assertEqual(df, 2054)
        self.assertLess(p_value, 1e-5)


class LoadHeaderlessCompositeTest(unittest.TestCase):
    def test_reads_snp_expt_pred_without_header(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "scores.csv.gz"
            pd.DataFrame(
                {"expt": [0.5, 1.2], "pred": [0.6, 1.1]}, index=["rs1", "rs2"]
            ).to_csv(path, header=False)

            composite = load_headerless_composite(path)

            self.assertEqual(list(composite.index), ["rs1", "rs2"])
            self.assertEqual(list(composite.columns), ["expt", "pred"])

    def test_rejects_duplicate_snps(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "scores.csv.gz"
            pd.DataFrame(
                {"expt": [0.5, 1.2], "pred": [0.6, 1.1]}, index=["rs1", "rs1"]
            ).to_csv(path, header=False)

            with self.assertRaises(ValueError):
                load_headerless_composite(path)


class LoadSplitCompositeTest(unittest.TestCase):
    def test_stitches_folds_with_ensemble_remainder(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fold_dir = root / "folds"
            fold_dir.mkdir()

            pd.DataFrame(
                {"expt": [1.0, 2.0, 3.0], "pred": [1.1, 2.1, 3.1]},
                index=["rs1", "rs2", "rs3"],
            ).to_csv(root / "best_model_l2_scores.csv.gz")
            pd.DataFrame(
                {"expt": [1.0], "pred": [9.9]}, index=["rs1"]
            ).to_csv(fold_dir / "best_model_fold_1_l2_scores.csv.gz")

            composite = load_split_composite(
                root / "best_model_l2_scores.csv.gz", fold_dir
            )

            self.assertEqual(sorted(composite.index), ["rs1", "rs2", "rs3"])
            self.assertEqual(composite.loc["rs1", "pred"], 9.9)
            self.assertEqual(composite.loc["rs2", "pred"], 2.1)

    def test_raises_without_fold_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pd.DataFrame({"expt": [1.0], "pred": [1.1]}, index=["rs1"]).to_csv(
                root / "best_model_l2_scores.csv.gz"
            )

            with self.assertRaises(FileNotFoundError):
                load_split_composite(root / "best_model_l2_scores.csv.gz", root / "folds")


class LoadPublishedArchiveCompositeTest(unittest.TestCase):
    def test_stitches_ensemble_and_folds_from_archive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            archive_path = Path(tmpdir) / "qtl_analysis.tar.gz"
            ensemble_bytes = gzip.compress(
                b",expt,pred\nrs1,1.0,1.1\nrs2,2.0,2.1\n"
            )
            fold_bytes = gzip.compress(b",expt,pred\nrs1,1.0,9.9\n")
            with tarfile.open(archive_path, "w:gz") as archive:
                for name, contents in (
                    ("qtl_analysis/tiqtls_ensemble_l2_scores.csv.gz", ensemble_bytes),
                    (
                        "qtl_analysis/tiqtls_individual_folds_l2_scores.csv.gz",
                        fold_bytes,
                    ),
                ):
                    info = tarfile.TarInfo(name)
                    info.size = len(contents)
                    archive.addfile(info, io.BytesIO(contents))

            composite = load_published_archive_composite(archive_path, "tiqtl")

            self.assertEqual(sorted(composite.index), ["rs1", "rs2"])
            self.assertEqual(composite.loc["rs1", "pred"], 9.9)
            self.assertEqual(composite.loc["rs2", "pred"], 2.1)


class AlignCompositesTest(unittest.TestCase):
    def test_raises_when_observed_values_disagree(self):
        a = pd.DataFrame({"expt": [1.0, 2.0], "pred": [1.0, 2.0]}, index=["rs1", "rs2"])
        b = pd.DataFrame({"expt": [1.0, 5.0], "pred": [1.0, 2.0]}, index=["rs1", "rs2"])

        with self.assertRaises(ValueError):
            align_composites({"a": a, "b": b})

    def test_aligns_on_shared_snps_only(self):
        a = pd.DataFrame(
            {"expt": [1.0, 2.0, 3.0, 4.0, 5.0], "pred": [1.0, 2.0, 3.0, 4.0, 5.0]},
            index=["rs1", "rs2", "rs3", "rs4", "rs5"],
        )
        b = pd.DataFrame(
            {"expt": [1.0, 2.0, 3.0, 4.0], "pred": [1.0, 2.0, 3.0, 4.0]},
            index=["rs1", "rs2", "rs3", "rs4"],
        )

        _, shared = align_composites({"a": a, "b": b})

        self.assertEqual(sorted(shared), ["rs1", "rs2", "rs3", "rs4"])


class CompareCompositeModelsTest(unittest.TestCase):
    def test_detects_a_clear_difference_between_models(self):
        n = 500
        expt = np.random.default_rng(0).uniform(0.1, 5.0, size=n)
        good = make_composite(n, seed=1, expt=expt)
        bad = make_composite(n, seed=2, expt=expt)
        bad["pred"] = bad["pred"] + np.random.default_rng(3).uniform(2, 6, size=n)

        table, comparison = compare_composite_models({"good": good, "bad": bad})

        self.assertEqual(set(table["label"]), {"good", "bad"})
        row = comparison.iloc[0]
        good_r = table.loc[table["label"] == "good", "log_l2_pearson"].iloc[0]
        bad_r = table.loc[table["label"] == "bad", "log_l2_pearson"].iloc[0]
        self.assertGreater(good_r, bad_r)
        self.assertLess(row["williams_pvalue"], 0.05)

    def test_single_model_yields_no_pairwise_comparisons(self):
        a = pd.DataFrame(
            {"expt": [1.0, 2.0, 3.0, 4.0], "pred": [1.0, 2.0, 3.0, 4.0]},
            index=["rs1", "rs2", "rs3", "rs4"],
        )

        table, comparison = compare_composite_models({"a": a})

        self.assertEqual(len(table), 1)
        self.assertTrue(comparison.empty)


if __name__ == "__main__":
    unittest.main()
