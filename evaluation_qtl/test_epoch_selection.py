import argparse
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import sys

import numpy as np
import pandas as pd

try:
    import benchmark_epoch_checkpoints as qtl_epochs
except ImportError:
    from evaluation_qtl import benchmark_epoch_checkpoints as qtl_epochs


class QtlEpochSelectionTest(unittest.TestCase):
    def test_parse_args_defaults_to_fold_mean_qtl_selection(self):
        argv = [
            "benchmark_epoch_checkpoints.py",
            "score",
            "model_root",
            "--qtl",
            "tiqtl",
            "--mode",
            "folds",
        ]
        with mock.patch.object(sys, "argv", argv):
            args = qtl_epochs.parse_args()

        self.assertEqual(args.qtl_selection_metric, "fold_mean")

    def test_default_selects_complete_epochs_only(self):
        args = argparse.Namespace(epochs=None, allow_missing_folds=False)
        checkpoints = {
            5: {1: "f1_e5", 2: "f2_e5"},
            10: {1: "f1_e10"},
            15: {1: "f1_e15", 2: "f2_e15"},
        }

        self.assertEqual(
            qtl_epochs.selected_epochs(args, checkpoints, [1, 2]),
            [5, 15],
        )

    def test_allow_missing_keeps_partial_epochs(self):
        args = argparse.Namespace(epochs=None, allow_missing_folds=True)
        checkpoints = {
            5: {1: "f1_e5", 2: "f2_e5"},
            10: {1: "f1_e10"},
        }

        self.assertEqual(
            qtl_epochs.selected_epochs(args, checkpoints, [1, 2]),
            [5, 10],
        )

    def test_requested_epochs_still_require_checkpoint_epoch(self):
        args = argparse.Namespace(epochs=[5, 20], allow_missing_folds=True)
        checkpoints = {5: {1: "f1_e5"}}

        with self.assertRaisesRegex(FileNotFoundError, "No checkpoints found"):
            qtl_epochs.selected_epochs(args, checkpoints, [1])

    def test_best_fold_epoch_scores_selects_best_fold_specific_epoch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            args = argparse.Namespace(
                mode="folds",
                predictions_root=root,
                qtl="tiqtl",
                model_root=Path("model"),
                run_name="run",
                experimental_l2_archive=None,
            )
            score_root = (
                root
                / "tiqtl"
                / "epoch_checkpoint_benchmark"
                / "run"
                / "folds"
                / "scores"
            )
            score_root.mkdir(parents=True)
            pd.DataFrame(
                {"expt": [1.0, 2.0, 3.0], "pred": [3.0, 2.0, 1.0]},
                index=["a", "b", "c"],
            ).to_csv(score_root / "epoch_005_fold_1_l2_scores.csv.gz")
            pd.DataFrame(
                {"expt": [1.0, 2.0, 3.0], "pred": [1.0, 2.0, 3.0]},
                index=["a", "b", "c"],
            ).to_csv(score_root / "epoch_010_fold_1_l2_scores.csv.gz")

            scores, rows = qtl_epochs.best_fold_epoch_scores(
                args, [5, 10], [1], ["a", "b", "c"]
            )

            self.assertEqual(list(scores), [1])
            self.assertEqual(scores[1]["selected_epoch"].iloc[0], 10)
            self.assertEqual(rows[0]["selected_epoch"], 10)
            self.assertEqual(rows[0]["aggregation"], "best_per_fold")

    def test_fold_selection_score_uses_fold_macro(self):
        args = argparse.Namespace(
            mode="folds",
            qtl_selection_metric="fold_macro",
            experimental_l2_archive=None,
        )
        fold_scores = {
            1: pd.DataFrame({"expt": [1.0, 2.0, 3.0], "pred": [1.0, 2.0, 3.0]}),
            2: pd.DataFrame({"expt": [1.0, 2.0, 3.0], "pred": [1.0, 2.0, 3.0]}),
        }

        self.assertAlmostEqual(
            qtl_epochs.fold_selection_score(args, 5, fold_scores),
            1.0,
            places=6,
        )

    def test_train_fold_selected_fold0_uses_training_selected_epoch(self):
        args = argparse.Namespace(
            mode="folds",
            qtl_selection_metric="fold_mean",
            experimental_l2_archive=None,
        )
        low = pd.DataFrame({"expt": [1.0, 2.0, 3.0], "pred": [3.0, 2.0, 1.0]})
        high = pd.DataFrame({"expt": [1.0, 2.0, 3.0], "pred": [1.0, 2.0, 3.0]})

        def fake_load(_args, epoch, _folds, _snps):
            return {1: high if epoch == 10 else low}

        def fake_fold0(_args, epoch, _fold_scores, *_rest):
            return {
                "aggregation": "fold0_ensemble",
                "epoch": epoch,
                "log_l2_pearson": -1.0,
            }

        with mock.patch.object(qtl_epochs, "load_fold_epoch_scores", fake_load):
            with mock.patch.object(qtl_epochs, "score_fold0_epoch_ensemble", fake_fold0):
                row = qtl_epochs.score_train_fold_selected_fold0_ensemble(
                    args, [5, 10], [1], ["a"], None, None, pd.DataFrame()
                )

        self.assertEqual(row["aggregation"], "train_fold_selected_fold0_ensemble")
        self.assertEqual(row["selected_epoch"], 10)
        self.assertEqual(row["selection_metric"], "fold_mean")


class QuantityShapeDecompositionTest(unittest.TestCase):
    def test_quantity_effect_is_unsigned_difference(self):
        result = qtl_epochs.quantity_effect([4.0, 10.0], [8.0, 10.0])
        self.assertTrue(np.allclose(result, [4.0, 0.0]))

    def test_shape_jsd_effect_is_zero_for_identical_shapes(self):
        result = qtl_epochs.shape_jsd_effect(
            np.array([[1.0, 1.0, 1.0, 1.0]]), np.array([[2.0, 2.0, 2.0, 2.0]])
        )
        self.assertAlmostEqual(result[0], 0.0, places=6)

    def test_shape_jsd_effect_is_positive_for_different_shapes(self):
        result = qtl_epochs.shape_jsd_effect(
            np.array([[1.0, 2.0, 3.0, 4.0]]), np.array([[4.0, 3.0, 2.0, 1.0]])
        )
        self.assertGreater(result[0], 0.0)

    def test_load_or_calculate_scores_adds_quantity_and_shape_columns(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pred_fp = root / "epoch_001_pred_per_snp_by_allele.joblib.gz"
            out_fp = root / "epoch_001_l2_scores.csv.gz"

            pred_tracks = {
                "rs1": [np.array([[1.0, 1.0, 1.0, 1.0]]), np.array([[2.0, 2.0, 2.0, 2.0]]), None],
                "rs2": [np.array([[1.0, 2.0, 3.0, 4.0]]), np.array([[4.0, 3.0, 2.0, 1.0]]), None],
            }
            pred_quantities = {
                "rs1": [np.array([4.0]), np.array([8.0]), None],
                "rs2": [np.array([10.0]), np.array([10.0]), None],
            }
            import joblib

            joblib.dump([pred_tracks, pred_quantities], pred_fp)

            expt_ref = pd.DataFrame(
                {0: [1.0, 1.0], 1: [1.0, 2.0], 2: [1.0, 3.0], 3: [1.0, 4.0]},
                index=["rs1", "rs2"],
            )
            expt_alt = pd.DataFrame(
                {0: [2.0, 4.0], 1: [2.0, 3.0], 2: [2.0, 2.0], 3: [2.0, 1.0]},
                index=["rs1", "rs2"],
            )
            qtl_coord = pd.DataFrame(
                {"snps": ["rs1", "rs2"], "chrom": ["chr1", "chr2"], "start": [100, 200]}
            )
            args = argparse.Namespace(experimental_l2_archive=None, skip_existing=False)

            scores = qtl_epochs.load_or_calculate_scores(
                args, out_fp, pred_fp, ["rs1", "rs2"], expt_ref, expt_alt, qtl_coord
            )

        self.assertTrue(np.allclose(scores["pred_quantity_effect"], [4.0, 0.0]))
        self.assertTrue(np.allclose(scores["expt_quantity_effect"], [4.0, 0.0]))
        self.assertAlmostEqual(scores.loc["rs1", "pred_shape_jsd"], 0.0, places=6)
        self.assertGreater(scores.loc["rs2", "pred_shape_jsd"], 0.0)
        self.assertAlmostEqual(
            scores.loc["rs1", "pred_shape_jsd"], scores.loc["rs1", "expt_shape_jsd"], places=6
        )

    def test_load_or_calculate_scores_handles_none_expt_tracks(self):
        # expt_ref/expt_alt are None when scoring against canonical archived
        # L2 targets (--experimental_l2_archive); pred-side columns must
        # still be computed and expt-side columns should be NaN, not crash.
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pred_fp = root / "epoch_001_pred_per_snp_by_allele.joblib.gz"
            out_fp = root / "epoch_001_l2_scores.csv.gz"

            pred_tracks = {
                "rs1": [np.array([[1.0, 1.0, 1.0, 1.0]]), np.array([[2.0, 2.0, 2.0, 2.0]]), None],
            }
            pred_quantities = {
                "rs1": [np.array([4.0]), np.array([8.0]), None],
            }
            import joblib

            joblib.dump([pred_tracks, pred_quantities], pred_fp)

            qtl_coord = pd.DataFrame({"snps": ["rs1"], "chrom": ["chr1"], "start": [100]})
            archive_targets = pd.Series({"rs1": 2.5})
            args = argparse.Namespace(experimental_l2_archive=None, skip_existing=False)
            with mock.patch.object(
                qtl_epochs, "experimental_l2_targets", return_value=archive_targets
            ):
                scores = qtl_epochs.load_or_calculate_scores(
                    args, out_fp, pred_fp, ["rs1"], None, None, qtl_coord
                )

        self.assertEqual(scores.loc["rs1", "expt"], 2.5)
        self.assertTrue(np.allclose(scores["pred_quantity_effect"], [4.0]))
        self.assertAlmostEqual(scores.loc["rs1", "pred_shape_jsd"], 0.0, places=6)
        self.assertTrue(np.isnan(scores.loc["rs1", "expt_quantity_effect"]))
        self.assertTrue(np.isnan(scores.loc["rs1", "expt_shape_jsd"]))


if __name__ == "__main__":
    unittest.main()
