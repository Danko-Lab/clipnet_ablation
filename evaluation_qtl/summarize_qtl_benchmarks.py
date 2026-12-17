#!/usr/bin/env python3

"""Aggregate QTL benchmark summaries and plot model/epoch comparisons.

Inputs may be supplied as paths or as LABEL=PATH pairs. The script reads the
existing benchmark summary CSVs; it does not rerun prediction or scoring.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


AGGREGATION_COLUMNS = {
    "fold_macro": "fold_macro_r",
    "fold_standardized_pooled": "fold_standardized_pooled_r",
    "pooled_folds": "pooled_folds_r",
    "fold0_ensemble": "fold0_ensemble_r",
    "legacy_composite": "legacy_composite_r",
    "ensemble": "ensemble_r",
    "best_per_fold_fold_macro": "best_per_fold_fold_macro_r",
    "best_per_fold_fold_standardized_pooled": "best_per_fold_fold_standardized_pooled_r",
    "best_per_fold_pooled": "best_per_fold_pooled_r",
    "best_per_fold_fold0_ensemble": "best_per_fold_fold0_ensemble_r",
    "best_per_fold_legacy_composite": "best_per_fold_legacy_composite_r",
    "train_fold_selected_fold0_ensemble": "train_fold_selected_fold0_ensemble_r",
}
DIAGNOSTIC_COLUMNS = (
    "fold_log_l2_pearson_median",
    "fold_log_l2_pearson_iqr",
    "fold_log_l2_pearson_min",
    "n_folds",
    "n_usable_folds",
    "n_low_folds",
    "low_fold_correlation_threshold",
    "pred_log_l2_fold_mean_sd",
    "pred_log_l2_fold_std_sd",
)
SELECTION_COLUMNS = (
    "selected_epoch",
    "selection_metric",
    "selection_log_l2_pearson",
)
FOLD_SUMMARY_COLUMNS = (
    "fold_mean_r",
    "fold_sd_r",
    "fold_sem_r",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "summaries",
        nargs="+",
        help="Benchmark summary CSV paths, optionally written as LABEL=PATH.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("qtl_benchmark_report"),
        help="Directory for the aggregate table and plots.",
    )
    parser.add_argument(
        "--output_prefix",
        default="qtl_benchmark",
        help="Prefix for generated output files.",
    )
    parser.add_argument(
        "--title",
        default="QTL benchmark comparison",
        help="Figure title.",
    )
    parser.add_argument(
        "--no_plots",
        action="store_true",
        help="Write the aggregate table without importing Matplotlib.",
    )
    parser.add_argument(
        "--no_stats",
        action="store_true",
        help=(
            "Skip the best-checkpoint model comparison table "
            "(paired test across matched folds)."
        ),
    )
    return parser.parse_args()


def default_label(path):
    parent = path.parent
    if parent.name == "folds":
        parent = parent.parent
    return parent.name or path.stem


def parse_summary_spec(spec):
    if "=" in spec:
        label, path = spec.split("=", 1)
        if not label or not path:
            raise ValueError(f"Invalid LABEL=PATH summary specification: {spec}")
        return label, Path(path)
    path = Path(spec)
    return default_label(path), path


def infer_qtl(path):
    for part in reversed(path.parts):
        normalized = part.lower().replace("-", "").replace("_", "")
        if normalized in {"tiqtl", "tiqtls"}:
            return "tiqtl"
        if normalized in {"diqtl", "diqtls"}:
            return "diqtl"
    return ""


def infer_benchmark(path):
    name = path.name
    if name.startswith("epoch_"):
        return "epoch"
    if name.startswith("best_model_"):
        return "best_model"
    if name.startswith("published_clipnet_"):
        return "published_clipnet"
    return re.sub(r"_qtl_benchmark_summary.*$", "", path.stem)


def first_aggregation(group, aggregation):
    rows = group[group["aggregation"] == aggregation]
    if rows.empty:
        return None
    return rows.iloc[-1]


def fold_summary(group):
    folds = group[group["aggregation"] == "fold"].copy()
    if folds.empty:
        return {column: np.nan for column in FOLD_SUMMARY_COLUMNS}

    values = pd.to_numeric(folds["log_l2_pearson"], errors="coerce")
    values = values[np.isfinite(values)]
    if values.empty:
        return {column: np.nan for column in FOLD_SUMMARY_COLUMNS}

    sd = values.std(ddof=1) if len(values) > 1 else np.nan
    sem = sd / np.sqrt(len(values)) if len(values) > 1 else np.nan
    return {
        "fold_mean_r": values.mean(),
        "fold_sd_r": sd,
        "fold_sem_r": sem,
    }


def aggregate_summary(summary, label, path):
    required = {"aggregation", "log_l2_pearson"}
    missing = required - set(summary.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    if "epoch" in summary.columns and summary["epoch"].notna().any():
        grouped = summary.groupby("epoch", dropna=False, sort=True)
    else:
        grouped = [(np.nan, summary)]

    records = []
    for epoch, group in grouped:
        record = {
            "label": label,
            "qtl": infer_qtl(path),
            "benchmark": infer_benchmark(path),
            "checkpoint": (
                group["checkpoint"].dropna().iloc[-1]
                if "checkpoint" in group and group["checkpoint"].notna().any()
                else ("epoch" if pd.notna(epoch) else infer_benchmark(path))
            ),
            "epoch": int(epoch) if pd.notna(epoch) else np.nan,
            "source_file": str(path),
        }
        for aggregation, output_column in AGGREGATION_COLUMNS.items():
            row = first_aggregation(group, aggregation)
            record[output_column] = (
                row["log_l2_pearson"] if row is not None else np.nan
            )
        selected = first_aggregation(group, "train_fold_selected_fold0_ensemble")
        for column in SELECTION_COLUMNS:
            record[f"train_fold_{column}"] = (
                selected[column]
                if selected is not None and column in selected.index
                else np.nan
            )
        record.update(fold_summary(group))

        macro = first_aggregation(group, "fold_macro")
        standardized = first_aggregation(group, "fold_standardized_pooled")
        for column in DIAGNOSTIC_COLUMNS:
            record[column] = (
                macro[column]
                if macro is not None and column in macro.index
                else np.nan
            )
        record["calibration_penalty"] = (
            standardized["calibration_penalty"]
            if standardized is not None
            and "calibration_penalty" in standardized.index
            else (
                record["fold_standardized_pooled_r"] - record["pooled_folds_r"]
                if pd.notna(record["fold_standardized_pooled_r"])
                and pd.notna(record["pooled_folds_r"])
                else np.nan
            )
        )
        records.append(record)
    return records


def load_aggregate(specs):
    records = []
    seen_labels = set()
    for spec in specs:
        label, path = parse_summary_spec(spec)
        if not path.exists():
            raise FileNotFoundError(f"Benchmark summary does not exist: {path}")
        key = (label, str(path))
        if key in seen_labels:
            raise ValueError(f"Duplicate benchmark input: {label}={path}")
        seen_labels.add(key)
        records.extend(aggregate_summary(pd.read_csv(path), label, path))

    result = pd.DataFrame(records)
    return result.sort_values(
        ["qtl", "benchmark", "label", "epoch"], na_position="last"
    ).reset_index(drop=True)


def extract_fold_values(summary, label, path):
    required = {"aggregation", "log_l2_pearson"}
    missing = required - set(summary.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    folds = summary[summary["aggregation"] == "fold"]
    if folds.empty or "fold" not in folds.columns:
        return []

    records = []
    for _, row in folds.iterrows():
        value = row["log_l2_pearson"]
        if pd.isna(value) or pd.isna(row["fold"]):
            continue
        records.append(
            {
                "label": label,
                "qtl": infer_qtl(path),
                "benchmark": infer_benchmark(path),
                "epoch": (
                    int(row["epoch"])
                    if "epoch" in row.index and pd.notna(row["epoch"])
                    else np.nan
                ),
                "fold": row["fold"],
                "log_l2_pearson": float(value),
            }
        )
    return records


def load_fold_values(specs):
    records = []
    for spec in specs:
        label, path = parse_summary_spec(spec)
        if not path.exists():
            raise FileNotFoundError(f"Benchmark summary does not exist: {path}")
        records.extend(extract_fold_values(pd.read_csv(path), label, path))
    return pd.DataFrame(
        records, columns=["label", "qtl", "benchmark", "epoch", "fold", "log_l2_pearson"]
    )


def fisher_z(r):
    return np.arctanh(np.clip(np.asarray(r, dtype=float), -0.999999, 0.999999))


def compare_best_models(fold_values):
    """Pairwise paired-t-test comparison of best-checkpoint QTL performance.

    Compares per-fold log-L2 Pearson correlations (Fisher z-transformed)
    between every pair of labels present in the best-model benchmark, matched
    by fold so each model is scored on the same held-out fold.
    """
    from scipy import stats

    best = fold_values[fold_values["benchmark"] == "best_model"]
    if best.empty:
        return pd.DataFrame()

    rows = []
    for qtl, qtl_group in best.groupby("qtl", sort=False):
        pivot = qtl_group.pivot_table(
            index="fold", columns="label", values="log_l2_pearson"
        )
        labels = list(pivot.columns)
        for i, label_a in enumerate(labels):
            for label_b in labels[i + 1 :]:
                paired = pivot[[label_a, label_b]].dropna()
                if len(paired) < 2:
                    continue
                t_stat, p_value = stats.ttest_rel(
                    fisher_z(paired[label_a]), fisher_z(paired[label_b])
                )
                rows.append(
                    {
                        "qtl": qtl,
                        "model_a": label_a,
                        "model_b": label_b,
                        "n_folds": len(paired),
                        "mean_r_a": paired[label_a].mean(),
                        "mean_r_b": paired[label_b].mean(),
                        "mean_diff_r": (paired[label_a] - paired[label_b]).mean(),
                        "paired_t_stat": t_stat,
                        "paired_t_pvalue": p_value,
                    }
                )
    return pd.DataFrame(rows)


def import_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Plotting requires Matplotlib. Install it or rerun with --no_plots."
        ) from exc
    return plt


def save_figure(fig, output_dir, stem):
    for extension in ("png", "pdf"):
        fig.savefig(
            output_dir / f"{stem}.{extension}",
            dpi=200,
            bbox_inches="tight",
        )


def plot_best_models(data, output_dir, prefix, title, plt):
    best = data[data["epoch"].isna()].copy()
    if best.empty:
        return []

    metrics = [
        ("fold_macro_r", "Fold macro"),
        ("fold_standardized_pooled_r", "Fold-standardized"),
        ("pooled_folds_r", "Pooled folds"),
        ("fold0_ensemble_r", "Fold 0 ensemble"),
        ("train_fold_selected_fold0_ensemble_r", "Train-selected fold 0"),
        ("legacy_composite_r", "Legacy composite"),
        ("best_per_fold_legacy_composite_r", "Best-per-fold composite"),
    ]
    x = np.arange(len(best))
    width = 0.15
    center = (len(metrics) - 1) / 2
    fig, axis = plt.subplots(figsize=(max(8, len(best) * 1.25), 4.8))
    for index, (column, display) in enumerate(metrics):
        if column not in best:
            continue
        axis.bar(
            x + (index - center) * width,
            best[column],
            width,
            label=display,
        )
    axis.set_xticks(x, best["label"], rotation=30, ha="right")
    axis.set_ylabel("Log-L2 Pearson correlation")
    axis.set_title(f"{title}: best checkpoints")
    axis.axhline(0, color="black", linewidth=0.7)
    axis.legend(frameon=False, ncol=2)
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    stem = f"{prefix}_best_models"
    save_figure(fig, output_dir, stem)
    plt.close(fig)
    return [stem]


def plot_epochs(data, output_dir, prefix, title, plt):
    epochs = data[data["epoch"].notna()].copy()
    if epochs.empty:
        return []

    plots = [
        (
            "fold0_ensemble",
            "fold0_ensemble_r",
            "Held-out fold-0 ensemble log-L2 Pearson",
            "Fold 0 ensemble",
            False,
        ),
        (
            "legacy_composite",
            "legacy_composite_r",
            "Legacy composite log-L2 Pearson",
            "Legacy composite",
            False,
        ),
        (
            "fold_macro",
            "fold_macro_r",
            "Fold macro log-L2 Pearson",
            "Fold macro",
            False,
        ),
        (
            "fold_mean",
            "fold_mean_r",
            "Mean fold log-L2 Pearson",
            "Fold mean +/- SEM",
            True,
        ),
    ]
    stems = []
    for stem_suffix, column, ylabel, display, use_errorbar in plots:
        if column not in epochs or epochs[column].isna().all():
            continue
        fig, axis = plt.subplots(figsize=(8.5, 4.8))
        for label, group in epochs.groupby("label", sort=False):
            group = group.sort_values("epoch")
            if use_errorbar:
                finite = group[
                    group[["epoch", column]].notna().all(axis=1)
                ].copy()
                if finite.empty:
                    continue
                line = axis.plot(
                    finite["epoch"],
                    finite[column],
                    marker="o",
                    label=label,
                )[0]
                sem = pd.to_numeric(finite["fold_sem_r"], errors="coerce")
                sem_finite = np.isfinite(sem)
                if sem_finite.sum() >= 2:
                    x = finite.loc[sem_finite, "epoch"].to_numpy(dtype=float)
                    y = finite.loc[sem_finite, column].to_numpy(dtype=float)
                    yerr = sem.loc[sem_finite].to_numpy(dtype=float)
                    dense_x = np.linspace(x.min(), x.max(), max(200, len(x) * 20))
                    dense_y = np.interp(dense_x, x, y)
                    dense_yerr = np.interp(dense_x, x, yerr)
                    axis.fill_between(
                        dense_x,
                        dense_y - dense_yerr,
                        dense_y + dense_yerr,
                        color=line.get_color(),
                        alpha=0.18,
                        linewidth=0,
                    )
            else:
                axis.plot(
                    group["epoch"],
                    group[column],
                    marker="o",
                    label=label,
                )
        axis.set_ylabel(ylabel)
        axis.set_title(f"{title}: {display} by training epoch")
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)
        fig.tight_layout()
        stem = f"{prefix}_epochs_{stem_suffix}"
        save_figure(fig, output_dir, stem)
        plt.close(fig)
        stems.append(stem)
    return stems


def plot_calibration(data, output_dir, prefix, title, plt):
    usable = data[data["fold_macro_r"].notna()].copy()
    if usable.empty:
        return []
    usable["display"] = usable["label"]
    has_epoch = usable["epoch"].notna()
    usable.loc[has_epoch, "display"] = (
        usable.loc[has_epoch, "label"]
        + " e"
        + usable.loc[has_epoch, "epoch"].astype(int).astype(str)
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, max(4.5, len(usable) * 0.32)))
    y = np.arange(len(usable))
    axes[0].errorbar(
        usable["fold_macro_r"],
        y,
        xerr=usable["fold_log_l2_pearson_iqr"] / 2,
        fmt="o",
        capsize=3,
    )
    axes[0].scatter(
        usable["fold_log_l2_pearson_min"],
        y,
        marker="|",
        s=100,
        label="Fold minimum",
    )
    axes[0].set_yticks(y, usable["display"])
    axes[0].set_xlabel("Fold macro correlation (IQR / minimum)")
    axes[0].legend(frameon=False)

    axes[1].scatter(
        usable["pred_log_l2_fold_mean_sd"],
        usable["calibration_penalty"],
    )
    for _, row in usable.iterrows():
        axes[1].annotate(
            row["display"],
            (row["pred_log_l2_fold_mean_sd"], row["calibration_penalty"]),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=8,
        )
    axes[1].set_xlabel("Across-fold SD of predicted log-L2 means")
    axes[1].set_ylabel("Calibration penalty")
    axes[1].axhline(0, color="black", linewidth=0.7)
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.suptitle(f"{title}: fold stability and calibration")
    fig.tight_layout()
    stem = f"{prefix}_calibration"
    save_figure(fig, output_dir, stem)
    plt.close(fig)
    return [stem]


def main():
    args = parse_args()
    data = load_aggregate(args.summaries)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table_path = args.output_dir / f"{args.output_prefix}_stats.csv"
    data.to_csv(table_path, index=False, float_format="%.6g")
    print(f"Saved aggregate statistics to {table_path}")

    if not args.no_stats:
        fold_values = load_fold_values(args.summaries)
        try:
            comparison = compare_best_models(fold_values)
        except ImportError:
            print(
                "Skipping best-checkpoint model comparison: SciPy is required "
                "(rerun with --no_stats to silence this)."
            )
            comparison = pd.DataFrame()
        if not comparison.empty:
            comparison_path = (
                args.output_dir / f"{args.output_prefix}_best_model_comparison.csv"
            )
            comparison.to_csv(comparison_path, index=False, float_format="%.6g")
            print(f"Saved best-checkpoint model comparison to {comparison_path}")
            print(comparison.to_string(index=False))

    if args.no_plots:
        return
    plt = import_pyplot()
    stems = []
    qtl_values = [value for value in data["qtl"].drop_duplicates()]
    for qtl in qtl_values:
        subset = data[data["qtl"] == qtl]
        suffix = f"_{qtl}" if qtl else ""
        plot_prefix = f"{args.output_prefix}{suffix}"
        plot_title = f"{args.title} ({qtl})" if qtl else args.title
        stems.extend(
            plot_best_models(
                subset, args.output_dir, plot_prefix, plot_title, plt
            )
        )
        stems.extend(
            plot_epochs(subset, args.output_dir, plot_prefix, plot_title, plt)
        )
        stems.extend(
            plot_calibration(
                subset, args.output_dir, plot_prefix, plot_title, plt
            )
        )
    if stems:
        print(
            "Saved plots: "
            + ", ".join(str(args.output_dir / f"{stem}.png") for stem in stems)
        )
    else:
        print("No plottable fold-calibrated rows were found.")


if __name__ == "__main__":
    main()
