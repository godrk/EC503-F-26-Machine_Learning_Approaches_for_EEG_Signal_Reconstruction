#!/usr/bin/env python3
"""Ridge regression for EEG spatial reconstruction.

Spatial reconstruction: six neighboring channels predict the clean center channel.

Uses the existing subject-level split manifest: five-fold CV on the development
pool, followed by one evaluation on the independent test subjects. Segment-level metrics 
are summarized across missing-window records.
"""
import argparse
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold



def resolve_device(requested="auto"):
    """Select CUDA when available; otherwise use CPU."""
    selected = ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    if selected == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA GPU.")
    print(f"Compute device: {selected}")
    if selected == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    return torch.device(selected)


class TorchLinearModel:
    """Keep fitted linear coefficients on the selected device."""
    def __init__(self, coefficients, x_mean, y_mean, device):
        self.coefficients = coefficients
        self.x_mean = x_mean
        self.y_mean = y_mean
        self.device = torch.device(device)

    def predict(self, X):
        X_t = torch.as_tensor(np.asarray(X), dtype=torch.float64, device=self.device)
        pred = (X_t - self.x_mean) @ self.coefficients + self.y_mean
        return pred.detach().cpu().numpy()


def clean_filename(subject, center):
    return f"s{int(subject):03d}_ch{center}_clean-epo.fif"


def find_unique_file(root, filename):
    """Find a file by name recursively and reject ambiguous matches."""
    direct = root / filename
    if direct.is_file():
        return direct
    matches = list(root.rglob(Path(filename).name))
    if len(matches) == 0:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    if len(matches) > 1:
        raise RuntimeError(
            f"Found multiple files named {filename} under {root}. "
            "Use a dataset directory containing only one copy of each recording."
        )
    return matches[0]


def read_one_epoch(path):
    epochs = mne.read_epochs(str(path), preload=True, verbose="ERROR")
    if len(epochs) != 1:
        raise ValueError(
            f"{path} contains {len(epochs)} epochs; expected exactly one."
        )
    return list(epochs.ch_names), epochs.get_data()[0].astype(np.float32, copy=False)


def load_metadata(data_dir, metadata_csv=None):
    csv_path = Path(metadata_csv) if metadata_csv else Path(data_dir) / "missing_segments.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing-segment CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    required = {
        "subject", "center", "percentage", "start_sample",
        "stop_sample_exclusive", "output_file"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Metadata is missing required columns: {sorted(missing)}")
    df["subject"] = df["subject"].astype(int)
    df["percentage"] = df["percentage"].astype(int)
    df["start_sample"] = df["start_sample"].astype(int)
    df["stop_sample_exclusive"] = df["stop_sample_exclusive"].astype(int)
    duplicated = df.duplicated(["subject", "center", "percentage"], keep=False)
    if duplicated.any():
        examples = df.loc[duplicated, ["subject", "center", "percentage"]].head()
        raise ValueError(f"Duplicate subject/center/percentage metadata rows:\n{examples}")
    return df.sort_values(["subject", "center", "percentage"]).reset_index(drop=True)


def build_spatial_records(data_dir, metadata, verify_neighbors=True, tolerance=1e-12):
    """Build sample-wise spatial records.

    Input: six intact neighboring channels at each missing time point.
    Target: clean center-channel value at that same time point.
    Each record has X shape (gap_length, 6) and y shape (gap_length,).
    """
    data_dir = Path(data_dir)
    clean_cache = {}
    records = []

    for row in metadata.itertuples(index=False):
        subject = int(row.subject)
        center = str(row.center)
        start, stop = int(row.start_sample), int(row.stop_sample_exclusive)
        masked_path = find_unique_file(data_dir, str(row.output_file))
        clean_path = find_unique_file(data_dir, clean_filename(subject, center))
        masked_names, masked = read_one_epoch(masked_path)

        cache_key = (subject, center)
        if cache_key not in clean_cache:
            clean_cache[cache_key] = read_one_epoch(clean_path)
        clean_names, clean = clean_cache[cache_key]

        if masked.shape != clean.shape or masked_names != clean_names:
            raise ValueError(f"Masked/clean shape or channel order mismatch: {masked_path.name}")
        if masked.shape[0] != 7 or masked_names[0] != center:
            raise ValueError(f"Expected seven channels with center channel first: {masked_path.name}")
        if not (0 <= start < stop <= masked.shape[1]):
            raise ValueError(f"Invalid interval [{start}, {stop}) in {masked_path.name}")
        if verify_neighbors and not np.allclose(
            masked[1:7], clean[1:7], rtol=1e-7, atol=tolerance, equal_nan=False
        ):
            raise ValueError(f"Neighbor channels changed in {masked_path.name}")

        # One row per missing time point; six neighboring channels are features.
        X = masked[1:7, start:stop].T.copy()
        y = clean[0, start:stop].copy()
        if X.shape[0] != len(y):
            raise RuntimeError(f"Feature/target length mismatch for {masked_path.name}")

        records.append({
            "subject": subject,
            "center": center,
            "percentage": int(row.percentage),
            "start": start,
            "stop": stop,
            "output_file": str(row.output_file),
            "X": X,
            "y": y,
        })

    if not records:
        raise RuntimeError("No spatial missing-window records were loaded")
    return records

def load_split_manifest(split_csv, available_subjects, n_splits=5):
    """Read externally generated assignments; this model script never splits subjects."""
    split_path = Path(split_csv).expanduser().resolve()
    if not split_path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {split_path}")
    split_df = pd.read_csv(split_path)
    required = {"stage", "outer_fold", "fold", "subject", "role"}
    missing = required - set(split_df.columns)
    if missing:
        raise ValueError(f"Split manifest missing columns: {sorted(missing)}")
    split_df["subject"] = pd.to_numeric(split_df["subject"], errors="raise").astype(int)
    available = set(int(s) for s in available_subjects)
    manifest_subjects = set(split_df.loc[split_df["stage"] == "subject_partition", "subject"])
    unknown = sorted(available - manifest_subjects)
    if unknown:
        raise ValueError(f"Subjects missing from split manifest: {unknown[:10]}")
    # Some subjects may not have a recording for every missing percentage.
    # Retain the shared manifest assignment and intersect it with available subjects.
    partition = split_df[split_df["stage"] == "subject_partition"]
    dev_all = set(partition.loc[partition["role"] == "development_pool", "subject"])
    test_all = set(partition.loc[partition["role"] == "independent_test", "subject"])
    if not dev_all or not test_all or dev_all & test_all or dev_all | test_all != manifest_subjects:
        raise ValueError("Invalid development/test partition in split manifest.")
    dev = dev_all & available
    independent_test = test_all & available
    if not dev or not independent_test:
        raise ValueError("This percentage must have records from both development and independent-test subjects.")

    folds = []
    outer = split_df[split_df["stage"] == "outer_cv"]
    for fold_idx in range(1, n_splits + 1):
        part = outer[outer["outer_fold"] == fold_idx]
        train_all = set(part.loc[part["role"] == "train", "subject"])
        valid_all = set(part.loc[part["role"] == "validation", "subject"])
        train = train_all & available
        valid = valid_all & available
        if not train or not valid or train & valid or train | valid != dev:
            raise ValueError(
                f"Percentage-specific subject assignments are invalid in outer fold {fold_idx}. "
                "Check that this percentage has enough subjects in every fold."
            )
        folds.append((fold_idx, train, valid))
    # Each development subject must be a validation subject exactly once.
    validation_subjects = [s for _, _, valid in folds for s in valid]
    if len(validation_subjects) != len(dev) or set(validation_subjects) != dev:
        raise ValueError("Each development subject must be validation-held-out exactly once.")
    return dev, independent_test, folds, split_df

def concatenate_records(records):
    if not records:
        raise RuntimeError("A fold has no records.")
    X = np.concatenate([r["X"] for r in records], axis=0).astype(np.float64, copy=False)
    y = np.concatenate([r["y"] for r in records], axis=0).astype(np.float64, copy=False)
    return X, y


def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    if len(y_true) > 1 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        pcc = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        pcc = float("nan")
    return {
        "RMSE": rmse,
        "MAE": mae,
        "PCC": pcc,
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
        "NRMSE_std": float(rmse / (np.std(y_true) + 1e-12)),
    }


def select_alpha_inner_cv(train_records, alpha_grid, n_splits=5, device='cpu'):
    """Select Ridge alpha using inner CV on outer-training records only.

    The inner validation score is sample MSE: squared errors from all
    time points in the inner validation records are summed and divided by the
    total number of validation time points. Subjects never appear in both
    inner-training and inner-validation partitions.
    """
    if not train_records:
        raise ValueError("Cannot select Ridge alpha: train_records is empty.")
    subjects = np.asarray([int(r["subject"]) for r in train_records])
    unique_subjects = np.unique(subjects)
    if len(unique_subjects) < 2:
        raise ValueError(
            "Ridge inner CV requires at least two distinct subjects in the "
            f"outer training set; found {len(unique_subjects)}."
        )
    n_inner = min(int(n_splits), len(unique_subjects))
    splitter = GroupKFold(n_splits=n_inner)
    alpha_values = [float(a) for a in alpha_grid]
    if not alpha_values:
        raise ValueError("alpha_grid must contain at least one value.")

    rows = []
    for alpha in alpha_values:
        fold_mse = []
        fold_n_samples = []
        for inner_train_idx, inner_valid_idx in splitter.split(
            np.zeros(len(train_records)), groups=subjects
        ):
            inner_train_records = [train_records[i] for i in inner_train_idx]
            inner_valid_records = [train_records[i] for i in inner_valid_idx]
            X_inner_train, y_inner_train = concatenate_records(inner_train_records)
            estimator = fit_model(X_inner_train, y_inner_train, alpha, device=device)

            squared_error_sum = 0.0
            n_valid_samples = 0
            for record in inner_valid_records:
                pred = estimator.predict(record["X"])
                truth = np.asarray(record["y"], dtype=np.float64)
                squared_error_sum += float(np.sum((truth - pred) ** 2))
                n_valid_samples += len(truth)
            if n_valid_samples:
                fold_mse.append(squared_error_sum / n_valid_samples)
                fold_n_samples.append(n_valid_samples)

        # Combine inner-fold squared errors by sample count, avoiding an
        # unweighted average when inner folds contain different segment lengths.
        total_samples = int(sum(fold_n_samples))
        mean_mse = (
            float(sum(m * n for m, n in zip(fold_mse, fold_n_samples)) / total_samples)
            if total_samples else float("inf")
        )
        rows.append({
            "alpha": alpha,
            "inner_cv_mse": mean_mse,
            "n_inner_folds": len(fold_mse),
            "n_validation_samples": total_samples,
        })

    scores = pd.DataFrame(rows).sort_values("alpha").reset_index(drop=True)
    best_row = scores.loc[scores["inner_cv_mse"].idxmin()]
    return float(best_row["alpha"]), scores


def fit_model(X_train, y_train, alpha, device="cpu"):
    """Fit Ridge on original, unstandardized features using PyTorch."""
    device = torch.device(device)
    X = torch.as_tensor(np.asarray(X_train), dtype=torch.float64, device=device)
    y = torch.as_tensor(np.asarray(y_train), dtype=torch.float64, device=device)
    x_mean = X.mean(dim=0)
    y_mean = y.mean()
    X_centered = X - x_mean
    y_centered = y - y_mean
    gram = X_centered.T @ X_centered
    identity = torch.eye(gram.shape[0], dtype=gram.dtype, device=device)
    coefficients = torch.linalg.solve(
        gram + float(alpha) * identity,
        X_centered.T @ y_centered
    )
    return TorchLinearModel(coefficients, x_mean, y_mean, device)


def evaluate_records(records, model, fold_idx, prediction_path):
    """Predict held-out windows and stream sample predictions to CSV."""
    record_metric_rows = []
    prediction_path = Path(prediction_path)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = True

    for record in records:
        pred = model.predict(record["X"])
        truth = record["y"]
        metrics = calculate_metrics(truth, pred)
        record_metric_rows.append({
            "fold": fold_idx,
            "subject": record["subject"],
            "center": record["center"],
            "percentage": record["percentage"],
            "start_sample": record["start"],
            "stop_sample_exclusive": record["stop"],
            "output_file": record["output_file"],
            "n_samples": len(truth),
            **metrics,
        })

        # Write one missing-window record at a time to avoid holding millions
        # of sample-level Python dictionaries in memory.
        sample_df = pd.DataFrame({
            "fold": np.full(len(truth), fold_idx, dtype=np.int16),
            "subject": np.full(len(truth), record["subject"], dtype=np.int32),
            "center": record["center"],
            "percentage": np.full(len(truth), record["percentage"], dtype=np.int16),
            "sample_index": np.arange(record["start"], record["stop"], dtype=np.int32),
            "ground_truth": truth,
            "prediction": pred,
        })
        sample_df.to_csv(
            prediction_path, mode="w" if write_header else "a",
            header=write_header, index=False,
        )
        write_header = False

    return pd.DataFrame(record_metric_rows)


MODEL_NAME = "Ridge"


def summarize_segment_metrics(record_df, metric_columns, group_columns=None):
    """Summarize metrics that were calculated independently for each missing segment."""
    if record_df.empty:
        return pd.DataFrame()
    group_columns = group_columns or []
    if group_columns:
        grouped = record_df.groupby(group_columns, dropna=False)
    else:
        grouped = [(None, record_df)]
    rows = []
    for key, group in grouped:
        row = {}
        if group_columns:
            if len(group_columns) == 1 and not isinstance(key, tuple):
                key = (key,)
            row.update(dict(zip(group_columns, key)))
        row["n_segments"] = int(len(group))
        for metric in metric_columns:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else float("nan")
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def build_summary_metrics_table(validation_summary, validation_by_pct,
                                test_summary, test_by_pct, metric_columns,
                                percentages):
    """Summarize per-segment metrics for CV and independent test, overall/by ratio."""
    rows = []
    test_pct = {int(r["percentage"]): r for r in test_by_pct.to_dict(orient="records")}
    valid_pct = {int(r["percentage"]): r for r in validation_by_pct.to_dict(orient="records")}

    def add_row(scope, percentage, valid_row, test_row):
        row = {"scope": scope, "percentage": percentage,
               "validation_n_segments": valid_row.get("n_segments", 0),
               "test_n_segments": test_row.get("n_segments", 0)}
        for metric in metric_columns:
            row[f"validation_{metric}_mean"] = valid_row.get(f"{metric}_mean", np.nan)
            row[f"validation_{metric}_std"] = valid_row.get(f"{metric}_std", np.nan)
            row[f"test_{metric}_mean"] = test_row.get(f"{metric}_mean", np.nan)
            row[f"test_{metric}_std"] = test_row.get(f"{metric}_std", np.nan)
        rows.append(row)

    add_row("overall", "all", validation_summary, test_summary)
    for pct in percentages:
        add_row("by_percentage", int(pct),
                valid_pct.get(int(pct), {}), test_pct.get(int(pct), {}))
    return pd.DataFrame(rows)

def run_one_group(args, all_records, training_mode, percentage=None):
    if training_mode == "aggregated":
        records = list(all_records)
        group_name = "aggregated"
    else:
        records = [r for r in all_records if int(r["percentage"]) == int(percentage)]
        group_name = f"percentage_{int(percentage):03d}"
    if not records:
        print(f"Skipping {group_name}: no records")
        return

    output_root = Path(args.output_dir).expanduser().resolve() / MODEL_NAME.lower() / "spatial_data_2"
    output_root = output_root / training_mode / group_name
    output_root.mkdir(parents=True, exist_ok=True)

    percentages_in_group = sorted({int(r["percentage"]) for r in records})
    print(f"\\n===== {MODEL_NAME} | spatial | {group_name} | percentages={percentages_in_group} =====")
    subjects = sorted({int(r["subject"]) for r in records})
    development_subjects, independent_test_subjects, folds, _ = load_split_manifest(
        args.split_csv, subjects, n_splits=5
    )
    print(f"Development subjects with records: {len(development_subjects)}; independent test subjects with records: {len(independent_test_subjects)}")

    all_record_metrics = []

    for fold_idx, train_subjects, valid_subjects in folds:
        train_records = [r for r in records if int(r["subject"]) in train_subjects]
        valid_records = [r for r in records if int(r["subject"]) in valid_subjects]
        if not train_records or not valid_records:
            raise RuntimeError(f"Fold {fold_idx} has no training or validation records for {group_name}.")
        if {r["subject"] for r in train_records} & {r["subject"] for r in valid_records}:
            raise RuntimeError(f"Subject leakage in fold {fold_idx}")

        X_train, y_train = concatenate_records(train_records)
        print(f"Fold {fold_idx}/5: train subjects={len(train_subjects)}, validation subjects={len(valid_subjects)}, train samples={len(y_train):,}, validation records={len(valid_records):,}")

        fold_dir = output_root / f"fold_{fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        alpha_grid = [float(v) for v in args.alpha_grid.split(',') if v.strip()]
        best_alpha, alpha_scores = select_alpha_inner_cv(train_records, alpha_grid, device=args.device)
        alpha_scores.insert(0, "fold", fold_idx)
        alpha_scores.to_csv(fold_dir / "ridge_inner_cv_alpha_scores.csv", index=False)
        with (fold_dir / "selected_alpha.json").open("w") as f:
            json.dump({"selected_alpha": best_alpha}, f, indent=2)
        model = fit_model(X_train, y_train, alpha=best_alpha, device=args.device)

        record_metrics = evaluate_records(
            valid_records, model, fold_idx, fold_dir / "validation_predictions.csv"
        )
        all_record_metrics.append(record_metrics)
        record_metrics.to_csv(fold_dir / "validation_metrics_per_record.csv", index=False)

    record_df = pd.concat(all_record_metrics, ignore_index=True)
    record_df.to_csv(output_root / "validation_metrics_per_record.csv", index=False)
    metric_columns = ["RMSE", "MAE", "PCC", "R2", "NRMSE_std"]

    # Cross-validation summaries are calculated from each held-out segment's
    # metrics. Each development segment appears exactly once across the five folds.
    validation_summary_df = summarize_segment_metrics(record_df, metric_columns)
    validation_by_pct_df = summarize_segment_metrics(
        record_df, metric_columns, group_columns=["percentage"]
    )
    validation_by_fold_df = summarize_segment_metrics(
        record_df, metric_columns, group_columns=["fold"]
    )
    validation_by_fold_pct_df = summarize_segment_metrics(
        record_df, metric_columns, group_columns=["fold", "percentage"]
    )
    validation_by_fold_df.to_csv(output_root / "fold_metrics.csv", index=False)
    validation_by_fold_pct_df.to_csv(
        output_root / "fold_metrics_by_percentage.csv", index=False
    )
    validation_summary = validation_summary_df.iloc[0].to_dict()
    validation_by_pct = validation_by_pct_df
    with (output_root / "validation_metrics_summary.json").open("w") as f:
        json.dump({
            "overall": validation_summary,
            "by_percentage": validation_by_pct_df.to_dict(orient="records"),
            "aggregation_unit": "missing_segment_record",
            "cross_validation": "all out-of-fold validation segments across five subject-level folds",
        }, f, indent=2, allow_nan=True)

    # Final model: fit on the complete development pool, then evaluate on the independent test subjects. 
    development_records = [r for r in records if int(r["subject"]) in development_subjects]
    independent_test_records = [r for r in records if int(r["subject"]) in independent_test_subjects]
    X_dev, y_dev = concatenate_records(development_records)
    alpha_grid = [float(v) for v in args.alpha_grid.split(',') if v.strip()]
    final_alpha, final_alpha_scores = select_alpha_inner_cv(development_records, alpha_grid, device=args.device)
    final_alpha_scores.to_csv(output_root / "ridge_final_alpha_selection.csv", index=False)
    final_model = fit_model(X_dev, y_dev, alpha=final_alpha, device=args.device)

    test_dir = output_root / "independent_test"
    test_dir.mkdir(parents=True, exist_ok=True)
    test_record_metrics = evaluate_records(
        independent_test_records, final_model, 0, test_dir / "predictions.csv"
    )
    test_record_metrics.to_csv(test_dir / "metrics_per_record.csv", index=False)
    test_summary_df = summarize_segment_metrics(test_record_metrics, metric_columns)
    test_by_pct = summarize_segment_metrics(
        test_record_metrics, metric_columns, group_columns=["percentage"]
    )
    test_metrics = test_summary_df.iloc[0].to_dict()
    test_by_pct.to_csv(test_dir / "metrics_by_percentage.csv", index=False)
    with (test_dir / "metrics.json").open("w") as f:
        json.dump({
            "overall": test_metrics,
            "by_percentage": test_by_pct.to_dict(orient="records"),
            "aggregation_unit": "missing_segment_record",
        }, f, indent=2, allow_nan=True)
    summary_table = build_summary_metrics_table(
        validation_summary, validation_by_pct, test_metrics, test_by_pct,
        metric_columns, percentages_in_group
    )
    summary_table.to_csv(output_root / "summary_metrics.csv", index=False)

    with (output_root / "selected_final_alpha.json").open("w") as f:
        json.dump({"selected_alpha": final_alpha}, f, indent=2)

    summary = {
        "method": MODEL_NAME,
        "experiment": "spatial",
        "training_mode": training_mode,
        "missing_percentages_in_training": percentages_in_group,
        "cross_validation": "5-fold subject-level CV using the existing shared split manifest",
        "split_manifest": str(Path(args.split_csv).expanduser().resolve()),
        "n_subjects_with_records": len(subjects),
        "n_development_subjects": len(development_subjects),
        "n_independent_test_subjects": len(independent_test_subjects),
        "n_records": len(records),
        "validation_metrics": {"overall": validation_summary, "by_percentage": validation_by_pct.to_dict(orient="records")},
        "independent_test_metrics": {"overall": test_metrics, "by_percentage": test_by_pct.to_dict(orient="records")},
        "metric_aggregation_unit": "missing_segment_record; no concatenated-sample metrics",
        "standardization": "none",
        "pooled_oof_metrics": None,
    }
    with (output_root / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print("\\n===== Mean fold metrics (mean ± SD) =====")
    print(json.dumps({"overall": validation_summary, "by_percentage": validation_by_pct.to_dict(orient="records")}, indent=2))
    print("Independent test metrics (mean ± SD across segments):")
    print(json.dumps({"overall": test_metrics, "by_percentage": test_by_pct.to_dict(orient="records")}, indent=2))
    print(f"Saved results to: {output_root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="/projectnb/ec500wc/projects/jli21_rkyang/EEG_split_2",
                        help="Dataset root containing FIF files and missing_segments.csv.")
    parser.add_argument("--metadata-csv", default="/projectnb/ec500wc/projects/jli21_rkyang/EEG_split_2/missing_segments.csv",
                        help="Optional missing_segments.csv path; default is DATA_DIR/missing_segments.csv.")
    parser.add_argument("--output-dir", default="/projectnb/ec500wc/students/jli21",
                        help="Output directory; results are saved under OUTPUT_DIR/ridge/spatial.")
    parser.add_argument("--split-csv", default="/projectnb/ec500wc/projects/jli21_rkyang/EEG_split_2/subject_split.csv",
                        help="Existing subject_split_assignments.csv; this script does not create splits.")
    parser.add_argument("--training-mode", choices=["both", "aggregated", "separate"], default="both",
                        help="both runs aggregated training and one model per missing percentage.")
    parser.add_argument("--skip-neighbor-check", action="store_true",
                        help="Skip checking that the six neighboring channels are unchanged.")
    parser.add_argument("--alpha-grid", default="1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3",
                        help="Comma-separated Ridge alpha candidates for inner subject-level CV.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="Compute device for model fitting and prediction (default: auto).")
    args = parser.parse_args()
    args.device = str(resolve_device(args.device))

    data_dir = Path(args.data_dir).expanduser().resolve()
    metadata = load_metadata(data_dir, args.metadata_csv)
    print(f"Metadata records: {len(metadata):,}; unique subjects: {metadata['subject'].nunique():,}")
    print("Loading spatial reconstruction records...")
    all_records = build_spatial_records(
        data_dir, metadata, verify_neighbors=not args.skip_neighbor_check
    )
    percentages = sorted({int(r["percentage"]) for r in all_records})
    print(f"Available missing percentages: {percentages}")
    if args.training_mode in {"both", "aggregated"}:
        run_one_group(args, all_records, "aggregated")
    if args.training_mode in {"both", "separate"}:
        for percentage in percentages:
            run_one_group(args, all_records, "separate", percentage=percentage)


if __name__ == "__main__":
    main()
