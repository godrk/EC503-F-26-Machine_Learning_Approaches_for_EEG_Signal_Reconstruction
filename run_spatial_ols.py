#!/usr/bin/env python3
"""
Spatial OLS reconstruction for EEG missing-segment recovery.

For every missing segment:
  X: the six intact neighboring channels at the same time points
  y: the clean center-channel signal over the missing interval

"""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score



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
    """Find a file recursively and reject ambiguous matches."""
    direct = root / filename
    if direct.is_file():
        return direct

    matches = list(root.rglob(Path(filename).name))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    if len(matches) > 1:
        raise RuntimeError(
            f"Found multiple files named {filename} under {root}. "
            "Use a dataset directory containing only one copy of each recording."
        )
    return matches[0]


def read_one_epoch(path):
    """Read a FIF file that must contain exactly one epoch."""
    epochs = mne.read_epochs(str(path), preload=True, verbose="ERROR")
    if len(epochs) != 1:
        raise ValueError(f"{path} contains {len(epochs)} epochs; expected exactly one.")
    data = epochs.get_data()[0].astype(np.float32, copy=False)
    return list(epochs.ch_names), data


def load_metadata(data_dir, metadata_csv=None):
    """Load and validate missing-segment metadata."""
    csv_path = (
        Path(metadata_csv)
        if metadata_csv
        else Path(data_dir) / "missing_segments.csv"
    )
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing-segment CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {
        "subject", "center", "percentage", "start_sample",
        "stop_sample_exclusive", "output_file",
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
        examples = df.loc[
            duplicated, ["subject", "center", "percentage"]
        ].head()
        raise ValueError(f"Duplicate subject/center/percentage metadata rows:\n{examples}")

    return df.sort_values(
        ["subject", "center", "percentage"]
    ).reset_index(drop=True)


def build_spatial_records(data_dir, metadata, verify_neighbors=True, tolerance=1e-12):
    """
    Extract spatial regression records.

    For a missing interval [start, stop):
      y = clean center-channel samples, shape (window_length,)
      X = six neighboring-channel samples, shape (window_length, 6)

    No interpolation, temporal context, or standardization is used.
    """
    data_dir = Path(data_dir)
    clean_cache = {}
    records = []

    for row in metadata.itertuples(index=False):
        subject = int(row.subject)
        center = str(row.center)
        start = int(row.start_sample)
        stop = int(row.stop_sample_exclusive)

        masked_path = find_unique_file(data_dir, str(row.output_file))
        clean_path = find_unique_file(data_dir, clean_filename(subject, center))

        masked_names, masked = read_one_epoch(masked_path)

        cache_key = (subject, center)
        if cache_key not in clean_cache:
            clean_cache[cache_key] = read_one_epoch(clean_path)
        clean_names, clean = clean_cache[cache_key]

        if masked.shape != clean.shape or masked_names != clean_names:
            raise ValueError(
                f"Masked/clean shape or channel order mismatch: {masked_path.name}"
            )

        if masked.shape[0] != 7 or masked_names[0] != center:
            raise ValueError(
                f"Expected seven channels with center channel first: {masked_path.name}"
            )

        if not (0 <= start < stop <= masked.shape[1]):
            raise ValueError(
                f"Invalid interval [{start}, {stop}) in {masked_path.name}"
            )

        if verify_neighbors and not np.allclose(
            masked[1:7], clean[1:7],
            rtol=1e-7, atol=tolerance, equal_nan=False
        ):
            raise ValueError(
                f"Neighbor channels changed in masked file: {masked_path.name}"
            )

        # Ground truth: clean center channel over the missing interval.
        y = clean[0, start:stop].copy()

        # Features: six neighboring channels at the same time points.
        # Transpose to make rows=time points and columns=channels.
        X = masked[1:7, start:stop].T.copy()

        if X.shape != (len(y), 6):
            raise RuntimeError(
                f"Unexpected spatial feature shape {X.shape} for {masked_path.name}"
            )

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
        raise RuntimeError("No spatial missing-window records were loaded.")

    return records


def load_split_manifest(split_csv, available_subjects, n_splits=5):
    """Load the existing subject partition and five-fold assignments."""
    split_path = Path(split_csv).expanduser().resolve()
    if not split_path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {split_path}")

    split_df = pd.read_csv(split_path)
    required = {"stage", "outer_fold", "fold", "subject", "role"}
    missing = required - set(split_df.columns)
    if missing:
        raise ValueError(f"Split manifest missing columns: {sorted(missing)}")

    split_df["subject"] = pd.to_numeric(
        split_df["subject"], errors="raise"
    ).astype(int)

    available = set(int(s) for s in available_subjects)
    partition = split_df[split_df["stage"] == "subject_partition"]
    manifest_subjects = set(partition["subject"])

    unknown = sorted(available - manifest_subjects)
    if unknown:
        raise ValueError(f"Subjects missing from split manifest: {unknown[:10]}")

    development_roles = {"development_pool", "train_pool"}
    dev_all = set(partition.loc[
        partition["role"].isin(development_roles), "subject"
    ])
    test_all = set(partition.loc[
        partition["role"] == "independent_test", "subject"
    ])

    if (
        not dev_all or not test_all or dev_all & test_all
        or dev_all | test_all != manifest_subjects
    ):
        observed_roles = sorted(partition["role"].dropna().astype(str).unique().tolist())
        raise ValueError(
            "Invalid train/test partition in split manifest. "
            "Expected development subjects labeled 'development_pool' or "
            "'train_pool', and test subjects labeled 'independent_test'. "
            f"Observed subject_partition roles: {observed_roles}"
        )

    dev = dev_all & available
    independent_test = test_all & available
    if not dev or not independent_test:
        raise ValueError(
            "This experiment group must contain records from both "
            "train and independent-test subjects."
        )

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
                f"Invalid subject assignments in outer fold {fold_idx}. "
                "Check the shared split manifest."
            )

        folds.append((fold_idx, train, valid))

    validation_subjects = [
        subject for _, _, valid in folds for subject in valid
    ]
    if len(validation_subjects) != len(dev) or set(validation_subjects) != dev:
        raise ValueError(
            "Each training subject must be validation-held-out exactly once."
        )

    return dev, independent_test, folds


def concatenate_records(records):
    """Stack variable-length windows; the feature count remains six."""
    if not records:
        raise RuntimeError("No records available for concatenation.")

    X = np.concatenate([r["X"] for r in records], axis=0).astype(
        np.float64, copy=False
    )
    y = np.concatenate([r["y"] for r in records], axis=0).astype(
        np.float64, copy=False
    )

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


def fit_ols(X_train, y_train, device="cpu"):
    """
    Fit spatial OLS with six predictors.

    Uses GPU normal equations for the gram, avoiding the
    CUDA QR-based torch.linalg.lstsq path that can fail in cusolver.
    """
    device = torch.device(device)
    X_np = np.asarray(X_train, dtype=np.float64)
    y_np = np.asarray(y_train, dtype=np.float64).reshape(-1)

    if X_np.ndim != 2 or X_np.shape[1] != 6:
        raise ValueError(
            f"Expected X_train with shape (n_samples, 6); got {X_np.shape}."
        )
    if len(X_np) != len(y_np):
        raise ValueError(
            f"X_train/y_train length mismatch: {len(X_np)} vs {len(y_np)}."
        )

    finite_rows = np.isfinite(X_np).all(axis=1) & np.isfinite(y_np)
    n_removed = int((~finite_rows).sum())
    if n_removed:
        print(
            f"[WARNING] fit_ols: excluding {n_removed} training rows "
            "containing NaN/Inf values."
        )
    X_np = X_np[finite_rows]
    y_np = y_np[finite_rows]

    if len(y_np) < 2:
        raise ValueError(
            "Not enough finite training rows for spatial OLS "
            f"(only {len(y_np)} remain)."
        )

    X = torch.as_tensor(X_np, dtype=torch.float64, device=device)
    y = torch.as_tensor(y_np, dtype=torch.float64, device=device)

    x_mean = X.mean(dim=0)
    y_mean = y.mean()
    X_centered = X - x_mean
    y_centered = y - y_mean

    gram = X_centered.T @ X_centered
    rhs = X_centered.T @ y_centered

    eigenvalues = torch.linalg.eigvalsh(gram)
    largest = float(torch.max(torch.abs(eigenvalues)).detach().cpu())
    smallest = float(torch.min(eigenvalues).detach().cpu())
    well_conditioned = (
        np.isfinite(largest)
        and np.isfinite(smallest)
        and largest > 0.0
        and smallest > largest * 1e-12
    )

    if well_conditioned:
        coefficients = torch.linalg.solve(gram, rhs)
    else:
        print(
            "[WARNING] Spatial OLS design is rank-deficient or ill-conditioned; "
            "using NumPy least-squares fallback for this fit."
        )
        gram_cpu = gram.detach().cpu().numpy()
        rhs_cpu = rhs.detach().cpu().numpy()
        beta_np = np.linalg.lstsq(gram_cpu, rhs_cpu, rcond=1e-12)[0]
        coefficients = torch.as_tensor(
            beta_np, dtype=torch.float64, device=device
        )

    if not torch.isfinite(coefficients).all():
        raise ValueError(
            "Spatial OLS produced non-finite coefficients after fitting. "
            "Check the EEG input values and training split."
        )

    return TorchLinearModel(coefficients, x_mean, y_mean, device)


def evaluate_records(records, model, fold_idx, prediction_path):
    """Predict each missing time point and save sample-level predictions."""
    prediction_path = Path(prediction_path)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)

    metric_rows = []
    write_header = True

    for record in records:
        pred = model.predict(record["X"])
        truth = record["y"]
        metrics = calculate_metrics(truth, pred)

        metric_rows.append({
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

        sample_df = pd.DataFrame({
            "fold": np.full(len(truth), fold_idx, dtype=np.int16),
            "subject": np.full(len(truth), record["subject"], dtype=np.int32),
            "center": record["center"],
            "percentage": np.full(
                len(truth), record["percentage"], dtype=np.int16
            ),
            "sample_index": np.arange(
                record["start"], record["stop"], dtype=np.int32
            ),
            "ground_truth": truth,
            "prediction": pred,
        })

        sample_df.to_csv(
            prediction_path,
            mode="w" if write_header else "a",
            header=write_header,
            index=False,
        )
        write_header = False

    return pd.DataFrame(metric_rows)


def summarize_segment_metrics(record_df, metric_columns, group_columns=None):
    """Average metrics calculated separately for each missing segment."""
    if record_df.empty:
        return pd.DataFrame()

    group_columns = group_columns or []
    grouped = (
        record_df.groupby(group_columns, dropna=False)
        if group_columns else [(None, record_df)]
    )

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
            row[f"{metric}_mean"] = (
                float(values.mean()) if len(values) else float("nan")
            )
            row[f"{metric}_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else float("nan")
            )
        rows.append(row)

    return pd.DataFrame(rows)


def run_one_group(args, all_records, training_mode, percentage=None):
    if training_mode == "aggregated":
        records = list(all_records)
        group_name = "aggregated"
    else:
        records = [
            r for r in all_records
            if int(r["percentage"]) == int(percentage)
        ]
        group_name = f"percentage_{int(percentage):03d}"

    if not records:
        print(f"Skipping {group_name}: no records")
        return

    output_root = (
        Path(args.output_dir).expanduser().resolve()
        / "ols_2" / "spatial" / training_mode / group_name
    )
    output_root.mkdir(parents=True, exist_ok=True)

    percentages_in_group = sorted({int(r["percentage"]) for r in records})
    subjects = sorted({int(r["subject"]) for r in records})

    dev_subjects, test_subjects, folds = load_split_manifest(
        args.split_csv, subjects, n_splits=5
    )

    print(
        f"\n===== Spatial OLS | {group_name} | "
        f"percentages={percentages_in_group} ====="
    )
    print(
        f"Training subjects: {len(dev_subjects)}; "
        f"independent test subjects: {len(test_subjects)}"
    )

    all_validation_metrics = []

    # Five-fold subject-level cross-validation.
    for fold_idx, train_subjects, valid_subjects in folds:
        train_records = [
            r for r in records if int(r["subject"]) in train_subjects
        ]
        valid_records = [
            r for r in records if int(r["subject"]) in valid_subjects
        ]

        if not train_records or not valid_records:
            raise RuntimeError(
                f"Fold {fold_idx} has no training or validation records."
            )

        if (
            {r["subject"] for r in train_records}
            & {r["subject"] for r in valid_records}
        ):
            raise RuntimeError(f"Subject leakage in fold {fold_idx}")

        X_train, y_train = concatenate_records(train_records)
        print(
            f"Fold {fold_idx}/5: train subjects={len(train_subjects)}, "
            f"validation subjects={len(valid_subjects)}, "
            f"train observations={len(y_train):,}"
        )

        model = fit_ols(X_train, y_train, device=args.device)

        fold_dir = output_root / f"fold_{fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        fold_metrics = evaluate_records(
            valid_records,
            model,
            fold_idx,
            fold_dir / "validation_predictions.csv",
        )
        fold_metrics.to_csv(
            fold_dir / "validation_metrics_per_record.csv", index=False
        )
        all_validation_metrics.append(fold_metrics)

    validation_df = pd.concat(all_validation_metrics, ignore_index=True)
    validation_df.to_csv(
        output_root / "validation_metrics_per_record.csv", index=False
    )

    metric_columns = ["RMSE", "MAE", "PCC", "R2", "NRMSE_std"]
    validation_summary_df = summarize_segment_metrics(
        validation_df, metric_columns
    )
    validation_by_pct_df = summarize_segment_metrics(
        validation_df, metric_columns, ["percentage"]
    )
    validation_by_fold_df = summarize_segment_metrics(
        validation_df, metric_columns, ["fold"]
    )

    validation_by_fold_df.to_csv(
        output_root / "fold_metrics.csv", index=False
    )
    validation_summary = validation_summary_df.iloc[0].to_dict()

    with (output_root / "validation_metrics_summary.json").open("w") as f:
        json.dump({
            "overall": validation_summary,
            "by_percentage": validation_by_pct_df.to_dict(orient="records"),
            "aggregation_unit": "missing_segment_record",
            "cross_validation": "five-fold subject-level out-of-fold validation",
        }, f, indent=2, allow_nan=True)

    # Fit final model on all training subjects, then test once.
    training_records = [
        r for r in records if int(r["subject"]) in dev_subjects
    ]
    independent_test_records = [
        r for r in records if int(r["subject"]) in test_subjects
    ]

    X_dev, y_dev = concatenate_records(training_records)
    final_model = fit_ols(X_dev, y_dev, device=args.device)

    test_dir = output_root / "independent_test"
    test_dir.mkdir(parents=True, exist_ok=True)

    test_record_metrics = evaluate_records(
        independent_test_records,
        final_model,
        0,
        test_dir / "predictions.csv",
    )
    test_record_metrics.to_csv(
        test_dir / "metrics_per_record.csv", index=False
    )

    test_summary_df = summarize_segment_metrics(
        test_record_metrics, metric_columns
    )
    test_by_pct_df = summarize_segment_metrics(
        test_record_metrics, metric_columns, ["percentage"]
    )
    test_summary = test_summary_df.iloc[0].to_dict()

    test_by_pct_df.to_csv(
        test_dir / "metrics_by_percentage.csv", index=False
    )

    with (test_dir / "metrics.json").open("w") as f:
        json.dump({
            "overall": test_summary,
            "by_percentage": test_by_pct_df.to_dict(orient="records"),
            "aggregation_unit": "missing_segment_record",
        }, f, indent=2, allow_nan=True)

    summary = {
        "method": "OLS",
        "experiment": "spatial",
        "training_mode": training_mode,
        "missing_percentages_in_training": percentages_in_group,
        "n_subjects_with_records": len(subjects),
        "n_train_subjects": len(dev_subjects),
        "n_independent_test_subjects": len(test_subjects),
        "n_missing_segment_records": len(records),
        "n_train_timepoint_observations": int(len(y_dev)),
        "validation_metrics": {
            "overall": validation_summary,
            "by_percentage": validation_by_pct_df.to_dict(orient="records"),
        },
        "independent_test_metrics": {
            "overall": test_summary,
            "by_percentage": test_by_pct_df.to_dict(orient="records"),
        },
        "metric_aggregation_unit": "missing_segment_record",
        "standardization": "none",
        "pooled_oof_metrics": None,
    }

    with (output_root / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2, allow_nan=True)

    print("\nValidation metrics (mean across missing segments):")
    print(json.dumps(summary["validation_metrics"], indent=2, allow_nan=True))
    print("\nIndependent test metrics:")
    print(json.dumps(summary["independent_test_metrics"], indent=2, allow_nan=True))
    print(f"\nSaved results to: {output_root}")


def main():
    parser = argparse.ArgumentParser(
        description="Spatial OLS reconstruction using six neighboring EEG channels."
    )
    parser.add_argument(
        "--data-dir", default="/projectnb/ec500wc/projects/jli21_rkyang/EEG_split_2",
        help="Dataset root containing missing_segments.csv and FIF files."
    )
    parser.add_argument(
        "--metadata-csv", default="/projectnb/ec500wc/projects/jli21_rkyang/EEG_split_2/missing_segments.csv",
        help="Optional metadata CSV path (default: DATA_DIR/missing_segments.csv)."
    )
    parser.add_argument("--output-dir", default="/projectnb/ec500wc/students/jli21")
    parser.add_argument(
        "--split-csv", default="/projectnb/ec500wc/projects/jli21_rkyang/EEG_split_2/subject_split.csv",
        help="Existing subject_split_assignments.csv; this script does not create splits."
    )
    parser.add_argument(
        "--training-mode",
        choices=["both", "aggregated", "separate"],
        default="both",
        help="'both' runs aggregated training and separate models per missing percentage."
    )
    parser.add_argument(
        "--skip-neighbor-check", action="store_true",
        help="Skip verification that the six neighboring channels are unchanged."
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="Compute device for model fitting and prediction (default: auto).")
    args = parser.parse_args()
    args.device = str(resolve_device(args.device))

    data_dir = Path(args.data_dir).expanduser().resolve()
    metadata = load_metadata(data_dir, args.metadata_csv)

    print(
        f"Metadata records: {len(metadata):,}; "
        f"unique subjects: {metadata['subject'].nunique():,}"
    )
    print("Loading spatial reconstruction records...")

    records = build_spatial_records(
        data_dir,
        metadata,
        verify_neighbors=not args.skip_neighbor_check,
    )

    percentages = sorted({int(r["percentage"]) for r in records})
    print(f"Available missing percentages: {percentages}")
    print(f"Loaded missing-segment records: {len(records):,}")

    if args.training_mode in {"both", "aggregated"}:
        run_one_group(args, records, "aggregated")

    if args.training_mode in {"both", "separate"}:
        for percentage in percentages:
            run_one_group(
                args, records, "separate", percentage=percentage
            )


if __name__ == "__main__":
    main()
