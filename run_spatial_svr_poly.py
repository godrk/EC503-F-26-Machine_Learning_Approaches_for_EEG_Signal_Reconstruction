#!/usr/bin/env python3
"""
Spatial linear SVR reconstruction, adapted from run_spatial_ols.py.

For every missing segment:
  X: the six intact neighboring channels at the same time points
  y: the clean center-channel signal over the missing interval

"""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def clean_filename(subject, center):
    return f"s{int(subject):03d}_ch{center}_clean-epo.fif"


@lru_cache(maxsize=1)
def fif_index(root):
    index = {}
    for path in root.rglob("*.fif"):
        index.setdefault(path.name, []).append(path)
    return index


def find_unique_file(root, filename):
    """Find a file recursively and reject ambiguous matches."""
    direct = root / filename
    if direct.is_file():
        return direct

    matches = fif_index(root).get(Path(filename).name, [])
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

    dev_all = set(partition.loc[
        partition["role"].isin(["train_pool", "development_pool"]), "subject"
    ])
    test_all = set(partition.loc[
        partition["role"] == "independent_test", "subject"
    ])

    if (
        not dev_all or not test_all or dev_all & test_all
        or dev_all | test_all != manifest_subjects
    ):
        raise ValueError("Invalid train/test partition in split manifest.")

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

def polynomial_features(X, gamma=2e5, coef0=2.5e-6):
    """
    Explicit feature mapping for a degree-2 polynomial kernel.

    Input:  [N, 6]
    Output: [N, 27]
    """
    X = np.asarray(X, dtype=np.float64)

    # Linear terms
    linear = np.sqrt(2.0 * gamma * coef0) * X

    # Squared terms
    squared = gamma * X**2

    # Pairwise interaction terms
    i, j = np.triu_indices(X.shape[1], k=1)
    interaction = np.sqrt(2.0) * gamma * X[:, i] * X[:, j]

    return np.concatenate(
        [linear, squared, interaction], axis=1
    )

class LinearModel:
    """Prediction uses the original physical units, including the intercept."""
    def __init__(self, theta):
        self.theta = np.asarray(theta, dtype=np.float64).copy()

    def predict(self, X):
        X = polynomial_features(X)
        return X @ self.theta[:-1] + self.theta[-1]


def bounds(X, y, theta, residual, C, eps, derivative):
    """Bounds for the ORIGINAL nonsmooth epsilon-SVR objective.

    Dual constraints are |a_i| <= C and sum(a) = 0 (free intercept).
    Balance the positive and negative masses by shrinking the larger side.
    Weak duality bounds the error even during the smooth Newton iterations.
    """
    w = theta[:-1]
    primal = 0.5 * (w @ w) + C * np.maximum(np.abs(residual) - eps, 0).sum()
    a = C * derivative
    pos = a > 0
    plus, minus = a[pos].sum(), -a[~pos].sum()
    if plus > minus:
        a[pos] *= minus / plus
    elif minus > plus:
        a[~pos] *= plus / minus
    v = X.T @ a
    dual = max(0., float(y @ a - eps * np.abs(a).sum() - 0.5 * (v @ v)))
    if not np.isfinite(primal + dual) or dual > primal + 1e-9 * max(1., primal):
        raise ArithmeticError("Invalid primal or dual bound")
    return float(primal), dual


def fit_svr(X, y, c, alpha, initial=None, tol=1e-5):
    """Linear epsilon-SVR with unpenalized bias. No scaling of X or y.

    Minimize ||w||^2/2 + C sum(max(|y-Xw-b|-epsilon,0)).
    Use progressively narrower quadratic transitions to obtain Newton
    directions. Accept only with a certificate for the exact target loss.
    Dense work is linear in sample count. The Newton system is only 7x7.
    """
    X = polynomial_features(X)
    n, p = X.shape
    sigma = float(np.std(y))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Training target must have finite, positive SD")
    C, eps = c / (n * sigma), alpha * sigma
    theta = (np.r_[np.zeros(p), np.median(y)] if initial is None
             else np.asarray(initial, dtype=float).copy())
    # Numerical units for the bias STEP only. No data are transformed.
    scale = np.r_[np.ones(p), sigma]
    steps = 0
    best_lower = 0.
    best_upper = np.inf
    for level in range(12):
        h = sigma * 0.1 ** (level + 1)
        for iteration in range(80):
            steps += 1
            w = theta[:-1]
            r = y - (X @ w + theta[-1])
            z = np.maximum(np.abs(r) - eps, 0.)
            u = np.minimum(z / h, 1.)
            q = np.copysign(u, r)
            g = np.r_[w - C * (X.T @ q), -C * q.sum()] * scale
            # Check near stationarity or periodically. A feasible lower
            # bound remains valid across all continuation levels.
            if iteration == 0 or iteration % 5 == 4 or np.linalg.norm(g) < 1e-6:
                upper, lower = bounds(X, y, theta, r, C, eps, q)
                best_lower = max(best_lower, lower)
                if upper < best_upper:
                    best_upper, best = upper, theta.copy()
                gap = max(0., best_upper - best_lower) / max(best_upper, 1e-12)
                if gap <= tol:
                    info = dict(c=float(c), alpha=float(alpha), C=float(C),
                                epsilon=float(eps), sigma_y=sigma, n_train=n,
                                primal=best_upper, dual=best_lower,
                                relative_gap=gap, iterations=steps)
                    return LinearModel(best), info
                if np.linalg.norm(g) < 1e-8 * max(1., c):
                    break

            active = (z > 0.) & (z < h)
            A = np.empty((int(active.sum()), p + 1))
            A[:, :-1] = X[active]
            A[:, -1] = sigma
            H = (C / h) * (A.T @ A)
            H[np.arange(p), np.arange(p)] += 1.
            H[-1, -1] += 1e-10
            direction = np.linalg.solve(H, -g)
            slope = g @ direction
            delta = direction * scale
            dr = X @ delta[:-1] + delta[-1]
            old = 0.5 * (w @ w) + C * (u @ (z - 0.5 * h * u))
            step = 1.
            for _backtrack in range(65):
                trial = theta + step * delta
                t = np.maximum(np.abs(r - step * dr) - eps, 0.)
                v = np.minimum(t / h, 1.)
                value = 0.5 * (trial[:-1] @ trial[:-1]) + C * (v @ (t - 0.5 * h * v))
                if value <= old + 1e-4 * step * slope:
                    theta = trial
                    break
                step *= 0.5
            else:
                break
    raise RuntimeError(f"SVR tolerance not reached: c={c}, alpha={alpha}, gap={gap:.3g}")


def search_grid(records, folds, output_root, args):
    """Select one configuration using equal weights for validation segments."""
    grid = [(c, a) for a in args.alpha_grid for c in args.c_grid]
    scores = [[] for _ in grid]
    saved = {}
    rows = []
    for k, train, valid in folds:
        tr = [r for r in records if r["subject"] in train]
        va = [r for r in records if r["subject"] in valid]
        X, y = concatenate_records(tr)
        V, truth = concatenate_records(va)
        lengths = np.array([len(r["y"]) for r in va])
        starts = np.cumsum(lengths) - lengths
        warm = None
        for j, (c, a) in enumerate(grid):
            model, info = fit_svr(X, y, c, a, warm, args.gap_tol)
            warm = model.theta
            saved[k, j] = warm.copy()
            squared = (model.predict(V) - truth) ** 2
            rmse = np.sqrt(np.add.reduceat(squared, starts) / lengths)
            if not np.isfinite(rmse).all():
                raise ValueError("Nonfinite validation RMSE")
            scores[j].extend(rmse.tolist())
            rows.append(dict(fold=k, **info, n_segments=len(va),
                             mean_RMSE=float(rmse.mean())))
            print(f"Fold {k} grid {j+1}/{len(grid)} c={c:g} alpha={a:g} "
                  f"RMSE={rmse.mean():.8g} gap={info['relative_gap']:.2g}", flush=True)
        pd.DataFrame(rows).to_csv(output_root / "cv_search_folds.csv", index=False)
        del X, y, V, truth
    losses = np.array([np.mean(s) for s in scores])
    j = int(losses.argmin())
    pd.DataFrame([dict(c=c, alpha=a, n_segments=len(scores[i]),
                       mean_RMSE=losses[i], selected=(i == j))
                  for i, (c, a) in enumerate(grid)]).to_csv(
                      output_root / "cv_search_grid.csv", index=False)
    return grid[j], {k: LinearModel(saved[k, j]) for k, _, _ in folds}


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
        / "svr_poly2" / "spatial" / training_mode / group_name
    )
    output_root.mkdir(parents=True, exist_ok=True)

    percentages_in_group = sorted({int(r["percentage"]) for r in records})
    subjects = sorted({int(r["subject"]) for r in records})

    dev_subjects, test_subjects, folds = load_split_manifest(
        args.split_csv, subjects, n_splits=5
    )

    print(
        f"\n===== Spatial linear SVR | {group_name} | "
        f"percentages={percentages_in_group} ====="
    )
    print(
        f"Training subjects: {len(dev_subjects)}; "
        f"independent test subjects: {len(test_subjects)}"
    )

    all_validation_metrics = []

    (c, alpha), selected_models = search_grid(records, folds, output_root, args)
    print(f"Selected c={c:g}, alpha={alpha:g}")
    # Reuse the selected coefficients from each fold, without refitting.
    for fold_idx, _, valid_subjects in folds:
        valid_records = [r for r in records if r["subject"] in valid_subjects]
        model = selected_models[fold_idx]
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
    final_model, fit_info = fit_svr(X_dev, y_dev, c, alpha, tol=args.gap_tol)
    model_data = dict(**fit_info, weights=final_model.theta[:-1].tolist(),
                      intercept=float(final_model.theta[-1]), gap_tolerance=args.gap_tol,
                      selection="minimum mean validation segment RMSE across all five folds",
                      features="masked channels 2 through 7 in file order, original units")
    with (output_root / "model.json").open("w") as f:
        json.dump(model_data, f, indent=2, allow_nan=False)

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
        "method": "SVR",
        "kernel": "polynomial_degree_2",
        "model": model_data,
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
        description="Spatial linear SVR reconstruction using six neighboring EEG channels."
    )
    parser.add_argument(
        "--data-dir", required=True,
        help="Dataset root containing missing_segments.csv and FIF files."
    )
    parser.add_argument(
        "--metadata-csv", default=None,
        help="Optional metadata CSV path (default: DATA_DIR/missing_segments.csv)."
    )
    parser.add_argument("--output-dir", default="cv_results")
    parser.add_argument(
        "--split-csv", required=True,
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
    parser.add_argument("--c-grid", type=float, nargs="+", default=[.01,.1,1,10,100,1000])
    parser.add_argument("--alpha-grid", type=float, nargs="+", default=[0,.01,.05,.1,.2,.5])
    parser.add_argument("--gap-tol", type=float, default=1e-5)
    parser.add_argument("--percentage", type=int, help="Run a single separate percentage")
    args = parser.parse_args()
    if not (0 < args.gap_tol < 1 and all(np.isfinite(c) and c > 0 for c in args.c_grid)
            and all(np.isfinite(a) and a >= 0 for a in args.alpha_grid)):
        parser.error("Require positive c, nonnegative alpha, and 0 < gap-tol < 1")
    if args.percentage is not None and args.training_mode != "separate":
        parser.error("--percentage requires --training-mode separate")

    data_dir = Path(args.data_dir).expanduser().resolve()
    metadata = load_metadata(data_dir, args.metadata_csv)

    if args.percentage is not None:
        metadata = metadata[metadata["percentage"] == args.percentage]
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
