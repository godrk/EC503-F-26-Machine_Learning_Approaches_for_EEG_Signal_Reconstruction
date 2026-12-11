#!/usr/bin/env python3
"""Create subject-level train/test and missing-percentage-balanced CV splits.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def _subject_vectors(metadata):
    """Return subject order, percentage labels, and per-subject count vectors."""
    percentages = sorted(pd.to_numeric(metadata["percentage"], errors="raise").astype(int).unique())
    pivot = metadata.pivot_table(index="subject", columns="percentage", values="output_file",
                                 aggfunc="count", fill_value=0)
    pivot = pivot.reindex(columns=percentages, fill_value=0)
    return list(pivot.index.astype(int)), percentages, {
        int(subject): pivot.loc[subject].to_numpy(dtype=int) for subject in pivot.index
    }


def assign_stratified_groups(subjects, subject_vectors, n_groups, seed=42):
    """Greedy multi-dimensional balancing of subjects across percentage strata."""
    rng = np.random.default_rng(seed)
    tie_break = {int(s): float(rng.random()) for s in subjects}
    ordered = sorted(subjects,
                     key=lambda s: (-int(np.sum(subject_vectors[int(s)])), tie_break[int(s)]))
    n_strata = len(next(iter(subject_vectors.values())))
    total_by_stratum = np.sum([subject_vectors[int(s)] for s in subjects], axis=0)
    target_by_stratum = total_by_stratum / float(n_groups)
    target_subjects = len(subjects) / float(n_groups)

    groups = [[] for _ in range(n_groups)]
    loads = np.zeros((n_groups, n_strata), dtype=float)

    for subject in ordered:
        vector = subject_vectors[int(subject)].astype(float)
        candidate_scores = []
        for group_idx in range(n_groups):
            proposed_loads = loads.copy()
            proposed_loads[group_idx] += vector

            denom = np.maximum(target_by_stratum, 1.0)
            stratum_error = np.sum(((proposed_loads - target_by_stratum) / denom) ** 2)
            proposed_sizes = np.asarray([len(g) for g in groups], dtype=float)
            proposed_sizes[group_idx] += 1
            subject_error = np.sum(((proposed_sizes - target_subjects) /
                                    max(target_subjects, 1.0)) ** 2)
            total_target = max(float(np.sum(total_by_stratum)) / n_groups, 1.0)
            total_error = np.sum(((np.sum(proposed_loads, axis=1) - total_target) /
                                  total_target) ** 2)
            candidate_scores.append((stratum_error + 0.25 * subject_error + 0.05 * total_error,
                                     len(groups[group_idx]), group_idx))
        chosen = min(range(n_groups), key=lambda i: candidate_scores[i])
        groups[chosen].append(int(subject))
        loads[chosen] += vector
    return groups, loads.astype(int)


def find_unique_file(root, filename):
    direct = root / filename
    if direct.is_file():
        return direct
    matches = list(root.rglob(Path(filename).name))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    if len(matches) > 1:
        raise RuntimeError(f"Multiple files named {filename} found under {root}")
    return matches[0]


def organize_subject_files(metadata, data_root, output_root, dev_subjects, test_subjects):
    """Copy masked FIFs by percentage and clean FIFs once per subject/partition."""
    data_root = Path(data_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    for partition_name, subjects in (("train", dev_subjects), ("test", test_subjects)):
        partition_dir = output_root / partition_name
        partition_dir.mkdir(parents=True, exist_ok=True)
        subset = metadata[metadata.subject.isin(subjects)]

        clean_dir = partition_dir / "clean"
        clean_dir.mkdir(parents=True, exist_ok=True)
        clean_files = set()
        for row in subset.itertuples(index=False):
            clean_name = f"s{int(row.subject):03d}_ch{row.center}_clean-epo.fif"
            if clean_name not in clean_files:
                source = find_unique_file(data_root, clean_name)
                shutil.copy2(source, clean_dir / clean_name)
                clean_files.add(clean_name)

        copied_masked = 0
        for percentage, pct_rows in subset.groupby("percentage", sort=True):
            pct_dir = partition_dir / f"percentage_{int(percentage)}"
            pct_dir.mkdir(parents=True, exist_ok=True)
            for row in pct_rows.itertuples(index=False):
                masked_name = Path(str(row.output_file)).name
                source = find_unique_file(data_root, masked_name)
                shutil.copy2(source, pct_dir / masked_name)
                copied_masked += 1
        print(f"{partition_name}: copied {copied_masked} masked FIFs across percentage folders "
              f"and {len(clean_files)} clean FIFs into {clean_dir}")

    shutil.copy2(Path(args_metadata_path), output_root / "missing_segments.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-csv", required=True)
    parser.add_argument("--output-csv", default="subject_split_assignments.csv")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--organize-data-dir", default=None,
                        help="Optional source directory; copies files into train/test percentage folders.")
    parser.add_argument("--organized-output-dir", default="organized_data")
    args = parser.parse_args()

    metadata_path = Path(args.metadata_csv).expanduser().resolve()
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)
    metadata = pd.read_csv(metadata_path)
    required = {"subject", "center", "percentage", "output_file"}
    if missing := required - set(metadata.columns):
        raise ValueError(f"Metadata is missing columns: {sorted(missing)}")
    metadata["subject"] = pd.to_numeric(metadata.subject, errors="raise").astype(int)
    metadata["percentage"] = pd.to_numeric(metadata.percentage, errors="raise").astype(int)
    if metadata.subject.isna().any() or metadata.percentage.isna().any():
        raise ValueError("Subject IDs and percentages cannot be missing.")
    if not 0 < args.test_fraction < 1 or args.n_splits < 2:
        raise ValueError("test-fraction must be between 0 and 1; n-splits must be >= 2.")

    subjects, percentages, subject_vectors = _subject_vectors(metadata)
    subject_total_counts = {s: int(np.sum(subject_vectors[s])) for s in subjects}
    n_subjects = len(subjects)
    n_dev = int(round((1 - args.test_fraction) * n_subjects))
    n_dev = min(max(n_dev, args.n_splits), n_subjects - 1)
    n_test = n_subjects - n_dev

    # Keep the existing 80/20 subject-level partition. Select a fixed
    # number of test subjects while targeting per-percentage mix.
    test_target = metadata.groupby("percentage").size().reindex(percentages).to_numpy(dtype=float) * args.test_fraction
    ordered = sorted(subjects, key=lambda s: (-subject_total_counts[s], subjects.index(s)))
    selected_test = []
    remaining = ordered.copy()
    current = np.zeros(len(percentages), dtype=float)
    while len(selected_test) < n_test:
        slots_left = n_test - len(selected_test)
        best = min(remaining, key=lambda s: (
            np.sum(((current + subject_vectors[s] - test_target) / np.maximum(test_target, 1.0)) ** 2)
            + 0.02 * ((slots_left - 1) / max(n_test, 1)) ** 2,
            subjects.index(s)))
        selected_test.append(best)
        remaining.remove(best)
        current += subject_vectors[best]

    test_set = set(selected_test)
    dev_subjects = [s for s in subjects if s not in test_set]
    test_subjects = [s for s in subjects if s in test_set]

    fold_groups, fold_percentage_counts = assign_stratified_groups(
        dev_subjects, subject_vectors, args.n_splits, seed=args.seed
    )

    rows = []
    for order, subject in enumerate(subjects, start=1):
        rows.append({"stage": "subject_partition", "outer_fold": 0, "fold": 0,
                     "subject": subject,
                     "role": "development_pool" if subject not in test_set else "independent_test",
                     "subject_order": order, "record_count": subject_total_counts[subject]})
    for fold_idx, valid_subjects in enumerate(fold_groups, start=1):
        valid_set = set(valid_subjects)
        train = [s for s in dev_subjects if s not in valid_set]
        for subject in train:
            rows.append({"stage": "outer_cv", "outer_fold": fold_idx, "fold": 0,
                         "subject": subject, "role": "train", "record_count": subject_total_counts[subject]})
        for subject in valid_subjects:
            rows.append({"stage": "outer_cv", "outer_fold": fold_idx, "fold": 0,
                         "subject": subject, "role": "validation", "record_count": subject_total_counts[subject]})

    output = Path(args.output_csv).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)

    dev_records = sum(subject_total_counts[s] for s in dev_subjects)
    test_records = sum(subject_total_counts[s] for s in test_subjects)
    print(f"Total: {n_subjects} subjects, {len(metadata)} records")
    print(f"Train/development: {len(dev_subjects)} subjects, {dev_records} records")
    print(f"Independent test: {len(test_subjects)} subjects, {test_records} records")
    print("Per-percentage record counts:")
    for p_idx, percentage in enumerate(percentages):
        print(f"  {percentage}%: train={int(sum(subject_vectors[s][p_idx] for s in dev_subjects))}, "
              f"test={int(sum(subject_vectors[s][p_idx] for s in test_subjects))}")
    for fold_idx, group in enumerate(fold_groups, start=1):
        valid_count = int(np.sum(fold_percentage_counts[fold_idx - 1]))
        print(f"Fold {fold_idx}: validation={len(group)} subjects/{valid_count} records; "
              f"training={len(dev_subjects)-len(group)} subjects/{dev_records-valid_count} records; "
              f"validation by percentage={dict(zip(percentages, fold_percentage_counts[fold_idx - 1].tolist()))}")
    print(f"Saved split manifest: {output}")

    if args.organize_data_dir:
        global args_metadata_path
        args_metadata_path = metadata_path
        organize_subject_files(metadata, args.organize_data_dir,
                               args.organized_output_dir, dev_subjects, test_subjects)


if __name__ == "__main__":
    main()
