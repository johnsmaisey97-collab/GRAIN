"""Create GRAIN train/validation/test edge splits from a generated Label.csv.

Positive edges come from Label.csv. Negative edges are sampled only from TFs
listed in TF.csv and targets listed in Target.csv, excluding every positive
edge. The resulting CSV files include the TF, Target, and Label columns that
GRAIN_main.py consumes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create balanced GRAIN edge-data splits.")
    parser.add_argument("--labels", type=Path, required=True, help="Generated Label.csv with TF and Target columns.")
    parser.add_argument("--tf-file", type=Path, required=True, help="Generated TF.csv with an index column.")
    parser.add_argument("--target-file", type=Path, required=True, help="Generated Target.csv with an index column.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for Train_set.csv, Validation_set.csv, and Test_set.csv.")
    parser.add_argument("--seed", type=int, default=8, help="Random seed for negative sampling and splitting.")
    parser.add_argument("--negative-ratio", type=float, default=1.0, help="Negatives per positive edge (default: 1).")
    parser.add_argument("--train-proportion", type=float, default=0.6, help="Fraction of each class assigned to training.")
    parser.add_argument("--validation-proportion", type=float, default=0.2, help="Fraction of each class assigned to validation.")
    return parser.parse_args()


def validate_node_tables(tf_file: Path, target_file: Path) -> tuple[np.ndarray, int]:
    tf_table = pd.read_csv(tf_file, index_col=0)
    target_table = pd.read_csv(target_file, index_col=0)
    if "index" not in tf_table.columns or "index" not in target_table.columns:
        raise ValueError("TF.csv and Target.csv must each contain an 'index' column.")

    tf_indices = tf_table["index"].to_numpy(dtype=np.int64)
    target_indices = target_table["index"].to_numpy(dtype=np.int64)
    if len(tf_indices) == 0 or len(target_indices) == 0:
        raise ValueError("TF.csv and Target.csv must not be empty.")
    if len(np.unique(tf_indices)) != len(tf_indices):
        raise ValueError("TF.csv contains duplicate indices.")
    expected_targets = np.arange(len(target_indices), dtype=np.int64)
    if not np.array_equal(np.sort(target_indices), expected_targets):
        raise ValueError("Target.csv indices must be a contiguous 0-based range.")
    return tf_indices, len(target_indices)


def sample_negatives(
    positive_pairs: np.ndarray,
    tf_indices: np.ndarray,
    num_genes: int,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    positive_set = {tuple(pair) for pair in positive_pairs.tolist()}
    max_candidates = len(tf_indices) * num_genes - len(positive_set)
    if count > max_candidates:
        raise ValueError(f"Requested {count} negatives but only {max_candidates} valid TF-target pairs exist.")

    negatives: set[tuple[int, int]] = set()
    while len(negatives) < count:
        tf = int(tf_indices[rng.integers(len(tf_indices))])
        target = int(rng.integers(num_genes))
        pair = (tf, target)
        if pair not in positive_set:
            negatives.add(pair)
    return np.asarray(sorted(negatives), dtype=np.int64)


def class_split(pairs: np.ndarray, train_proportion: float, validation_proportion: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shuffled = pairs[rng.permutation(len(pairs))]
    train_end = int(np.floor(len(shuffled) * train_proportion))
    validation_end = train_end + int(np.floor(len(shuffled) * validation_proportion))
    return shuffled[:train_end], shuffled[train_end:validation_end], shuffled[validation_end:]


def to_frame(positive_pairs: np.ndarray, negative_pairs: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    pairs = np.vstack([positive_pairs, negative_pairs])
    labels = np.concatenate([np.ones(len(positive_pairs), dtype=np.int64), np.zeros(len(negative_pairs), dtype=np.int64)])
    order = rng.permutation(len(pairs))
    return pd.DataFrame({"TF": pairs[order, 0], "Target": pairs[order, 1], "Label": labels[order]})


def main() -> None:
    args = parse_args()
    if args.negative_ratio <= 0:
        raise ValueError("--negative-ratio must be greater than zero.")
    if not 0 < args.train_proportion < 1 or not 0 <= args.validation_proportion < 1:
        raise ValueError("Split proportions must be in [0, 1], with train proportion greater than zero.")
    if args.train_proportion + args.validation_proportion >= 1:
        raise ValueError("--train-proportion plus --validation-proportion must be less than 1.")

    tf_indices, num_genes = validate_node_tables(args.tf_file, args.target_file)
    labels = pd.read_csv(args.labels, usecols=["TF", "Target"]).drop_duplicates(ignore_index=True)
    positive_pairs = labels.to_numpy(dtype=np.int64)
    if len(positive_pairs) == 0:
        raise ValueError("Label.csv contains no positive edges.")
    if not np.isin(positive_pairs[:, 0], tf_indices).all():
        raise ValueError("Label.csv contains TF indices not present in TF.csv.")
    if positive_pairs[:, 1].min() < 0 or positive_pairs[:, 1].max() >= num_genes:
        raise ValueError("Label.csv target indices fall outside Target.csv.")

    rng = np.random.default_rng(args.seed)
    negative_count = int(round(len(positive_pairs) * args.negative_ratio))
    negative_pairs = sample_negatives(positive_pairs, tf_indices, num_genes, negative_count, rng)
    pos_train, pos_validation, pos_test = class_split(
        positive_pairs, args.train_proportion, args.validation_proportion, rng
    )
    neg_train, neg_validation, neg_test = class_split(
        negative_pairs, args.train_proportion, args.validation_proportion, rng
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_tables = {
        "Train_set.csv": to_frame(pos_train, neg_train, rng),
        "Validation_set.csv": to_frame(pos_validation, neg_validation, rng),
        "Test_set.csv": to_frame(pos_test, neg_test, rng),
    }
    for name, table in split_tables.items():
        table.to_csv(args.output_dir / name, index=True)

    print(
        f"Created {len(positive_pairs)} positive and {len(negative_pairs)} negative edges "
        f"with seed {args.seed}."
    )
    for name, table in split_tables.items():
        print(f"{name}: {len(table)} rows, labels={table['Label'].value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
