"""Filter lowly expressed genes and apply CP10k plus log1p normalization.

The input matrix must be a CSV or TSV in gene-by-cell orientation: rows are
genes, columns are cells or samples, and the first column stores gene IDs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Remove genes expressed in fewer than 1% of cells, then apply "
            "per-cell CP10k normalization and log1p transformation."
        )
    )
    parser.add_argument("--input", type=Path, required=True, help="Gene-by-cell CSV or TSV matrix.")
    parser.add_argument("--output", type=Path, required=True, help="Output gene-by-cell CSV matrix.")
    parser.add_argument(
        "--removed-genes",
        type=Path,
        default=None,
        help="Optional CSV path for IDs of genes removed by the expression prevalence filter.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Optional JSON path for processing metadata.",
    )
    parser.add_argument(
        "--min-expressed-proportion",
        type=float,
        default=0.01,
        help="Minimum fraction of cells with expression > threshold (default: 0.01).",
    )
    parser.add_argument(
        "--expression-threshold",
        type=float,
        default=0.0,
        help="A value must be strictly greater than this to count as expressed (default: 0).",
    )
    parser.add_argument(
        "--target-sum",
        type=float,
        default=10_000.0,
        help="Target total expression per cell for CP10k normalization (default: 10000).",
    )
    parser.add_argument(
        "--no-log1p",
        action="store_true",
        help="Write CP10k-normalized values without applying log1p.",
    )
    return parser.parse_args()


def separator_for(path: Path) -> str:
    if path.suffix.lower() in {".tsv", ".txt"}:
        return "\t"
    if path.suffix.lower() != ".csv":
        raise ValueError("Input must be a .csv, .tsv, or .txt file.")
    return ","


def load_expression_matrix(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Input matrix was not found: {path}")

    if path.suffix.lower() in {".h5", ".hdf5"}:
        try:
            import scanpy as sc
        except ImportError as error:
            raise ImportError(
                "Reading 10x H5 requires scanpy. Install it with `pip install scanpy`."
            ) from error
        adata = sc.read_10x_h5(path)
        # scanpy stores 10x data as cells x genes; GRAIN uses genes x cells.
        matrix = pd.DataFrame(
            adata.X.T.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X).T,
            index=adata.var_names.astype(str),
            columns=adata.obs_names.astype(str),
        )
    else:
        matrix = pd.read_csv(path, index_col=0, sep=separator_for(path))
    if matrix.empty or matrix.shape[1] == 0:
        raise ValueError("Input matrix must contain at least one gene and one cell/sample column.")
    if matrix.index.hasnans or (matrix.index.astype(str).str.strip() == "").any():
        raise ValueError("The first column must contain a non-empty gene ID for every row.")
    if matrix.index.duplicated().any():
        duplicates = matrix.index[matrix.index.duplicated()].unique().tolist()
        preview = ", ".join(map(str, duplicates[:5]))
        raise ValueError(f"Duplicate gene IDs are not allowed. Examples: {preview}")

    try:
        matrix = matrix.apply(pd.to_numeric, errors="raise").astype(np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("All expression columns must be numeric.") from error

    values = matrix.to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Expression values must be finite; remove NaN or infinity before preprocessing.")
    return matrix


def preprocess(
    matrix: pd.DataFrame,
    target_sum: float,
    log1p: bool,
    min_expressed_proportion: float = 0.01,
    expression_threshold: float = 0.0,
) -> tuple[pd.DataFrame, pd.Index]:
    if target_sum <= 0:
        raise ValueError("--target-sum must be greater than zero.")
    if not 0 <= min_expressed_proportion <= 1:
        raise ValueError("--min-expressed-proportion must be between 0 and 1.")

    min_cells = max(1, int(np.ceil(matrix.shape[1] * min_expressed_proportion)))
    expressed_cells = (matrix > expression_threshold).sum(axis=1)
    low_expression_mask = expressed_cells < min_cells
    removed_genes = matrix.index[low_expression_mask]
    filtered = matrix.loc[~low_expression_mask].copy()
    if filtered.empty:
        raise ValueError("All genes were removed by the expression prevalence filter.")

    if (filtered < 0).any(axis=None):
        raise ValueError(
            "Negative expression values remain after filtering. CP10k normalization requires "
            "non-negative input; check whether the matrix is already transformed."
        )

    library_sizes = filtered.sum(axis=0)
    invalid_cells = library_sizes.index[library_sizes <= 0].tolist()
    if invalid_cells:
        preview = ", ".join(map(str, invalid_cells[:5]))
        raise ValueError(
            "CP10k normalization is undefined for cells with a non-positive total after filtering. "
            f"Examples: {preview}"
        )

    normalized = filtered.div(library_sizes, axis=1).mul(target_sum)
    if log1p:
        normalized = np.log1p(normalized)
    return normalized.astype(np.float32), removed_genes


def main() -> None:
    args = parse_args()
    matrix = load_expression_matrix(args.input)
    normalized, removed_genes = preprocess(
        matrix,
        args.target_sum,
        not args.no_log1p,
        args.min_expressed_proportion,
        args.expression_threshold,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(args.output, float_format="%.7g")

    removed_path = args.removed_genes or args.output.with_name(
        f"{args.output.stem}_removed_low_expression_genes.csv"
    )
    removed_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"gene_id": removed_genes}).to_csv(removed_path, index=False)

    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "orientation": "genes_by_cells",
        "genes_before_filtering": int(matrix.shape[0]),
        "genes_removed_for_low_expression": int(len(removed_genes)),
        "genes_after_filtering": int(normalized.shape[0]),
        "cells": int(normalized.shape[1]),
        "expression_filter_rule": (
            "remove a gene when fewer than min_expressed_proportion of cells/samples "
            "have values > expression_threshold"
        ),
        "min_expressed_proportion": args.min_expressed_proportion,
        "expression_threshold": args.expression_threshold,
        "normalization": "CP10k followed by log1p" if not args.no_log1p else "CP10k",
        "target_sum": args.target_sum,
    }
    summary_path = args.summary or args.output.with_name(f"{args.output.stem}_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        "Processed "
        f"{summary['genes_before_filtering']} genes x {summary['cells']} cells; "
        f"removed {summary['genes_removed_for_low_expression']} low-expression genes."
    )
    print(f"Normalized matrix: {args.output}")
    print(f"Removed genes: {removed_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
