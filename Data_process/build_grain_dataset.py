"""Build GRAIN-compatible gene, TF, network, and label files.

The expression matrix must already be normalized and filtered.  Gene IDs in
the expression matrix define the node order and therefore the indices written
to ``TF.csv``, ``Target.csv``, and ``Label.csv``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter known TF-target edges to the expression gene set and create GRAIN files."
    )
    parser.add_argument("--expression", type=Path, required=True, help="Filtered gene-by-cell expression CSV/TSV.")
    parser.add_argument("--tf-list", type=Path, required=True, help="TF list; the first column is used by default.")
    parser.add_argument("--edges", type=Path, required=True, help="Known TF-target edge CSV with TF,Target columns.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for GRAIN files.")
    parser.add_argument("--tf-column", default=None, help="Optional TF-list column name (default: first column).")
    return parser.parse_args()


def read_expression(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Expression matrix not found: {path}")
    sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    matrix = pd.read_csv(path, index_col=0, sep=sep)
    if matrix.empty or matrix.shape[1] == 0:
        raise ValueError("Expression matrix must contain genes and at least one cell/sample column.")
    matrix.index = matrix.index.astype(str).str.strip()
    if (matrix.index == "").any() or matrix.index.duplicated().any():
        raise ValueError("Expression gene IDs must be non-empty and unique.")
    return matrix


def read_tf_list(path: Path, column: str | None) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"TF list not found: {path}")
    raw = pd.read_csv(path, header=None, dtype=str)
    if raw.shape[1] == 0:
        raise ValueError("TF list is empty.")

    if column is not None:
        header = pd.read_csv(path, nrows=0).columns.tolist()
        if column not in header:
            raise ValueError(f"TF column {column!r} not found. Available columns: {header}")
        values = pd.read_csv(path, usecols=[column], dtype=str).iloc[:, 0]
    else:
        values = raw.iloc[:, 0]

    values = values.dropna().astype(str).str.strip()
    # Drop a conventional header when the file was read without a header.
    values = values[~values.str.lower().isin({"gene_id", "gene", "tf", "tf_id"})]
    return list(pd.unique(values[values != ""]))


def read_edges(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Edge table not found: {path}")
    raw = pd.read_csv(path, header=None, dtype=str)
    if raw.shape[1] < 2:
        raise ValueError("Edge table must contain at least two columns: TF and Target.")
    edges = raw.iloc[:, :2].copy()
    edges.columns = ["TF", "Target"]
    first = edges.iloc[0].astype(str).str.strip().str.lower().tolist()
    if first == ["tf", "target"]:
        edges = edges.iloc[1:].copy()
    edges = edges.dropna()
    edges["TF"] = edges["TF"].astype(str).str.strip()
    edges["Target"] = edges["Target"].astype(str).str.strip()
    edges = edges[(edges["TF"] != "") & (edges["Target"] != "")]
    return edges.drop_duplicates(ignore_index=True)


def build_files(expression: pd.DataFrame, tf_list: list[str], edges: pd.DataFrame, output_dir: Path) -> dict:
    gene_ids = list(expression.index)
    gene_to_index = {gene: index for index, gene in enumerate(gene_ids)}
    gene_set = set(gene_ids)
    tf_set = set(tf_list)

    # Keep TF order identical to the expression matrix node order.
    tf_present = [gene for gene in gene_ids if gene in tf_set]
    tf_present_set = set(tf_present)

    edge_tf_in_tf_list = edges["TF"].isin(tf_present_set)
    edge_target_in_expression = edges["Target"].isin(gene_set)
    filtered_edges = edges.loc[edge_tf_in_tf_list & edge_target_in_expression, ["TF", "Target"]].copy()
    filtered_edges = filtered_edges.drop_duplicates(ignore_index=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    expression.to_csv(output_dir / "BL--ExpressionData.csv", index=True)

    tf_table = pd.DataFrame({"TF": tf_present, "index": [gene_to_index[g] for g in tf_present]})
    target_table = pd.DataFrame({"Gene": gene_ids, "index": list(range(len(gene_ids)))})
    tf_table.to_csv(output_dir / "TF.csv", index=True)
    target_table.to_csv(output_dir / "Target.csv", index=True)

    # Human-readable filtered network, matching the benchmark's two-column,
    # headerless BL--network.csv convention.
    filtered_edges.to_csv(output_dir / "BL--network.csv", header=False, index=False)

    # Numeric labels consumed by GRAIN: indices always come from Target.csv.
    labels = filtered_edges.assign(
        TF=filtered_edges["TF"].map(gene_to_index),
        Target=filtered_edges["Target"].map(gene_to_index),
    ).astype({"TF": "int64", "Target": "int64"})
    labels.to_csv(output_dir / "Label.csv", index=True)

    report = {
        "expression_genes": len(gene_ids),
        "tf_list_entries": len(tf_list),
        "tf_present_in_expression": len(tf_present),
        "known_edges_input": len(edges),
        "edges_kept": len(filtered_edges),
        "edges_removed_tf_not_in_expression_or_tf_list": int((~edge_tf_in_tf_list).sum()),
        "edges_removed_target_not_in_expression": int((~edge_target_in_expression).sum()),
        "expression_matrix_shape": [int(expression.shape[0]), int(expression.shape[1])],
        "index_definition": "0-based row position in BL--ExpressionData.csv / Target.csv",
    }
    (output_dir / "filter_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    args = parse_args()
    expression = read_expression(args.expression)
    tf_list = read_tf_list(args.tf_list, args.tf_column)
    edges = read_edges(args.edges)
    report = build_files(expression, tf_list, edges, args.output_dir)
    print(
        f"Built {report['expression_genes']} genes, {report['tf_present_in_expression']} TFs, "
        f"and {report['edges_kept']} filtered edges."
    )
    print(f"Outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
