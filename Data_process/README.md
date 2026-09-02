# GRAIN Data Preprocessing, Construction, and Training

This directory converts a gene x cell (or sample) expression matrix into data that can be used to train GRAIN. The complete workflow is:

1. Filter low-expression genes and apply CP10k + log1p normalization.
2. Use a TF list and known TF-target edges to construct nodes, edges, and numeric indices.
3. Generate training, validation, and test sets from positive edges, together with an equal number of negative samples.
4. Pass these files explicitly to `GRAIN_main.py` for training and evaluation.

## Prerequisites

Activate the environment used by the project.

The input expression matrix must be a CSV or TSV file in the gene x cell orientation:

- The first column contains unique, non-empty gene IDs.
- Each subsequent column represents one cell or sample.
- Expression values must be finite numeric values.
- CP10k normalization requires non-negative raw expression values.

## 1. Expression matrix preprocessing

Script: `normalize_and_filter_expression.py`

By default, the script removes genes expressed above zero in fewer than `ceil(0.01 x number of cells)` cells. It then applies CP10k normalization per cell followed by `log1p` transformation.

```bash
python Data_process/normalize_and_filter_expression.py \
  --input path/to/raw_expression.csv \
  --output path/to/run/expression_cp10k_log1p.csv
```

## 2. Constructing GRAIN nodes and positive edges

Script: `build_grain_dataset.py`

The gene row order in the expression matrix defines the 0-based indices for all nodes. The script retains an edge only when its TF is present in both the TF list and expression matrix, and its target is present in the expression matrix. Duplicate edges are removed.

```bash
python Data_process/build_grain_dataset.py \
  --expression path/to/run/expression_cp10k_log1p.csv \
  --tf-list path/to/tf_list.csv \
  --edges path/to/tf_target_edges.csv \
  --output-dir path/to/run/grain_dataset
```

The first column of the TF file is used by default. If the file has a header and the TF column is not the first column, specify its name with `--tf-column`.

Outputs:

| File | Description |
| --- | --- |
| `BL--ExpressionData.csv` | Processed gene x cell expression matrix |
| `TF.csv` | Retained TF names and their node indices |
| `Target.csv` | All genes and their node indices |
| `BL--network.csv` | Filtered TF-target edges in gene-name format, without a header |
| `Label.csv` | Positive edges in numeric-index format |
| `filter_report.json` | Filtering statistics for genes, TFs, and edges |

The leftmost column in `Label.csv` is only the CSV row index; the model uses the `TF` and `Target` columns. Indices must always originate from the `Target.csv` generated in the same run.

## 3. Generating training, validation, and test labels

Script: `split_grain_labels.py`

The script reads positive samples from the `Label.csv` created in step 2 and randomly generates negative samples that do not overlap with any positive edge. By default, it uses a 1:1 positive-to-negative ratio and splits each class into 60%/20%/20% training, validation, and test sets.

```bash
python Data_process/split_grain_labels.py \
  --labels path/to/run/grain_dataset/Label.csv \
  --tf-file path/to/run/grain_dataset/TF.csv \
  --target-file path/to/run/grain_dataset/Target.csv \
  --output-dir path/to/run/splits \
  --seed 8
```

Use `--negative-ratio`, `--train-proportion`, and `--validation-proportion` to adjust sampling and splitting. The output directory contains `Train_set.csv`, `Validation_set.csv`, and `Test_set.csv`, each with `TF`, `Target`, and `Label` columns.

## Wheat example: IWGSCv2p1

The repository contains dedicated resources compatible with wheat `TraesCS...` gene IDs:

- `Data_process/wheat_data_process/TF_list.csv`, with the TF column named `IWGSCv2p1`.
- `Data_process/wheat_data_process/updated_TF_Target_gold.csv`, whose first two columns are `TF,Target`.

## Rice resources

Rice resources are located in `Data_process/rice_data_process/`.
