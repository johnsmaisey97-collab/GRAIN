# GRAIN

GRAIN is a graph contrastive learning model for inferring transcription factor (TF)-target gene regulatory networks. It takes a gene x cell expression matrix, a TF node list, and TF-target edges with positive and negative labels as input. After training, it reports validation and test AUC/AUPR scores and predicts unlabelled TF-target edges.

## Repository structure

| Path | Description |
| --- | --- |
| `GRAIN_main.py` | Entry point for training, evaluation, and unlabelled-edge prediction |
| `Data_process/` | Expression preprocessing, GRAIN input construction, and label splitting |
| `Benchmark Datasets/` | Example expression matrix, TF table, and known regulatory network |
| `Data/` | Existing benchmark train/validation/test labels |
| `model/` | Default directory for model checkpoints |

## Environment

The project has been tested with Python 3.8, PyTorch 1.12.1, and CUDA 11.3. Install the dependencies with:

```bash
pip install -r requirements.txt
```

## Data preparation

Prepare a single-cell transcriptomics dataset. An example expression matrix is available at:

`Benchmark Datasets/rice_spike Dataset/root/TFs+1000/BL--ExpressionData.csv`

The model requires the following files:

`BL--ExpressionData.csv`, `BL--network.csv`, `Label.csv`, `Target.csv`, and `TF.csv`.

These files can be generated from user-provided single-cell transcriptomics data. See [Data_process/README.md](Data_process/README.md) for the preprocessing workflow. The workflow also provides `split_grain_labels.py`, which generates a 1:1 ratio of positive and negative edges and creates train/validation/test splits.

## Training

Pass the data paths explicitly to avoid relying on the benchmark paths configured by the main program:

```bash
CUDA_VISIBLE_DEVICES=0 python GRAIN_main.py \
  --device cuda:0 \
  --exp_file path/to/grain_dataset/BL--ExpressionData.csv \
  --tf_file path/to/grain_dataset/TF.csv \
  --train_file path/to/splits/Train_set.csv \
  --val_file path/to/splits/Validation_set.csv \
  --test_file path/to/splits/Test_set.csv \
  --ckpt_out model/grain_best.pkl
```

## Results

During training, the program reports the best validation AUC and the final test AUC/AUPR. The best model is saved to the path specified by `--ckpt_out`. The program then scores unlabelled TF-target pairs.

## Notes

- CP10k + log1p preprocessing is intended only for non-negative raw expression values. Do not apply it again to an already standardized or log-transformed matrix.
- The TF list, regulatory edges, and expression matrix must use the same species and gene ID version. For example, rice IDs such as `LOC_Os...` cannot be mixed directly with wheat IDs such as `TraesCS...`.
- The benchmark data is provided for example usage and workflow validation. For formal performance evaluation, use independently sourced and traceable regulatory edges and data splits.
