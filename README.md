# GRAIN

GRAIN 是用于转录因子（TF）-靶基因调控网络推断的图对比学习模型。它以基因 x 细胞表达矩阵、TF 节点和带正负标签的 TF-target 边为输入，训练后输出验证集和测试集的 AUC/AUPR，并可预测未标注的 TF-target 边。

## 目录

| 路径 | 用途 |
| --- | --- |
| `GRAIN_main.py` | 训练、评估和未标注边预测入口 |
| `Data_process/` | 表达矩阵预处理、GRAIN 文件构建与标签切分 |
| `Benchmark Datasets/` | 示例表达矩阵、TF 表和已知网络 |
| `Data/` | 已有 benchmark 的训练/验证/测试标签 |
| `model/` | 默认模型权重输出目录 |

## 环境

项目已在 Python 3.8、PyTorch 1.12.1 和 CUDA 11.3 环境中验证。安装依赖：

```bash
pip install -r requirements.txt
```

## 数据准备
用户需要准备单细胞转录组数据
形式见Benchmark Datasets/rice_spike Dataset/root/TFs+1000/BL--ExpressionData.csv

模型输入需要BL--ExpressionData.csv；BL--network.csv；Label.csv；Target.csv；TF.csv

这些通过用户输入的单细胞转录组数据构建，数据处理方法见 [Data_process/README.md](Data_process/README.md)。该流程还提供 `split_grain_labels.py`，用于从正样本边生成 1:1 正负样本及 train/validation/test split。

## 训练

显式传入数据路径，避免依赖主程序的 benchmark 默认路径：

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


## 结果

训练过程输出验证集最佳 AUC、最终测试集 AUC/AUPR，并将最佳模型保存到 `--ckpt_out` 指定的位置。程序会继续对未标注 TF-target 对进行评分。

## 注意事项

- 预处理脚本的 CP10k + log1p 仅适用于非负原始表达量；已标准化或已 log 变换的矩阵不应重复处理。
- TF 列表、调控边和表达矩阵必须属于同一物种和基因 ID 版本。例如水稻 `LOC_Os...` 与小麦 `TraesCS...` 不能直接混用。
- benchmark 数据用于示例和流程验证；正式性能评估应使用独立且可追溯的已知调控边与数据划分。
