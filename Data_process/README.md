# GRAIN 数据预处理、构建与训练

本目录将基因 x 细胞（或样本）表达矩阵转换为 GRAIN 可训练的数据，完整流程为：

1. 过滤低表达基因并进行 CP10k + log1p 标准化；
2. 使用 TF 列表和已知 TF-target 边构建节点、边和数值索引；
3. 从正样本边生成训练、验证和测试集，以及等量负样本；
4. 将这些文件显式传给 `GRAIN_main.py` 训练和评估。

## 前提

激活项目使用的环境：

输入表达矩阵必须为 CSV/TSV，采用基因 x 细胞方向：

- 第一列是唯一且非空的基因 ID；
- 后续每列是一个细胞或样本；
- 表达值必须是有限数值；
- CP10k 标准化要求输入为非负原始表达量。


## 1. 表达矩阵预处理

脚本：`normalize_and_filter_expression.py`

默认规则：删除在少于 `ceil(0.01 x 细胞数)` 个细胞中表达值大于 0 的基因；随后按细胞 CP10k 标准化，并执行 `log1p`。

```bash
python Data_process/normalize_and_filter_expression.py \
  --input path/to/raw_expression.csv \
  --output path/to/run/expression_cp10k_log1p.csv
```


## 2. 构建 GRAIN 节点与正样本边

脚本：`build_grain_dataset.py`

表达矩阵的基因行顺序定义了所有节点的 0-based 索引。脚本仅保留同时满足以下条件的边：TF 在 TF 列表和表达矩阵中，且 Target 在表达矩阵中。重复边会被删除。

```bash
python Data_process/build_grain_dataset.py \
  --expression path/to/run/expression_cp10k_log1p.csv \
  --tf-list path/to/tf_list.csv \
  --edges path/to/tf_target_edges.csv \
  --output-dir path/to/run/grain_dataset
```

默认使用 TF 文件的第一列。若 TF 文件含表头且 TF 不在第一列，使用 `--tf-column` 指定列名。

输出：

| 文件 | 内容 |
| --- | --- |
| `BL--ExpressionData.csv` | 处理后的基因 x 细胞表达矩阵 |
| `TF.csv` | 保留的 TF 名称及其节点索引 |
| `Target.csv` | 所有基因及其节点索引 |
| `BL--network.csv` | 基因名形式的筛选后 TF-target 边，无表头 |
| `Label.csv` | 数值索引形式的正样本边 |
| `filter_report.json` | 基因、TF 和边的筛选统计 |

`Label.csv` 的最左列只是 CSV 行号；模型使用 `TF` 和 `Target` 两列。索引始终来自同一次运行生成的 `Target.csv`。

## 3. 生成训练、验证和测试标签

脚本：`split_grain_labels.py`

脚本从第二步的 `Label.csv` 读取正样本，随机产生不与任一正样本重合的负样本。默认正负比例为 1:1，并对每一类按 60%/20%/20% 划分训练、验证和测试集。

```bash
python Data_process/split_grain_labels.py \
  --labels path/to/run/grain_dataset/Label.csv \
  --tf-file path/to/run/grain_dataset/TF.csv \
  --target-file path/to/run/grain_dataset/Target.csv \
  --output-dir path/to/run/splits \
  --seed 8
```

可使用 `--negative-ratio`、`--train-proportion` 和 `--validation-proportion` 调整采样与划分。输出目录包含 `Train_set.csv`、`Validation_set.csv` 和 `Test_set.csv`，均含 `TF,Target,Label` 列。



## 小麦示例：IWGSCv2p1

仓库包含与小麦 `TraesCS...` 基因 ID 兼容的专用资源：

- `Data_process/wheat_data_process/TF_list.csv`，TF 列名为 `IWGSCv2p1`；
- `Data_process/wheat_data_process/updated_TF_Target_gold.csv`，前两列为 `TF,Target`。



## 水稻资源

水稻资源位于 `Data_process/rice_data_process/`：



