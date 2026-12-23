# 电商支付反欺诈与审核策略回测

基于 IEEE-CIS/Vesta 交易标签，比较单笔特征、严格历史行为特征、规则队列和规则加模型队列。完整说明见 [建模报告](建模报告.md)，简历与面试表述见 [简历话术](简历话术.md)。

## 复跑

在 PowerShell 中进入本目录。已下载数据时可跳过下载步骤。

```powershell
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data | Out-Null
curl.exe -fL 'https://data.openml.org/datasets/0004/46858/dataset_46858.pq' -o data/ieee.parquet
python run.py
```

本工作区的 PyArrow 与 XGBoost 分别在本项目和上一项目信用风控实验的本地依赖目录，可直接使用当前 Python 环境。

```powershell
$env:PYTHONPATH = (Resolve-Path .deps).Path + ';' + (Resolve-Path ../credit-risk/.deps).Path
python run.py
```

持有竞赛原文件时也可使用 `python run.py --transactions data/train_transaction.csv --identity data/train_identity.csv --output results-kaggle`。

## 结果文件

- [样本与相对日切分](results/splits.csv)、[原始字段缺失率](results/missingness.csv)及[输入文件校验值](results/input_sha256.txt)。
- [排序模型指标](results/model_metrics.csv)、[策略回测指标](results/review_metrics.csv)、[OOT PR 曲线](results/oot_pr.png)及[规则阈值](results/rule_thresholds.csv)。
- 模型、特征频率映射和逐笔 OOT 分数同时保存于 results，可复查排序与审核名单。

数据来源为 [OpenML 原始字段副本](https://www.openml.org/d/46858) 和 [IEEE-CIS 竞赛数据说明](https://www.kaggle.com/c/ieee-fraud-detection/data)。

