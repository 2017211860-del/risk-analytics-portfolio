# 存量循环授信客户月度调额与额度策略回测

以 Home Credit 历史账单建立月度信用账户快照，用三个月 DPD30+ 估计风险，在同一授信预算下比较不同提额策略。见 [建模报告](建模报告.md) 和 [简历话术](简历话术.md)。

## 复现

在项目目录使用 Python 3.11 或更高版本。将竞赛的 `credit_card_balance.csv` 放在 data 目录。当前工作区已有数据，首次复现也可从竞赛下载或使用公开镜像的单文件 ZIP。 [竞赛数据](https://www.kaggle.com/competitions/home-credit-default-risk/data) · [单文件镜像](https://www.kaggle.com/datasets/megancrenshaw/home-credit-default-risk)

```powershell
python -m pip install -r requirements.txt
$env:OMP_NUM_THREADS = '4'
python run.py
```

支持 `--input` 和 `--output` 指定路径。开发时已用 UCI 信用卡数据测试一月期流程，若本地有该数据可用 `python run.py --source uci --input ../credit-risk/data/uci.zip --output results-uci`。主报告与简历使用 Home Credit 三个月实验。

## 产物

- [数据和标签切分](results/splits.csv)、[本次运行字段与数据规模](results/run_metadata.json)、[模型指标](results/model_metrics.csv)
- [逐月等预算策略](results/policy_by_month.csv)、[提款率与情景损失](results/loss_scenarios.csv)、[观察到的额度变化](results/observed_actions.csv)
- [账户月级动作](results/actions.csv.gz)和[模型与校准器](results/models.joblib)

[提额池分群指标](results/segment_metrics.csv)用于检查稀少正类下的表现。主实验的提额准入池仅有 2 个后续 DPD30+ 样本。
