# 两个信贷风控项目：信用卡逾期预测和信贷申请评分卡

## 数据选择

| 项目 | 实验数据 | 标签与样本边界 |
| --- | --- | --- |
| 信用卡逾期预测与模型融合 | [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | 30,000 个账户，使用历史六个月账单、还款状态和实还金额预测次月违约。原图目标是未来六个月，公开标签的预测窗口为一个月。该数据没有可用于独立跨期测试的账户观察日期。 |
| 信贷申请评分卡与规则 | [LendingClub 2007–2011 教材数据说明](https://bigthinking.io/btFiles/training/MLIntroWorkBook.pdf#page=16) | 使用已放款且状态为 Fully Paid 或 Charged Off 的贷款。坏样本定义为核销。按放款月份做前后分离的回溯 OOT，只有已放款样本的历史结果，审批指标是样本内策略模拟。 |

## 运行

在 PowerShell 中进入本目录。当前工作区已下载两份数据。新环境可使用以下命令重建。

```powershell
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data | Out-Null
curl.exe -fL 'https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip' -o data/uci.zip
curl.exe -fL 'https://bigthinking.io/btFiles/training/data/LoanData.csv' -o data/lending.csv
python run.py all
```

当前工作区的 XGBoost 已安装在本项目的 .deps 目录，使用现有环境可直接运行。

```powershell
$env:PYTHONPATH = (Resolve-Path .deps).Path
python run.py all
```

也可以用 `behavior` 或 `lending` 单独运行。结果写入 results。

## 实验流程

- **信用卡项目**使用固定种子的分层 60/20/20 划分。原始行为变量的逻辑回归提供基线。派生历史逾期次数、最严重逾期、还款变动和额度使用率。对数值特征分箱，缺失单独成箱，再用训练集 IV、验证集 PSI 和训练集相关性筛选。比较代价敏感 XGBoost、五个 bootstrap 模型的 Bagging、边界 SMOTE 加线性 SVM、验证集加权 LR Blending 与秩均值融合。测试集输出 AUC、KS 和逐行预测，另提供模型特征重要性。
- **评分卡项目**使用贷前可用字段白名单和额度收入比等衍生特征。数值使用训练集监督分箱，类别按频数合并稀有取值。WOE 进入逻辑回归并转换为评分卡分值。600 分对应好坏比 50:1，好坏比每翻倍增加 20 分。输出各箱分值、基础分、IV、PSI、AUC 和 KS。
- **规则与回捞**从单变量、双变量组合和浅层决策树生成候选规则。验证集上命中率、精确率和召回相对训练集变动均不超过 10% 才保留。按验证集 Lift 排序，选出最多 15 条有增量命中的规则。回捞阈值在验证集上选择，尽量提高通过率并保留至少 90% 的规则召回。按月份冻结规则后评估 OOT 命中率、精确率、召回率、Lift、模拟通过率与通过样本坏账率。规则阈值使用 WOE 尺度，映射见评分卡分箱表。

这是历史数据上的实验。LendingClub 的月份切分检验跨期表现，数据未设定统一的贷后观察期，也未模拟每个历史时点可获知的结清状态。审批回捞指标仅针对样本中已实际放款的贷款。

## 本次实跑结果

- **信用卡测试集**共 6,000 条。基线 AUC 0.7080，单模型 XGBoost 0.7753，秩融合 0.7749。秩融合相对基线增加 0.0669，单模型取得最高 AUC。
- **贷款评分卡**共纳入 39,786 条，验证集 AUC / KS 为 0.6364 / 0.2008。2011-02 至 2011-12 的 OOT 集共 20,341 条，坏账率 15.29%，AUC / KS 为 0.6303 / 0.1940。
- **贷款策略**入选 15 条规则。OOT 回捞后命中率 20.87%、精确率 23.65%、召回率 32.27%、Lift 1.55。模拟通过率由 75.79% 升至 79.13%，通过样本坏账率由 13.07% 升至 13.09%。

结果文件包括 behavior_metrics.csv、scorecard_metrics.csv、policy_metrics.csv、rules.csv、scorecard_points.csv，以及变量筛选和信用卡测试集预测明细。
