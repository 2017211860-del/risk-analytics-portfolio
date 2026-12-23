# 风控分析项目集

从信用评分、额度决策到欺诈识别与反洗钱，四个建模项目展示如何评估风险策略。RiskPilot 提供本地工作台，可用合成数据体验策略分析、复核与审计。

| 项目 | 分析重点 | 启动命令 |
| --- | --- | --- |
| [信用风险](credit-risk/) | 逾期预测、申请评分卡与规则回测 | `python run.py all` |
| [额度策略](limit-strategy/) | 额度调整、分群评估与损失情景 | `python run.py` |
| [支付反欺诈](payment-fraud/) | 行为特征、跨期验证与人工复核 | `python run.py` |
| [反洗钱](aml-rings/) | 账户网络、可疑团伙识别与候选覆盖率 | `python run.py` |
| [RiskPilot](RiskPilot/) | 信贷策略实验、审批与审计 | Windows 双击 `start.cmd` |

## 运行方式

进入对应目录，按项目 README 准备数据和 Python 环境。建模项目先运行 `python -m pip install -r requirements.txt`，再执行表中的命令。原始数据集、训练模型和运行结果未随仓库分发。

体验 RiskPilot 可直接使用随附的合成样本。首次启动时按页面提示设置本地账号密码。
