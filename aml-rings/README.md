# IBM AMLSim 可疑团伙发现与审核回测

对交易网络构造候选群组，比较图规则、交易统计模型和图特征模型。完整过程和结果见 [建模报告](建模报告.md)，简历条目及面试口述见 [简历话术](简历话术.md)。

## 复现

从本目录运行。工作区 data 已保存三份 IBM 官方样例，下载步骤适用于新环境。

```powershell
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data | Out-Null
foreach ($scenario in '20K_cycle200','20K_fanin200','20K_fanin200cycle200') {
  curl.exe -fL "https://raw.githubusercontent.com/IBM/AMLSim/master/sample/$scenario.tgz" -o "data/$scenario.tgz"
}
$env:OMP_NUM_THREADS = '4'
python run.py
```

可使用 `python run.py --data data --output results` 指定目录。脚本直接读取归档中的 CSV。

## 产物

- [样本统计](results/scenarios.csv)、[跨场景重合诊断](results/overlap.csv)、[输入校验值](results/data_sha256.txt)
- [账户模型指标](results/account_metrics.csv)、[群组容量回测](results/review_metrics.csv)、[候选覆盖统计](results/candidate_coverage.json)
- [候选群组逐行结果](results/candidate_scores.csv.gz)、[账户预测](results/account_scores.csv.gz)、[模型与字段清单](results/models.joblib)

[IBM AMLSim 官方样例](https://github.com/IBM/AMLSim/tree/master/sample)
