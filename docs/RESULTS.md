# 结果对照与复现说明

## 论文报告值

- 原始样本 1082 条，预处理后 511 条。
- K-means 得到 4 组。
- 示例：组 2 BMI `[28.5, 35.6]`，最佳时点 23.4 周，达标率 91.2%，样本 434。
- 论文结论称组内 BMI 变异系数低于 5%，组间差异至少 10%，nMAE 低于 2%。

## 当前代码实跑值

- 预处理后 935 条。
- 随机森林：训练 `R²=0.4844`，测试 `R²=0.0917`。
- 特征重要性：BMI 0.3172、体重 0.2980、年龄 0.1544、身高 0.1270、孕次 0.0666、产次 0.0370。
- 轮廓系数最大值出现在 `K=2`（0.3054）。
- 两组 653 / 282 例，最佳时点 11.03 / 11.54 周，窗口内达标率均为 100%。

## 差异解释

现有终稿中的图表明显来自另一版特征工程和分组输出：论文图包含 `weight_zscore`、`M_mapped` 等当前 Q3 不生成的特征；论文固定展示 4 组，而 Q3 会在 2–10 组中按轮廓系数自动选择。现有文件不足以唯一还原投稿时的最终脚本，因此仓库不把论文表值伪装成代码输出。

## 结果文件

- `results/tables/reproduced_feature_importance.csv`
- `results/tables/reproduced_cluster_statistics.csv`
- `results/tables/reproduced_optimal_times.csv`
- `results/figures/reproduced_feature_importance.png`
- `results/figures/reproduced_comprehensive_report.png`
