# Multi-factor NIPT timing with Random Forest and K-means

与普刊论文《Optimization of multi-factor NIPT detection time points based on random forest feature screening and K-means clustering》对应的开源复现项目。

项目先用随机森林评估 BMI、体重、年龄、身高、孕产史等因素对首次 Y 染色体浓度达标孕周（Gmin）的影响，再用 K-means 进行多因素同质分组，最后依据达标率和风险选择每组检测时点。

> 本项目仅用于科研复现与方法讨论，不构成医疗建议或临床决策工具。

## 项目结构

```text
.
├── src/nipt_rf_kmeans.py
├── data/README.md
├── docs/
│   ├── PAPER_MAPPING.md
│   └── RESULTS.md
└── results/
    ├── figures/
    └── tables/
```

## 快速开始

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
python src/nipt_rf_kmeans.py --data data/附件.xlsx
```

输出写入当前工作目录的 `results/`，因此建议从仓库根目录执行。

## 当前复现结果

- 1082 条男胎检测记录经当前代码处理后保留 935 条。
- 随机森林测试集 `R² = 0.0917`；重要性前四项为 BMI、体重、年龄、身高。
- 轮廓系数选择 `K=2`，两组样本数为 653 和 282。
- 两组最佳时点约为 11.03 周和 11.54 周，当前样本窗口下达标率均为 100%。

论文报告的是 511 条有效样本和 4 组结果，其中组 2（BMI 28.5–35.6）为 23.4 周、达标率 91.2%。差异见 [docs/RESULTS.md](docs/RESULTS.md)。

## 数据与隐私

原始 Excel 涉及临床检测记录，且再分发许可未确认，因此未上传。运行者需合法获得 `附件.xlsx` 并放入 `data/`。仓库只包含聚合表和图，不包含患者级导出。

## Citation 与许可

引用信息见 [CITATION.cff](CITATION.cff)。代码采用 [MIT License](LICENSE)；数据和论文正文不在该许可范围内。论文的期刊信息和 DOI 未出现在现有终稿中，确认后可补充。

## English summary

This repository reproduces the journal paper on multi-factor NIPT timing using Random Forest feature screening and K-means clustering. The repository documents the difference between values reported in the manuscript and outputs reproduced from the available competition code. Raw clinical data are intentionally excluded.
