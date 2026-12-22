# PNAS 2024 三菌数据实跑：高阶交互有向图 + 原始 GLMY 同调

数据（仓库外）：`E:\Workbuddy的专属工作空间\三菌数据_中文注释版\`（PNAS 2024 三菌 12 表 × 100 株）。

## 复现

```bash
# 1) 100 株估计（旧版 TriadModel + fit_fast + build_edges，约 3.7 分钟；已缓存 estimated_edges.json）
python experiments/pnas_bacteria/run_estimation.py \
    --data "E:\\Workbuddy的专属工作空间\\三菌数据_中文注释版" \
    --out experiments/pnas_bacteria/estimated_edges.json --limit 100

# 2) HOI 有向图 + 原始同调 + 骨架持续条形码（0.39 秒算完 100 株 × 3 套网络）
python experiments/pnas_bacteria/analyze_hoi.py
```

## 文件

- `run_estimation.py`：100 株估计缓存；`estimation.log` / `estimation_resume.log` 为运行日志（续跑从第 15 株开始，旧版 `focal_predict` 数值溢出已修复）。
- `analyze_hoi.py`：超边 → HOI 有向图 → 原始同调/条形码；输出 JSON + Markdown。
- `estimated_edges.json`：100 株 × 9 条估计超边（含权重、符号、qmin/qmax、theta）。
- `pnas_hoi_results.json`：全部逐株/逐模式结果与共识网络。
- `pnas_hoi_report.md`：汇总报告。

## 编码约定（必读）

- 2 体超边 `tail=(a,) → head=h` → 1 阶交互 `(a,h)`；
- 3 体超边 `tail=(a,b) → head=h` → 2 阶交互 `((a,b),h)`（`a,b` 按字典序规范），并由向下封闭自动补 `(a,b)` 为 1 阶种子边；
- 符号模式：`mixed` = 保留 sign≠0 的估计边；`pos`/`neg` = 仅正/负效应。

## 核心结果（详见 `pnas_hoi_report.md`）

- 100 株 × 3 套网络共 300 张 HOI 图，全部分析耗时 0.39 s（平均 < 1.5 ms/图）。
- 单株 β1>0 比例：mixed 1%（99/100 为 0，稠密网络 Ω2 把圈填掉）、pos 39%、neg 27%。
- 100 株间 9 类超边符号高度异质（各边正/负约 35–54 / 45–53 株），没有强共识符号；共识网络（全 9 类/多数正/多数负/权重 top-k）β1 均为 0。
- 该数据只有 3 个基础物种，HOI 图很小；环的出现主要受符号筛选（网络稀疏度）影响，属于数据/编码层面的结论，不是同调算法瓶颈。
