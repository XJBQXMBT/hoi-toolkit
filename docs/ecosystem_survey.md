# 类似工具包生态调研（GLMY / 路径同调 / 高阶交互 / 有向图拓扑）

检索时间：2026-12-22。许可证以各仓库 `LICENSE` 首行或 `pyproject.toml` 为准；“活跃度”为本次检索时的可见状态，未逐一跑性能基准。

## 1. 直接相关：GLMY / 路径同调（digraph path homology）

| 项目 | 链接 | 语言/依赖 | 许可 | 能力与边界 | 对本工具包的价值 |
|---|---|---|---|---|---|
| **PathHomFast**（原 PathHom） | https://github.com/WeilabMSU/PathHom | Python ≥3.10，无运行时依赖 | MIT | 持久路径同调（加权有向图）；精确 GF(2)；H0/H1 增量低维实现，H2+ 显式路径空间；面向分子/材料 | 本仓库已内嵌旧版 `vendor/pathhomfast`；可升级到维护版作为“正则持久路径同调”后端（MIT 兼容） |
| **Path Homology Exact** | https://github.com/yuiyuiui/path-homology-exact | Python ≥3.11，纯 Python | MIT | **非正则**一阶路径同调 H1；Q 或 F_p（p≤2^31-1）；返回 Betti、代表闭链与 JSON 证书（独立算法重放验证）；仅 H1、无持续 | 最直接的**独立交叉校验器**：本次 **228 个随机图**（F_2/F_3/F_1000003）与我们 `primitive_homology(...).betti[1]` **0 差异**；可做可选验证依赖，不能替代高阶对象/持续模块 |
| **path-homology-toolkit** | https://github.com/max-nekrashevich/path-homology-toolkit | Python (NumPy) | MIT | 普通有向图路径同调；同时支持正则/非正则、约化/非约化；基础路径代数与 `Ω_*` 计算 | 可参考其 API/测试；无高阶交互对象与骨架持续 |
| **grpphati** | https://github.com/tomchaplin/grpphati | Python + NetworkX + PHAT/LoPHAT(Rust) | **GPL-3.0** | Grounded Persistent Path Homology (GrPPH) 与 directed flag；只算 1 维，面向大规模 | 算法/优化参考（grounded pipeline、wedge 并行、appendage 剪枝）；GPL 不适合直接 vendor 进 MIT 包，只能外部可选调用 |
| **pph-cpp / pph-matlab** | https://github.com/samirchowdhury/pph-cpp · https://github.com/samirchowdhury/pph-matlab | C++11 / MATLAB | MIT（cpp）；matlab 仓库未检出标准 LICENSE 头 | Chowdhury–Mémoli 原始 PPH 实现，≤1 维 | 算法历史参照；无更高维/高阶 |
| **phlite / phlite_networks** | https://lib.rs/crates/phlite_networks | Rust + Python (NetworkX) | MIT | 现代高性能持久拓扑库；含 GrPPH、PPH、directed flag (flagser)、magnitude、zigzag；宣称比 grpphati/flagser 快 24–105× | 未来大规模数据的可选加速后端；当前小规模纯 Python 足够，暂不引入重依赖 |
| **MaxPathHomology** | https://github.com/zhengtongzhu/DAG_MaxPathHomology | Python + NetworkX | GPL-3.0 | 无环有向图（DAG）的极大约化路径同调，递归剪枝 | 算法可借鉴；GPL 不直接封装 |
| **sheaves/path_homology** | https://github.com/sheaves/path_homology | Python 脚本 | GPL-3.0 | 伴随 Cofibration category of digraphs 论文的路径同调计算脚本 | 学术对照；GPL |
| **PathHomology.jl** | https://github.com/kylekoyanagi/PathHomology | Julia | 许可证待核（仓库未见标准 LICENSE） | Smith 标准形计算有向图路径同调 | 算法对照（整数系数/Smith 型）；不直接封装 |

## 2. 高阶交互 / 高阶网络库（不含 GLMY 高阶路径同调）

| 项目 | 链接 | 许可 | 能力 | 对本工具包的价值 |
|---|---|---|---|---|
| **XGI** | https://github.com/xgi-org/xgi | BSD-3-Clause | 超图/有向超图/单纯复形数据结构、统计、生成模型、数据集、绘图；50+ 数据集 | 数据 I/O 与可视化的可选互操作：把超边导入为 HOI 种子；本身不算原始 GLMY |
| **HyperNetX (HNX)** | https://github.com/pnnl/HyperNetX | BSD-3-Clause | 超图分析、s-连通、代数拓扑/单纯复形工具、可视化和 Jupyter 组件 | 超图探索与可视化；不能直接给出高阶交互有向图的原始同调 |
| **TopoNetX** | https://github.com/pyt-team/TopoNetX | MIT | 单纯/胞腔/组合复形的边界算子、Hodge Laplacian、高阶邻接；与 NetworkX/GUDHI 兼容 | 可借鉴高阶关联矩阵表示与导出；拓扑对象是复形而不是“交互作为顶点”的展平图 |

## 3. 与本仓库的关系与结论

1. **该论文这一套（高阶交互有向图 → 展平 D(G) → 原始 GLMY 链复形 → H_n / 相对 / Mayer–Vietoris / 骨架持续）目前没有现成的完整开源实现可直接封装**。本仓库 0.5 是这一细分方向的独立实现。
2. **可直接替换/复用的 MIT 组件**：
   - 正则持久路径同调：升级到 **PathHomFast**（本仓库 `glmy.py` 已 vendor 其旧版）；
   - 非正则 H1 独立校验：**Path Homology Exact**（可选测试依赖，不进入运行时依赖）。
3. **不建议直接 vendor 的组件**：grpphati、MaxPathHomology、sheaves/path_homology（均 GPL-3.0）。如需其能力，应作为可选外部后端或独立命令行工具调用，而不是复制源码。
4. **高阶网络 I/O/可视化**：XGI / HyperNetX / TopoNetX 均为宽松许可（BSD-3 / MIT），未来可作为 `hyperedges_to_higher_order_digraph` 的上游适配器，以及条形码/结构图展示的参考。
5. **交叉校验脚本**：`experiments/crosscheck_path_homology_exact.py`（需外部 `path-homology-exact` 源码路径）本次运行 228 个案例 0 差异。
6. **尚未形成的能力**（也是我们能继续领先的地方）：高阶交互有向图的严格同态/盒积/H-同伦算法、相对同调/MV 自动检验、骨架过滤持续条形码、以及与生态估计管线的衔接（本仓库已补 `conversion.py` 与 PNAS 实跑）。
