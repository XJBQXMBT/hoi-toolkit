# 正确性、性能与可用性验证报告（hoi_toolkit 0.7.0）

- 日期：2026-12-23
- 版本：`0.7.0`
- 对应理论：Dong–Zhong–Li, *Primitive GLMY Homology of Higher-Order Interaction Digraphs*
- 验证环境：Windows + CPython 3.13.12；GitHub Actions 实跑通过 Linux + Python 3.8–3.13（0.7.0: run 51223691945，6/6 jobs Success；0.6.0: run 51010260541，6/6 jobs Success）
- 结论：**核心数学计算、论文全部示例、随机化对照与 MCP 工具层均通过；工具达到可投稿软件论文（software paper）的工程完整度**。但尚未经过同行评审，也未在 PyPI 发布正式版本；这两项属于发表流程而非代码缺口。

---

## 1. 实现范围

| 论文内容 | 实现状态 | 入口 |
|---|---|---|
| 高阶交互有向图 `G`、向下封闭、非退化、阶/层 | ✅ | `HigherOrderDigraph` |
| 骨架 `G^(p)`、固定展平图上的骨架过滤 `D^(p)(G)` | ✅ | `skeleton(p)`、`filtration_flat(p)` |
| 关联展平有向图 `D(G)` | ✅ | `flatten()` → `FlatDigraph` |
| 严格同态（定义 3.10）与拓扑映射校验 | ✅ | `validate_digraph_map`、`is_strict_homomorphism`、`strict_homomorphism_from_vertices` |
| 原始路径链复形 `Ω_*`、同调 `H_n(G)` | ✅（`F_p` 与精确 `Q`） | `PrimitivePathComplex`、`primitive_homology` |
| 代表闭链（生成元） | ✅ | `homology(with_generators=True)` |
| 相对同调 `H_n(G,G0)` | ✅（Betti 数与商链维数） | `relative_homology` |
| 严格同态诱导链映射 / 同调映射 | ✅ | `induced_chain_map`、`induced_homology_map` |
| 盒积 `G ⊠ I_n` 与单步 H-同伦见证 | ✅（单步；非多步同伦搜索） | `box_product`、`one_step_homotopy_witness` |
| Mayer–Vietoris 条件自动校验 | ✅ | `mayer_vietoris_conditions` |
| 骨架过滤持续同调：秩不变量与条形码 | ✅ | `skeleton_rank_invariant`、`skeleton_persistence` |
| 超边 → HOI 图的数据桥 | ✅（1–m 阶主动左结合/右结合，有文档） | `hyperedges_to_higher_order_digraph` |
| MCP server（AI 工具调用，stdio，6 个只读工具） | ✅ | `hoi_toolkit/mcp_server.py` |

**未实现 / 明确非目标**：Künneth 公式、Eilenberg–Steenrod 公理自动验证、稳定性估计、
多步 H-同伦的全局搜索、相对同调代表闭链、一般环（含挠元）系数、六阶以上超边专用编码。
这些在论文中属于开放问题或未给出的内容，不应假称已实现。

---

## 2. 核心算法与正确性依据

### 2.1 `Ω_n` 是线性核，不是逐条路径筛选

按定义 `Ω_n = {u ∈ A_n | ∂u ∈ A_{n-1}}`。把每个允许 `n`-路径的非法 `(n-1)`-面
写成一列，得到稀疏约束矩阵 `F_n`，则 `Ω_n = ker F_n`。实现用
`sparse_field.kernel_of_columns` 在 `F_p` 上对列向量做增量消元并**同时追踪组合系数**，
一次得到核的一组基。这样即使多条允许路径的非法面相互抵消，也能正确落入 `Ω_n`。

### 2.2 边界、同调与生成元

- 全路径模上的边界：`∂E_{A0…An} = Σ_q (-1)^q E_{A0…Âq…An}`；0-路径边界为 0。
- 将 `Ω_n` 的每个基链的边界存入 `paths[n-1]` 环境坐标，得到稀疏列矩阵 `A_n`。
- `rank A_n` 由稀疏增量基求得；`β_n = dim Ω_n − rank A_n − rank A_{n+1}`。
- `Z_n = ker A_n`；从 `Z_n` 的基中模去 `im A_{n+1}`（先把边界像加入增量基，再加入闭链），
  被保留的闭链就是 `H_n` 的一组独立代表。

### 2.3 相对同调

使用对的长正合列（命题 6.3）：

```
β_n(G,G0) = β_n(G) + β_{n-1}(G0) − r_n − r_{n-1},
r_n = rank(H_n(G0) → H_n(G)).
```

`r_n` 由环境路径空间中的秩计算：
`r_n = rank(B_n(G) ∪ Z_n(G0)) − rank(B_n(G))`。
该公式不是近似：它在测试中与按定义 6.1 直接构造商复形 `Ω_*(G)/Ω_*(G0)` 的稠密参考实现
在随机子对象对上逐项一致。

### 2.4 持续同调

对每个骨架层级 `D^(i)(G)` 计算 `Z_k(D^i)` 与 `B_k(D^i)`，用秩不变量

```
R(i,j) = rank(H_k(D^i) → H_k(D^j))
       = rank(B_k(D^j) ∪ Z_k(D^i)) − rank(B_k(D^j))
```

再按有限区间分解公式还原条形码：

```
m_{b,d} = R(b,d-1) − R(b-1,d-1) − R(b,d) + R(b-1,d)
```

`barcode_rank_invariant` 提供反方向重建，测试中与 `skeleton_rank_invariant` 完全一致。
注意必须使用 `filtration_flat(p)`（在完整 `V_G` 中按 `ord(σ) ≤ p` 过滤），
不能使用 `skeleton(p).flatten()`；后者会漏掉仅在更高阶边中作为端点出现的孤立交互顶点，
从而丢掉例 7.2 的 `[1,2]×2` 条。

### 2.5 诱导映射与同伦

- 严格同态 `f` 按路径顶点逐点作用，得到 `Ω_n(G)→Ω_n(H)` 的坐标矩阵（命题 5.2）。
- 同调映射在选定同调生成元基下计算（命题 5.4）。
- 单步 H-同伦见证尝试 `I_1` 两种定向，并检查整个 `G ⊠ I_1` 上的严格同态条件。

---

## 3. 正确性验证矩阵

所有测试均可离线运行，不依赖外部数据或网络。

| 验证项 | 方法 | 规模 | 结果 |
|---|---|---:|---|
| 稀疏线性代数 | 随机矩阵：秩、核关系、坐标求解与稠密 RREF 对照（`F_2,F_3,F_5,F_1000003`） | 4×120 个矩阵 | 全部一致 |
| 有理数域 Q | 随机整数矩阵的秩/核/坐标求解与 Fraction 稠密 RREF 对照 | 60 个矩阵 + 显式 2×2 | 全部一致 |
| `Ω_n` / Betti / ∂ 秩 | 与独立稠密参考实现 `tests/dense_reference.py` 对照，随机有向图，次数 1–3，四个素域 | 70 图 | 0 差异 |
| 生成元 | 每个代表闭链 ∂=0；模边界后的像线性无关；个数 = Betti 数 | 全部参考测试图 | 通过 |
| 相对同调 | 与按定义 6.1 直接构造商复形的稠密参考对照，随机 `G0 ⊂ G` | 30 对 | 0 差异 |
| Q 模式全链路 | 稠密参考对照之外的 `field="Q"`：Betti、相对、持续、诱导映射、JSON、与 `F_1000003` 的 15 个随机图对照 | 15 图 + 示例 | 0 差异 |
| 论文数值例 | 例 3.5 / 4.1、6.2、6.9、7.2 的 Betti 数与条形码 | 全部 | 与论文逐项一致 |
| Euler–Poincaré（截断） | `Σ(-1)^n β_n = Σ(-1)^n dim Ω_n − (-1)^N rank ∂_{N+1}` | 25 图 | 全部成立 |
| 边界平方为零 | 模验证 `∂(Ω_n) ⊆ Ω_{n-1}` 且 `∂²=0` | 随机图与全部示例 | 通过 |
| 链映射 | 随机严格嵌入 `G→H`，验证 `∂_H M_n = M_{n-1} ∂_G` | 15 图 | 全部成立 |
| 同伦不变性 | 非平凡单步 H-同伦验证 `f_*=g_*`：离散点 → 有向路径；`G` 与 `G⊠I₁` 的 `ι₀/ι₁`（3 个次数）；恒等映射 `M_*=I` | 2 组 + 恒等 | 通过 |
| 非平凡诱导同调秩 | 3-圈嵌入两个不交 3-圈，`H_1` 映射像秩 = 1 | 1 组 | 通过 |
| 诱导映射函子性 | 含额外连通分量的图 `G⊂H`，构造收缩 g 使 `g∘f=Id`，验证 `g_* f_* = I`（次数 0,1） | 10 图（跳过退化） | 通过 |
| CLI 端到端 | `python -m hoi_toolkit primitive` 的 JSON 输出、`--hyperedges`、`--field Q`、非法素数/参数冲突拒绝 | 3 组 | 通过 |
| MCP server 端到端 | 子进程 stdio JSON-RPC：握手与版本回落、6 个工具（例 3.5/6.2/7.2）、超边图往返、参数校验、错误码、直接脚本启动 | 5 项 | 通过 |
| Mayer–Vietoris | 不交并条件成立、例 6.9 条件成立；跨子图路径反例被拒绝；维数正合关系逐次检查 | 3 组 | 通过 |
| 持续条形码 | 随机 HOI 图（2–3 阶）：条形码重建秩不变量 = 直接计算的秩不变量；末端存活数 = Betti 数 | 25 图 × 2 次 | 通过 |
| 持续秩不变量（稠密参考） | 独立稠密实现按定义计算骨架过滤的 `R(i,j)`，与稀疏实现对 18 个随机 HOI 图 × 2 个次数逐项比对 | 36 个案例 | 0 差异 |
| 超边编码/JSON | 3 伙伴超边左结合编码、右结合差异、JSON 往返 | 1 组 | 通过 |
| 输入边界 | 重复顶点拒绝、重复边去重、负数次数/零预算拒绝、合数素数拒绝、预算超限抛错 | — | 通过 |
| 外部独立实现 | 与 **Path Homology Exact**（MIT，非正则 H1，`Q/F_p`）比较随机有向图 H1 | **228 例** | **0 差异** |
| 模拟数据端到端 | 4 物种含 2 阶交互 ODE → 80 单元含噪时序 → 估计 → HOI 图 → 同调；恢复 6/6 条超边，真值与估计 `β={0:1,1:1,2:0}` | 1 组 | 通过 |
| PNAS 三菌数据 | 100 株 × 3 符号模式 = 300 张 HOI 图，同调+持续条形码 | 300 图 | 约 0.2 s，结果稳定 |
| 原有估计/超网络测试 | `tests/test_correctness.py`（28 项）与 `tests/test_toolkit.py`（6 项） | 34 项 | 全部通过 |

**测试总数**：`tests/test_correctness.py` 28 + `tests/test_toolkit.py` 6 +
`tests/test_higher_order.py` 21 + `tests/test_validation.py` 20 +
`tests/test_sparse_field.py` 6 + `tests/test_simulated_end_to_end.py` 1 +
`tests/test_cli.py` 3 + `tests/test_mcp_server.py` 5 = **90 项**。

### 3.1 0.5.0/0.6.0 修复与补全的隐患

1. **稠密 RREF 性能悬崖**：0.4 的稠密实现面对约 10 节点、边概率 0.5、`max_degree=2`
   的图会超过 5 分钟；0.5 的稀疏引擎在同一实例上约 0.006 s，且 200 节点稀疏图约 0.04 s。
2. **`FlatDigraph` 重复顶点/重复边**：重复顶点会导致路径重复与索引覆盖；
   0.5 明确拒绝重复顶点、对重复边去重。
3. **合数 `prime`**：0.4 仅检查 `p >= 2`，合数会使 `pow(a, p-2, p)` 不是逆元；
   0.5 使用确定性 Miller–Rabin 校验素数。
4. **0-链边界**：`boundary_chain` 现在明确 0-路径边界为 0，使 `∂²=0` 校验对 0 维也成立。
5. **`from_terms` 确定性**：按 `(阶, repr)` 排序，消除集合迭代顺序造成的不可复现。
6. **持续同调算法**：改为稀疏秩不变量实现，避免旧版逐列稠密坐标求解；结果与 0.4
   在 98 个随机层案例上逐一一致。
7. **0.6 补全**：增加精确有理数域 `Q`（消除只能用小素数近似特征 0 的局限）、CLI 超边
   JSON 直接编码、稠密参考的持续秩不变量对照、诱导映射函子性检查与 CLI 端到端测试。
8. **0.7 补全**：新增零依赖 MCP server（6 个只读工具；握手/版本回落、论文例、超边往返、
   参数校验与 JSON-RPC 错误码共 5 项端到端测试）；新增 PyPI Trusted Publishing workflow
   （OIDC，无长期 token）。本地隔离环境实测 `python -m build` 生成 wheel（约 153 KB）与
   sdist（约 172 KB），`twine check` 通过；wheel 含 `hoi_toolkit/mcp_server.py` 与 `hoi-mcp`
   入口，干净环境安装后握手与例 7.2 条形码正常。PyPI 首次上传需维护者完成网页授权。

---

## 4. 性能基准

运行：`python benchmarks/run_benchmarks.py --out benchmarks/results.json`
（固定种子，取 3 次中位数；CPython 3.13.12 / Windows）。

| n | p | 次数 | 边数 | 允许路径数（0..deg+1 维） | 中位耗时 (s) |
|---:|---:|---:|---:|---|---:|
| 10 | 0.50 | 2 | 41 | 10, 41, 171, 720 | 0.0056 |
| 10 | 0.50 | 3 | 41 | 10, 41, 171, 720, 3003 | 0.0286 |
| 20 | 0.25 | 2 | 103 | 20, 103, 543, 2862 | 0.0233 |
| 20 | 0.25 | 3 | 103 | 20, 103, 543, 2862, 14990 | 0.0870 |
| 30 | 0.15 | 2 | 138 | 30, 138, 636, 2895 | 0.0110 |
| 30 | 0.15 | 3 | 138 | 30, 138, 636, 2895, 13257 | 0.0532 |
| 50 | 0.08 | 2 | 200 | 50, 200, 806, 3220 | 0.0100 |
| 50 | 0.08 | 3 | 200 | 50, 200, 806, 3220, 12931 | 0.0465 |
| 100 | 0.04 | 2 | 378 | 100, 378, 1408, 5289 | 0.0139 |
| 200 | 0.02 | 2 | 806 | 200, 806, 3201, 12786 | 0.0381 |

多阶交互图持续同调（10 个基础顶点、37 条交互、4 个骨架层）：`H_0` 约 0.0014 s，
`H_1` 约 0.0023 s。

**复杂度与瓶颈**：路径枚举数量随次数指数增长；瓶颈已从线性代数转移到
“允许路径数量”。超过 `max_paths`（默认 200,000）会抛 `ComputationLimitError`，
不会静默截断。不同参数下的耗时主要由路径数决定。

---

## 5. 真实/模拟数据可用性评估

### 5.1 模拟数据（无外部依赖）

`python examples/simulated_end_to_end.py`：已知 4 物种、6 条真实超边（含 2 阶—2 个联合效应）。
80 个含噪时间序列单元 → 估计器恢复 **6/6** 条超边（精确率=召回率=1.00）；
真值与估计的 HOI 图同调均为 `β={0:1,1:1,2:0}`、`H_1` 条形码 `{[1,∞]}`。

### 5.2 PNAS 三菌数据（100 株 × 12 表）

完整报告见 `experiments/pnas_bacteria/pnas_hoi_report.md`。摘要：

- 100 株 × 3 模式（非零/正/负）= 300 张 HOI 图，同调+条形码合计 **约 0.2 s**；
- 平均每图 < 1 ms，所有图均得到确定 Betti 数与持续条形码；
- （positive 模式）39% 的菌株 `β1>0`，负效应 27%，混合稠密网络 1%；
- 共识网络 `β1=0`，且 100 株间超边符号高度异质——这是**数据/上游估计**的性质，
  不是同调算法问题；报告已明确这一可解释性边界。

**可用性结论**：
- 作为“给定 HOI 图计算原始 GLMY 同调/持续条形码”的引擎：**可直接用于小到中等规模图**
  （数百节点稀疏 1–2 阶、数十节点 3 阶），结果精确、可复现、有预算保护。
- 作为“从原始时间序列端到端得到生物学结论”的管线：**可用但需要谨慎的方法学配套**
  （重复/零模型、超边编码敏感性分析、估计误差传播）。工具本身不替代统计推断。

---

## 6. 已知限制

1. **系数域**：默认 `F_p`（`p=1,000,003`）快；0.6 起支持精确有理数域 `Q`（`field="Q"`），
   用于核对挠元影响与特征 0 结果。`Q` 使用 `fractions.Fraction`，分母可能增长，较大图较慢，
   建议小/中等规模或抽样核对时使用。小素数 `F_p`（如 `p=2`）下的 Betti 数可能因挠元不同于
   `Q`；不直接支持有限扩域或整数环/其它系数环。
2. **路径预算**：默认 `max_paths=200,000`；高次数/稠密图应先降低 `max_degree` 或提高预算。
3. **H-同伦**：只提供单步 H-同伦见证与逐项验证；不提供一般多步同伦类的最短搜索。
4. **相对同调**：只返回 Betti 数与商链维数，不返回相对代表闭链。
5. **编码约定**：多体超边的括号方式不唯一，不同约定产生不同的 HOI 图与可能不同的同调；
   工具只固定并文档化一种约定，使用前应做敏感性分析。
6. **数据**：仓库不包含 PNAS/六菌原始数据；PNAS 复现依赖工作区外的数据目录与缓存。
7. **MCP server**：仅实现 stdio 传输与 `tools` 能力（6 个只读工具），不提供 resources/prompts；
   单进程顺序处理，长计算会阻塞后续请求；工具层把 `max_degree` 限制在 1–6、`max_paths` 限制在
   2,000,000 并以 `isError` 报错，不静默截断。

---

## 7. 复现命令

```bash
# 全部测试（任一方式）
python tests/test_sparse_field.py
python tests/test_validation.py
python tests/test_higher_order.py
python tests/test_correctness.py
python tests/test_toolkit.py
python tests/test_cli.py
python tests/test_mcp_server.py
python tests/test_simulated_end_to_end.py
# 或（安装 pytest 后）
python -m pytest -q

# 外部独立交叉校验（需要先克隆 path-homology-exact）
python experiments/crosscheck_path_homology_exact.py \
    --path-homology-src /path/to/path-homology-exact/src --trials 80

# 基准
python benchmarks/run_benchmarks.py --out benchmarks/results.json

# 论文示例与模拟端到端
python examples/primitive_glmy_demo.py
python examples/simulated_end_to_end.py
```

---

## 8. 软件论文投稿准备清单（JOSS / Bioinformatics Application Note 风格）

| 项目 | 状态 |
|---|---|
| OSI 许可证（MIT） | ✅ 仓库根 `LICENSE`；内嵌 PathHomFast 的 MIT 许可见 `NOTICE.md` |
| 安装与版本 | ✅ `pyproject.toml`，零第三方依赖；GitHub Actions 已在 Python 3.8–3.13 实际执行 `pip install -e ".[dev]"` 并全部通过；本地隔离构建环境实测 `python -m build`（wheel + sdist，`twine check` 通过）并在干净 venv 安装 wheel 验证 `hoi-mcp` 正常 |
| 公开 API 文档 | ✅ `README.md`、`docs/api_reference.md`、`docs/mcp_server.md`、`docs/publishing.md` |
| 方法与正确性文档 | ✅ 本文件 + 论文中文译本 + 代码 docstring |
| 自动化测试 | ✅ 90 项，覆盖数学不变量、外部交叉校验、Q 模式、CLI、MCP server 与输入鲁棒性 |
| CI | ✅ `.github/workflows/ci.yml`（3.8/3.9 on ubuntu-22.04，3.10–3.13 on ubuntu-latest；0.7.0 run 51223691945 6/6 jobs Success） |
| 可复现性能基准 | ✅ `benchmarks/run_benchmarks.py` + `benchmarks/results.json` |
| 示例与教程 | ✅ `examples/`（论文示例、模拟 E2E） |
| MCP server（AI 工具调用） | ✅ 零依赖 stdio + 6 个只读工具；`tests/test_mcp_server.py` 5 项通过；本机 WorkBuddy `~/.workbuddy/mcp.json` 已配置待 Trust |
| PyPI 发布 | ⏳ workflow 就绪、本地构建验证通过；等待维护者在 PyPI 添加 pending trusted publisher 并发布 GitHub Release 后自动上传 |
| 变更记录与引用 | ✅ `CHANGELOG.md`、`CITATION.cff` |
| 软件论文草稿 | ✅ `paper/paper.md` + `paper/paper.bib`（待投稿） |
| GitHub Release / Zenodo DOI | ⚠️ tag `v0.7.0` 已推送；GitHub Release 页面与 Zenodo DOI 尚未创建 |
| 同行评审 | ⬜ 投稿后由期刊完成 |

> 说明：本报告用于支撑“工具本身可发表”的工程目标，不表示已经发表或已获同行评议。
