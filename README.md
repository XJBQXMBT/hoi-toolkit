# hoi_toolkit

## 0.9.0 migration / 特征迁移

Default extractor changed. Use feature_version="v1" for the 269-key legacy schema.
The v2 toolkit has 259 keys (60+68+40+21+27+43). The separate research pipeline
uses 165 first-block keys and 364 total. Installing optional packages does not
switch schemas. Refit models and separate caches by schema, dependency backend
and options. NumPy is required for full spectral values. Without it the v2
extractor warns and uses -1 for active V5
eigenvalues. V5 trace is still computed. Legacy V3 without NumPy gives a primitive Betti proxy and zero spectral placeholders. Do not mix backends. Direct V4 calls should pass vertices=
to include isolates. Supply a simple loopless graph with distinct string IDs,
finite nonnegative weights, and selected records from the same edge list only.
A three-leaf tree has three deletion faces. A missing partner edge constrains
linear combinations and is never automatically activated.


从时间序列估计**高阶相互作用超网络**，并计算它的拓扑形状；0.3 起内置**高阶交互有向图 + 原始 GLMY 同调**（论文 Dong–Zhong–Li）的计算引擎；0.7 起附带**零依赖 MCP server**，Claude Desktop / Cursor / WorkBuddy 等 AI 客户端可直接把同调计算当工具调用；0.8 起增加**标准正则 GLMY 路径复形 Ω** 与**面向 KG 链接预测的多视角局部路径同调特征族**。零第三方依赖，纯 Python 标准库。

```
物种 × 时间  ──►  独立增长 + 相互作用  ──►  超网络（节点/边/超边）  ──►  Betti 数 · 持久条码
```

## 它解决什么问题

多数网络工具只能画「A 影响 B」。但真实系统里常见两件事：

- **主动高阶相互作用**：A 和 B 合起来，去影响 C（父母一起管教孩子）
- **被动高阶相互作用**：C 在场时，A 对 B 的影响变了（有外人在，两口子说话方式变了）

同时，网络的整体形状（有几个环、几个空腔）本身携带信息。本包把这两层打通：

| 层 | 内容 |
|---|---|
| 估计 | 把每个物种的增长率拆成「独立增长 + 伙伴影响 + 关系的影响」 |
| 结构 | 系数转成带符号、带阶数、带权重的超边 |
| 拓扑 | 超边转成**相互作用树复形**，算 Betti 数与持久条码 |

## 安装

```bash
# 0) 从 PyPI 安装（Trusted Publishing 已配置；发布状态见 https://pypi.org/project/hoi-toolkit/）
pip install hoi-toolkit

# 1) 直接从 GitHub 安装（无需等 PyPI；固定到版本标签，结果可复现）
pip install "git+https://github.com/XJBQXMBT/hoi-toolkit.git@v0.9.0"

# 2) 克隆后本地可编辑安装
git clone https://github.com/XJBQXMBT/hoi-toolkit.git
cd hoi-toolkit
pip install -e .

# 3) 不安装，直接以源码目录使用
export PYTHONPATH=/path/to/hoi-toolkit
```

要求 Python ≥ 3.8，**无第三方依赖**。

> PyPI 首次发布需要维护者在 PyPI 配置 pending trusted publisher 并在 GitHub 创建 Release
> （步骤见 [`docs/publishing.md`](docs/publishing.md)）；若 `pip install hoi-toolkit` 尚返回 404，
> 请先用上面第 1 种 GitHub 标签方式安装。

> 若安装时遇到 `No matching distribution found for setuptools>=61`，通常是 pip 镜像源
> 缺少构建依赖。可临时改用官方源：在命令末尾加 `--index-url https://pypi.org/simple`。
> 本包运行时零第三方依赖，`setuptools` 只在源码构建阶段用到。

安装后验证与最小调用：

```bash
python -m hoi_toolkit primitive --demo 7.2 --max-degree 2
python -m hoi_toolkit primitive --demo 3.5 --field Q --generators
```

Python 中使用：

```python
from hoi_toolkit import HigherOrderDigraph, primitive_homology

G = HigherOrderDigraph(vertices=[0, 1, 2],
                       interactions=[(0, 1), (1, 2), (2, 0), (0, (1, 2))])
print(primitive_homology(G, max_degree=2).betti)  # {0: 1, 1: 1, 2: 0}
```

> 分享/引用：仓库 <https://github.com/XJBQXMBT/hoi-toolkit>，版本标签 `v0.9.0`，
> 许可证 MIT。`CITATION.cff` 已包含引用元数据。

## 在 AI 应用里使用（MCP server）

0.7 起附带一个**零第三方依赖的 MCP（Model Context Protocol）server**（`hoi_toolkit/mcp_server.py`），
通过 stdio 暴露 6 个只读工具，AI 客户端可直接调用，无需自己写 Python：

| 工具 | 作用 |
|---|---|
| `validate_higher_order_digraph` | 校验图：阶数、各阶数量、是否向下封闭、展平规模 |
| `flatten_higher_order_digraph` | 返回关联展平有向图 `D(G)` |
| `primitive_homology` | 原始 GLMY 同调 `H_n(G)`：Betti 数、`Ω_n` 维数、可选生成元；`field="Fp"/"Q"` |
| `relative_homology` | 相对同调 `H_n(G, G0)`（要求 `G0` 是 `G` 的子对象） |
| `skeleton_persistence` | 骨架过滤持续条形码（如例 7.2：`{[1,∞], [2,∞]x2}`） |
| `hyperedges_homology` | 有向超边 `{tail, head, sign, weight}` → HOI 图 → 同调/持续条形码；可返回编码后的图定义 |

**客户端配置**（Claude Desktop `claude_desktop_config.json`、Cursor `.cursor/mcp.json`、
WorkBuddy 自定义连接器均为此格式；先 `pip install` 上述 v0.9.0）：

```json
{
  "mcpServers": {
    "hoi-toolkit": {
      "command": "python",
      "args": ["-m", "hoi_toolkit.mcp_server"]
    }
  }
}
```

不安装也可直接指向脚本：`"args": ["<仓库路径>/hoi_toolkit/mcp_server.py"]`。
Windows 下若 `python` 不在 PATH，把 `command` 换成 `python.exe` 的完整路径。
WorkBuddy 可写入 `%USERPROFILE%\.workbuddy\mcp.json` 的 `mcpServers`，再在连接器管理页对其点「信任」。

启动方式等价：`python -m hoi_toolkit.mcp_server`、`hoi-mcp`（安装后命令）、
`python -m hoi_toolkit mcp`，或直接运行 `hoi_toolkit/mcp_server.py`。

示例指令："先 validate 这个图 `{...}`，再用 max_degree=2、with_generators=true 跑
primitive_homology，并解释 β1 生成元。" 完整说明（协议版本、输入格式、限制、错误码）见
[`docs/mcp_server.md`](docs/mcp_server.md)。

## 0.7 更新：零依赖 MCP server（AI 工具调用）

- 新增 `hoi_toolkit/mcp_server.py`：纯标准库 MCP stdio server（JSON-RPC 2.0，逐行 UTF-8），
  支持 `initialize` / `ping` / `tools/list` / `tools/call`，协议版本 2024-11-05 / 2025-03-26 / 2025-06-18。
- 6 个只读工具：`validate_higher_order_digraph`、`flatten_higher_order_digraph`、
  `primitive_homology`、`relative_homology`、`skeleton_persistence`、`hyperedges_homology`；
  `field="Fp"` 与 `field="Q"` 均可用，结果同时返回文本 JSON 与 `structuredContent`。
- 边界保护：`max_degree` 限 1–6、`max_paths` 上限 2,000,000、路径超预算返回 `isError` 而非卡死；
  未知工具/方法、坏 JSON 按 JSON-RPC 错误码返回，协议消息不混入 stdout 日志。
- 新增 `tests/test_mcp_server.py`（5 项端到端：协议握手与版本回落、全部 6 个工具与论文例 3.5/6.2/7.2、
  超边图往返、非法参数、未知工具/方法、坏 JSON、批量请求拒绝、直接脚本路径启动）。
- 文档：[`docs/mcp_server.md`](docs/mcp_server.md)；测试总数 **90 项**。
  GitHub Actions 实跑通过：run `51223691945`（Python 3.8–3.13，6/6 jobs Success）。
- 发布：新增 `.github/workflows/publish.yml`（GitHub Release 或手动触发 → `python -m build`
  + `twine check` → PyPI Trusted Publishing / OIDC，无需 API token）；本地实测构建并安装 wheel
  验证通过；首次上传的网页授权与触发步骤见 [`docs/publishing.md`](docs/publishing.md)。

## 0.6 更新：精确有理数域 Q、超边 CLI 与独立持续验证

0.6 补齐了“高要求研究使用”的最后一组关键能力：

- **系数域可选 `Q`（精确特征 0）**：所有同调 API（`PrimitivePathComplex`、
  `primitive_homology`、`relative_homology`、`induced_chain_map`、`induced_homology_map`、
  `mayer_vietoris_conditions`、`skeleton_rank_invariant`、`skeleton_persistence`）
  新增 `field="Q"`，使用 `fractions.Fraction` 走同一稀疏精确引擎；默认 `F_p` 保持高性能。
  `HomologyResult.field` / `.prime` 与 JSON 输出会标明域；`Q` 模式适合小/中等规模及核对
  小素数挠元影响。`sparse_field.py` 现在提供通用 `Field`/`PrimeField`/`RationalField` 抽象。
- **超边 JSON 直接进 CLI**：`python -m hoi_toolkit primitive --hyperedges edges.json`
  支持 `--sign-mode`、`--min-weight`、`--bracketing`，无需手写转换脚本；`--field Q` 也可用。
- **更深的独立验证**：
  - 稠密参考新增“按定义计算的持续秩不变量 `R(i,j)`”，与稀疏实现 36 个案例 **0 差异**；
  - 有理数域线性代数与 `Fraction` 稠密 RREF 60 个随机矩阵 0 差异；`Q` 模式全链路测试；
  - 诱导同调映射函子性验证（含额外连通分量的图 `G⊂H`，验证 `g_* f_* = Id`）；
  - CLI 端到端测试（JSON 输出、超边输入、Q 域、非法素数/参数冲突拒绝）。
- 0.6 时测试总数 **85 项**（`test_correctness` 28 + `test_toolkit` 6 + `test_higher_order` 21 +
  `test_validation` 20 + `test_sparse_field` 6 + `test_simulated_end_to_end` 1 + `test_cli` 3）。

## 0.5 更新：精确稀疏引擎、验证套件与可发表材料（历史）

0.5 是一次**正确性与工程化升级**，不是新增示例：

- **稀疏精确 `F_p` 线性代数**（`hoi_toolkit/sparse_field.py`）：`Ω_n` 按线性核构造，
  增量阶梯基/核/坐标求解全部稀疏精确，零浮点误差。旧的稠密实现在约 10 节点、边概率
  0.5、`max_degree=2` 的图上会卡死（>5 分钟），0.5 在同一实例约 **0.006 s**；
  200 节点、806 边的随机图 degree-2 同调约 **0.04 s**（见 `benchmarks/results.json`）。
- **输入与数值校验加固**：素域特征做确定性 Miller–Rabin 素数检验（拒绝合数）；
  `FlatDigraph` 拒绝重复顶点、对重复边去重；0-路径边界定义为 0；`from_terms` 确定性排序；
  新增 `HigherOrderDigraph.from_dict` JSON 往返。
- **持续同调可验证性**：新增 `skeleton_rank_invariant` 与 `barcode_rank_invariant`，
  条形码与秩不变量可互相重建校验；相对同调改用对的长正合列（与定义 6.1 商复形对照验证）。
- **验证套件**：新增独立稠密参考实现 `tests/dense_reference.py`、`tests/test_sparse_field.py`
  （5 项）与 `tests/test_validation.py`（17 项）；0.5 时为 78 项，0.6 扩至 85 项。其中与独立稠密参考
  70 图 0 差异、30 对相对同调 0 差异；与外部 MIT 实现 Path Homology Exact 的 H1 交叉校验
  **228 例 0 差异**。
- **多体超边编码**：`hyperedges_to_higher_order_digraph` 支持任意长度 tail，显式提供
  `bracketing="left"/"right"` 约定，并说明不同括号会产生不同 HOI 图。
- **可发表材料**：[`docs/validation_report.md`](docs/validation_report.md)（方法、验证矩阵、
  基准、限制）、[`docs/api_reference.md`](docs/api_reference.md)、
  [`paper/paper.md`](paper/paper.md)（软件论文草稿）、[`CHANGELOG.md`](CHANGELOG.md)、
  [`CITATION.cff`](CITATION.cff)、GitHub Actions CI（Python 3.8–3.13）。
  CI 已实跑通过：run `51010260541`（6/6 jobs Success；3.8/3.9 使用 ubuntu-22.04，3.10–3.13 使用 ubuntu-latest）。

> 诚实说明：工具已补齐到可投稿软件论文的工程与验证水平，但**尚未发表**；
> 仍需 GitHub Release/Zenodo DOI 与同行评审。详细边界见下方“已知边界”与验证报告。

## 0.4 新增：高阶交互有向图 + 原始 GLMY 同调（完整版）

对应论文 *Primitive GLMY Homology of Higher-Order Interaction Digraphs*
（Jinke Dong, Linan Zhong, Jingyan Li）。它和 0.2 的 IntComplex 树同调是**两套不同的理论**，这里实现的是论文原文那一套：

```
输入 HOI digraph G ─► 向下封闭校验 ─► 展平 D(G) ─► Ω_*（原始链复形）
      ─► H_n(G) / H_n(G,G0) / 骨架过滤持续条形码
```

**数据结构**

- 0 阶交互 = 基础顶点（非 tuple 的可哈希对象，int/str/...）；
- n 阶交互 = 二元组 `(source, target)`，`ord = ord(src)+ord(tgt)+1`；要求 `source != target`；
- `G = ⊔ G^p` 满足向下封闭：交互的源、靶以及所有子交互都自动在 G 中；
- 记号与 `intcomplex.py` 的树一致，例如 `(0, (1, 2))` 表示 0 作用于“1→2”。

```python
from hoi_toolkit import (
    HigherOrderDigraph, PrimitivePathComplex, primitive_homology,
    relative_homology, skeleton_persistence, format_barcode,
    is_subobject, is_induced_subobject, is_strict_homomorphism,
    example_7_2,
)

# 论文例 3.5：2 阶交互有向图
G = HigherOrderDigraph(
    vertices=[0, 1, 2],
    interactions=[(0, 1), (1, 2), (2, 0), (0, (1, 2))],
)
G.order                      # 2
G.levels[2]                  # frozenset({(0, (1, 2))})
D = G.flatten()              # D(G)：顶点 {0,1,2,(1,2)}，边 4 条
cx = PrimitivePathComplex(G, max_degree=2)
cx.dim_omega(0), cx.dim_omega(1)   # Ω_0=4, Ω_1=4（Ω_n=0 for n>=2）
cx.homology().betti          # {0: 1, 1: 1, 2: 0}

res = primitive_homology(G, max_degree=2, with_generators=True)
res.betti                    # {0: 1, 1: 1, 2: 0}
res.generators[1]            # 红三角 e01+e12+e20（新边 0→(1,2) 不参与环）

# 相对同调：例 6.2（G0 = 去掉 2→0 的子对象）
G0 = HigherOrderDigraph(vertices=[0, 1, 2],
                        interactions=[(0, 1), (1, 2), (0, (1, 2))])
relative_homology(G, G0, max_degree=2).betti   # {0: 0, 1: 1, 2: 0}

# 骨架过滤持续条形码：例 7.2
H = example_7_2()
format_barcode(skeleton_persistence(H, degree=0))  # { [0,∞], [0,1]x3, [1,2]x2 }
format_barcode(skeleton_persistence(H, degree=1))  # { [1,∞], [2,∞]x2 }
```

**接口一览**

| API | 对应论文 | 说明 |
|---|---|---|
| `HigherOrderDigraph(vertices, interactions)` | §3.1–3.2 | 自动补全向下封闭；`validate()` 校验非退化/封闭；`levels`、`order`、`skeleton(p)` |
| `G.flatten()` → `FlatDigraph` | 定义 3.7 | 交互顶点集 `V_G`、边集 `E_G`；`to_dot()` 导出 Graphviz |
| `G.filtration_flat(p)` | §7 | 固定展平图上的骨架层 `D^(p)(G)`（注意与 `skeleton(p).flatten()` 不同） |
| `PrimitivePathComplex(D, max_degree, prime=...)` | §2, §4 | 原始链复形 `Ω_*`（稀疏精确）；`dim_omega(n)`、`rank_D(n)`、`boundary_columns(n)`、`check_boundary_squared()`；`D[n]` 为惰性稠密兼容视图 |
| `primitive_homology(G/D, max_degree)` | 定义 2.7/2.9、§4 | `H_n(G) ≔ H_n(D(G))`；`with_generators=True` 返回代表闭链 |
| `relative_homology(G, G0, max_degree)` | 定义 6.1、命题 6.3 | 商复形相对同调（通过长正合列计算 Betti 数，与直接商复形对照验证） |
| `skeleton_persistence(G, degree)` | 定义 7.1、例 7.2 | 交互阶持续条形码：`[{degree,birth,death(或 None=∞),multiplicity}]` |
| `skeleton_rank_invariant(G, degree)` | 定义 7.1 | 秩不变量 `R(i,j)=rank(H_k(D^i)→H_k(D^j))` |
| `barcode_rank_invariant(bars, n_levels)` | 验证工具 | 由条形码重建秩不变量（与上一行互为独立校验） |
| `validate_digraph_map / is_strict_homomorphism` | 定义 3.9/3.10 | 校验一般映射（允许坍缩）与严格同态（保阶、不坍缩） |
| `strict_homomorphism_from_vertices` | 定义 3.10 | 由基础顶点映射递归延拓并校验 |
| `box_product(G, n, orientation=...)` | 定义 3.13 | 盒积 `G ⊠ I_n`；`BoxVertex` 为带位置的盒积基础顶点 |
| `one_step_homotopy_witness(G,H,f,g)` | 定义 3.15–3.18 | 构造并校验单步 H-同伦 `F:G⊠I_1→H`（自动尝试 I₁ 两种定向）；不存在返回 None |
| `induced_chain_map(G,H,f,max_degree)` | 命题 5.2 | 严格同态诱导链映射矩阵 `Ω_n(G)→Ω_n(H)` |
| `induced_homology_map(G,H,f,degree)` | 命题 5.4 | 同调映射矩阵 `H_n(G)→H_n(H)`（`InducedHomologyMap`） |
| `mayer_vietoris_conditions(G1,G2,max_degree)` | 命题 6.4–6.6 | 自动核对路径包含与 `d_p` 满射条件，并返回并/交图 |
| `hyperedges_to_higher_order_digraph(vertices, edges)` | 数据桥 | 有向超边 → HOI 有向图：支持任意长度 tail；2 体 → 1 阶；3 体 `(a,b)→h` → 2 阶 `((a,b),h)`；更长 tail 用 `bracketing="left"/"right"` 显式约定并自动补种子边 |
| `HigherOrderDigraph.from_dict / to_dict` | JSON I/O | `{"vertices": [...], "interactions": [...]}` 与交互列表均可 |

**0.4 补充的完整能力**

- **同伦与映射**：盒积 `G⊠I_n`、单步 H-同伦见证、严格同态诱导的链映射与同调映射矩阵（可逐项比较 H-同伦不变性 `f_*=g_*`）。
- **Mayer–Vietoris / 切除**：`mayer_vietoris_conditions` 在有限次数内自动验证 `G1∪G2` 的路径包含条件与 `d_p` 满射（例 6.9 验证通过）；相对同调 + 切除例 `H_1(G,G2)≅H_1(G1,W)` 两个值相等。
- **模拟数据端到端**：`examples/simulated_end_to_end.py` —— 已知 4 物种含 2 阶交互的 ODE 真值 → 合成 80 个单元含噪时间序列 → `analyze` 估计 → 超边编码为 HOI 有向图 → 原始同调与条形码。实测恢复 6/6 条超边（精确率=召回率=1.00），真值与估计同为 `β={0:1,1:1,2:0}`、`H1={[1,∞]}`。
- **PNAS 三菌实数据**：`experiments/pnas_bacteria/`（先 `run_estimation.py` 缓存 100 株估计，再 `analyze_hoi.py` 汇总）；结果见 `pnas_hoi_report.md`。100 株 × 3 套符号网络（非零/正/负）共 300 张 HOI 图，同调+持续条形码 约 0.2 s 算完（平均 <1 ms/图）；正效应网络 39% 的菌株 `β1>0`，负效应 27%，混合稠密网络 99% 的菌株 `β1=0`（高阶层把圈填掉）。这是目前唯一的真实数据实跑，但只有 3 个基础物种、权重/符号由估计器给出，结论受估计质量与超边→HOI 编码约定影响。
- **独立交叉校验**：与独立项目 `Path Homology Exact`（MIT，非正则 H1，Q/F_p）对随机有向图 **228 个案例**（3 个素数域）逐一比对 `β1`，**0 差异**（`experiments/crosscheck_path_homology_exact.py`）。

**数值实现要点（不是朴素筛选）**

1. `Ω_n = {u ∈ A_n | ∂u ∈ A_{n-1}}` 是线性条件：实现把 `∂` 投影到非法 `(n-1)`-路径坐标上求**核**，允许若干路径的非法面相互抵消；不是逐条路径筛选。核由稀疏增量消元直接求出（`sparse_field.kernel_of_columns`）。
2. 系数默认在素域 `F_p` 上精确计算（`p=1000003`，确定性 Miller–Rabin 校验素数），无浮点误差；也支持 `field="Q"` 精确有理数计算（较慢，适合小/中规模与挠元核对）。小素数 `F_p` 可能因挠元得到与 `Q` 不同的 Betti 数。
3. 路径枚举按维数设预算 `max_paths`（默认 200000），超限抛 `ComputationLimitError`，不静默截断。
4. `skeleton_persistence` 用各层 `H_k(D^(p)) → H_k(D^(q))` 的秩不变量分解条形码，包含孤立交互顶点在低层“出生”的情形（例 7.2 的 `[1,2]×2`）；`skeleton_rank_invariant` 与 `barcode_rank_invariant` 可反向重建校验。
5. 相对同调由对的长正合列计算：`β_n(G,G0)=β_n(G)+β_{n-1}(G0)−r_n−r_{n-1}`，`r_n=rank(H_n(G0)→H_n(G))`；与定义 6.1 的直接商复形在 30 对随机子对象上逐项一致。

**命令行**

```bash
python -m hoi_toolkit primitive --demo 3.5 --generators
python -m hoi_toolkit primitive --demo 6.2 --max-degree 2
python -m hoi_toolkit primitive --demo 7.2 --max-degree 2
python -m hoi_toolkit primitive --graph graph.json --max-degree 3 --prime 1000003 \
    --barcode-degree 1 --json out.json
python -m hoi_toolkit primitive --hyperedges edges.json --sign-mode pos --max-degree 2 --json out.json
python -m hoi_toolkit primitive --demo 3.5 --field Q --max-degree 2
```

`graph.json` 两种写法都可以：

```json
{"vertices": [0, 1, 2], "interactions": [[0, 1], [1, 2], [2, 0], [0, [1, 2]]]}
```

或直接一个交互列表 `[[0, 1], [1, 2], [0, [1, 2]]]`（基础顶点自动收集）。

**边界说明**：`Ω_n` 的维数随有向路径数增长，当前为有限维截断计算（需给 `max_degree`，并受 `max_paths` 预算保护）；系数域支持素域 `F_p` 与精确有理数域 `Q`（`field="Q"`；不支持其它系数环/有限扩域，见 `docs/validation_report.md` 第 6 节）。论文未给出的 Künneth 公式、Eilenberg–Steenrod 公理验证、多步同伦搜索、相对生成元不在本实现范围内。0.2 的估计/IntComplex 接口保持不变。完整 API 见 [`docs/api_reference.md`](docs/api_reference.md)。

## 快速开始（高阶超网络估计）

```python
from hoi_toolkit import Dataset, analyze

ds = Dataset.from_csv("bacteria.csv")      # 第一列物种名，其余列时间点
res = analyze(ds, max_factors=2)           # 估到三阶作用

print(res.edges[:3])                       # 最强的前三条边
print(res.networks["mixed"].betti)         # 各维度的 Betti 数
res.to_json("network.json")
```

命令行等价：

```bash
python -m hoi_toolkit run --data bacteria.csv --out results
```

输出三样：`*_network.json`（边表）、`*_report.html`（可视化报告）、终端摘要。

## 输入格式

**宽表**（单群落）：第一列物种名，其余列各时间点。

```
species,0,1,2,3,4
A,10,20,48,90,150
B,10,8,6,5,4
```

**长表**（多单元／多菌株）：`unit,species,time,value`。

```python
ds = Dataset.from_csv_long("long.csv")     # 各单元物种集合必须一致，否则报错
```

## 方法

### 估计

| 模型 | 形式 | 求解 |
|---|---|---|
| 乘性（默认） | `dy/dt = y·[a(1-(y/k)^r) + Σ c·Πy]` | 对数增长率 + 区间中点 + 岭回归；跨单元共享基线 |
| 加性 | `y = logistic(a,k,r) + Σ c·∫L(t)P(t)dt` | 对 c 线性，闭式解；支持 partial pooling |

两条路都输出**原始单位**系数 `coef` 与无量纲的 `coef_std`（用于跨特征比较强弱）。

### 结构

系数 → 超边（`order` = 伙伴数 + 1）→ 相互作用树：

```
(pairwise)   (A, B)
(3-way)      ((A, B), C)      主动：A、B 的组合作用于 C
             (A, (B, C))      被动：A 调节 B→C
(4-way)      (D, ((A, B), C)) 四阶被动
```

### 拓扑

维度 = 叶数；边界算子逐个删叶、符号交替。三条边 `S5→S4, S4→S3, S5→S3` 构成真正的 2 维闭链（β₂=1），加入三元生成元后被填掉。

GLMY 路径同调通过内嵌 [PathHomFast](https://github.com/WeilabMSU/PathHom) 提供（MIT，见 `NOTICE.md`）。

## 验证

```bash
python tests/test_sparse_field.py   # 稀疏 F_p/Q 线性代数（6 项）
python tests/test_validation.py     # 独立稠密参考 + 代数不变量 + 持续/Q 一致性（20 项）
python tests/test_higher_order.py   # 高阶交互有向图 + 原始 GLMY 同调（21 项）
python tests/test_cli.py            # CLI 端到端（3 项）
python tests/test_mcp_server.py     # MCP server 端到端（5 项）
python tests/test_simulated_end_to_end.py  # 模拟数据端到端（1 项）
python tests/test_correctness.py    # 原有估计/拓扑（28 项）
python tests/test_toolkit.py        # 旧接口冒烟（6 项）
# 或：python -m pytest -q
```

全部 **90 项**测试通过；详细验证矩阵、对照与复现命令见
[`docs/validation_report.md`](docs/validation_report.md)。要点：

- 独立稠密参考实现（`tests/dense_reference.py`，不使用稀疏引擎）：70 个随机有向图，
  `Ω_n` 维数、∂ 秩、Betti 数在 `F_2, F_3, F_5, F_1000003` 上 **0 差异**；
- 相对同调与定义 6.1 的直接商复形在 30 对随机子对象上 **0 差异**；
- 外部独立实现 Path Homology Exact：H1 交叉校验 **228 例 0 差异**；
- 论文例 3.5 / 4.1 / 6.2 / 6.9 / 7.2 全部复现；
- 随机图不变量：∂²=0、Euler–Poincaré 截断恒等式、生成元独立性与闭链性、
  链映射交换关系、H-同伦不变性、Mayer–Vietoris 条件（含反例拒绝）、
  条形码 ↔ 秩不变量互相重建；
- 性能基准：`python benchmarks/run_benchmarks.py --out benchmarks/results.json`
  （200 节点稀疏图 degree-2 同调约 0.04 s；稠密 10 节点约 0.006 s）；
- MCP server：子进程端到端验证协议握手/版本回落、6 个工具（例 3.5/6.2/7.2 数值一致）、
  超边图往返、参数校验与 JSON-RPC 错误码（`tests/test_mcp_server.py`，5 项）。

每一层都用**已知答案**检验，不靠"看起来合理"：

| 层 | 检验 | 实测 |
|---|---|---|
| 线性代数 | 已知方程解、正规方程、秩-零化度 | 误差 < 1e-10 |
| 边界算子 | 1–4 叶全部树形穷举 ∂²=0 | 通过 |
| 同调 | 6 个标准空间（含环面）+ arXiv:2412.02806 例 7 | 全对 |
| 加性估计 | 给定 (a,k,r)，系数应精确可解 | 误差 1.4e-12 |
| 乘性估计 | 合成真值 0 / ±0.02 / −0.03 | 误差 < 3% |
| 三阶项 | A·B→C，真值 0.0015 | 0.001507 |
| 图恢复 | 已知超图 → 数据 → 盲估 | 精确率 1.00 / 召回率 1.00 |
| 零模型 | 纯噪声 + 置换阈值 | 留下 0 条边 |

自带两个**不依赖任何外部数据**的实验：

```bash
python examples/recovery_demo.py     # 单群落失败 vs 多群落成功的对照
python examples/figure_roundtrip.py  # 已知超图 → 数据 → 盲估 → 逐边比对
```

`recovery_demo.py` 的输出很能说明问题：同一个真值超图，单个群落估出 9 条边（精确率 0.22），
40 个初始条件有跨度的群落估出 3 条边（精确率 1.00、召回率 1.00）。

## 使用前提（缺一不可）

1. **单元数 ≥ 10，且单元间初始条件有跨度**；否则三阶项与主效应共线，产生伪两两作用。
2. **特征数 < 观测数**（用 `feature_count()` 对 `n_obs` 自查）；否则是插值，`loo_r2` 返回 `None`。
3. **单元内物种集合一致**（`from_csv_long` 会强制检查）。
4. **时间轴真实**；不等间隔必须显式传 `times`。
5. **不要预先取对数**——乘性模型的因变量已经是 `dlog y/dt`。

## 已知边界

| 项 | 状态 |
|---|---|
| API | `0.7.x` 新模块仍可能微调；0.2 原有接口保持兼容 |
| 测试覆盖 | 全部 90 项；`six.py`/`fourway.py`/`triad.py`/`six_fit.py` 未纳入测试 |
| 系数域 | `F_p`（默认 `p=1000003`，快）与 `Q`（精确特征 0，较慢）可选；不支持 Z/其它域/环；小素数可能受扭元影响 |
| 性能 | 同调计算瓶颈是允许路径数（随次数/度数指数增长）；默认预算 200,000 条/维；旧版估计器仍是纯 Python，物种 > 8 或 `max_factors=3` 明显变慢 |
| 同伦/相对 | 提供单步 H-同伦见证与诱导映射；不提供多步同伦搜索；相对同调只返回 Betti 数，不返回代表闭链 |
| 平台 | 本地 Windows + CPython 3.13 验证；GitHub Actions 实跑通过 Linux Python 3.8–3.13（6/6 jobs） |
| MCP | stdio + `tools` 能力（6 个只读工具，顺序处理）；不提供 resources/prompts；`max_degree` ≤ 6、`max_paths` ≤ 2,000,000；相对同调不返回生成元 |

**不适用**：通用点云持久同调（请用 GUDHI / Ripser）；六阶以上相互作用；绝对丰度重建。

## 扩展实验、验证报告与生态调研

- 模拟数据端到端：`python examples/simulated_end_to_end.py`（4 物种 ODE 含 2 阶交互 → 80 单元含噪时序 → 估计 6/6 条超边 → HOI 同调 `β={0:1,1:1,2:0}`）。
- PNAS 三菌实数据报告：`experiments/pnas_bacteria/pnas_hoi_report.md`（复现脚本与缓存数据见同目录 `README.md`）。
- 正确性验证报告：`docs/validation_report.md`；API 参考：`docs/api_reference.md`；MCP 指南：`docs/mcp_server.md`；发布指南：`docs/publishing.md`；性能基准：`benchmarks/results.json`。
- 软件论文草稿（JOSS 风格）：`paper/paper.md` + `paper/paper.bib`；引用信息：`CITATION.cff`；变更记录：`CHANGELOG.md`。
- 现有工具包调研（GLMY / 路径同调 / 高阶网络 / 许可 / 可复用性）：`docs/ecosystem_survey.md`。

## 数据与出处

本仓库**不包含任何第三方实验数据**。方法来自：

- PNAS 2024, *Hypernetwork modeling and topology of high-order interactions for complex systems* — [10.1073/pnas.2412220121](https://doi.org/10.1073/pnas.2412220121)
- Liu et al., arXiv:2412.02806 — 相互作用树复形的定义
- GLMY 路径同调 — Grigor'yan, Lin, Murran, Yau

数值骨架（Legendre 基、SAD(1) 协方差、RK4）参考 idopNetwork 与作者公开的 R 脚本，但为独立实现。

## 许可

MIT，见 `LICENSE`。内嵌的 PathHomFast 亦为 MIT，其许可证与来源见 `hoi_toolkit/vendor/pathhomfast/LICENSE` 与 `NOTICE.md`。
