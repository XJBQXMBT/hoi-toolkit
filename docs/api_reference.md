# API 参考（hoi_toolkit 0.7.0）

> 本文档只列与“高阶交互有向图 + 原始 GLMY 同调 + 持续同调”相关的公共 API；
> 估计器与旧版拓扑接口见 `README.md`。

## 1. 数据模型

### `HigherOrderDigraph(vertices=(), interactions=(), *, auto_close=True, validate=True)`

- `vertices`：基础顶点（0 阶交互），必须可哈希且不能是 `tuple`/`list`。
- `interactions`：交互项。正阶交互写成长度为 2 的嵌套结构 `(source, target)`，
  如 `(0, (1, 2))`；允许用 list 书写，内部会规范成 tuple。
- `auto_close=True`：自动补齐所有子交互（向下封闭）。`False` 时不补，只校验。
- 校验：正阶交互必须非退化（`source != target`），源/靶/子交互必须在图内。
- 属性/方法：
  - `terms`、`vertices`、`interactions`、`levels`、`order`
  - `validate() → True`
  - `skeleton(p)`、`skeletons()`
  - `flatten() → FlatDigraph`：定义 3.7 的关联展平有向图 `D(G)`
  - `filtration_flat(p) → FlatDigraph`：定义 7.1 前固定 `V_G` 的 `D^(p)(G)`
  - `to_dict()` / `HigherOrderDigraph.from_dict(data)`
  - `is_subobject_of(ambient)`、`is_induced_subobject_of(ambient)`

### `FlatDigraph(vertices, edges)`

普通有向图，顶点可为任意可哈希对象（包括嵌套交互项）。重复顶点抛 `ValueError`，
重复边自动去重，边端点必须属于顶点集。提供 `out_neighbors`、`in_neighbors`、`has_edge`、
`to_dot()`。

### 映射与同态

- `validate_digraph_map(G, H, mapping, strict=False)`：按定义 3.9/3.10 校验；返回规范化映射。
- `is_digraph_map`、`is_strict_homomorphism`：布尔包装。
- `strict_homomorphism_from_vertices(G, H, vertex_mapping)`：由基础顶点映射递归延拓并校验。
- `box_product(G, n, *, orientation="forward")`：盒积 `G ⊠ I_n`；`forward`/`backward` 选择每条
  `I_n` 边方向。
- `one_step_homotopy_witness(G, H, f_mapping, g_mapping)`：尝试 `I_1` 两种定向，返回严格同态
  `F: G ⊠ I_1 → H`（完整映射）或 `None`（仅代表未找到单步 H-同伦，不排除多步）。

## 2. 原始 GLMY 同调

### `PrimitivePathComplex(digraph, max_degree=2, *, prime=DEFAULT_PRIME, max_paths=DEFAULT_MAX_PATHS, field="Fp")`

- `digraph`：`FlatDigraph` 或 `HigherOrderDigraph`（自动展平 `D(G)`）。
- `field`：`"Fp"`（默认，素域）或 `"Q"`（有理数域，精确特征 0，较慢）。
- `prime`：`field="Fp"` 时为 [2, 2^64) 内的素数（确定性 Miller–Rabin 校验），默认 `1,000,003`；
  `field="Q"` 时必须留默认值（否则 `ValueError`）。
- `max_degree`：计算 `H_0..H_max_degree`，内部构造到 `chain_top=max_degree+1`。
- `max_paths`：任一维允许路径数预算；超过抛 `ComputationLimitError`。
- 属性 `field_name`（`"Fp"`/`"Q"`）、`prime`（Q 时为 `None`）、`F`（域对象）。
- 属性/方法：
  - `paths[n]`、`path_index[n]`：允许 n-路径及索引
  - `omega[n]`：`Ω_n` 的基链（`{path_tuple: coef}`）
  - `dim_omega(n)`、`rank_D(n)`、`betti()`、`homology(with_generators=False)`
  - `generators(n)`：`H_n` 的代表闭链列表
  - `cycle_basis(n)` / `cycle_basis_paths(n)`：闭链空间基
  - `boundary_columns(n)`：`Ω_n → Ω_{n-1}` 的稀疏列（`paths[n-1]` 下标坐标）
  - `boundary_image_basis(n)`：`im ∂_{n+1}` 的独立生成元
  - `coordinate_solver(n)`、`solve_in_omega(n, ambient_vector)`：Ω_n 坐标求解
  - `check_boundary_squared()`：校验 `∂(Ω_n) ⊆ Ω_{n-1}` 且 `∂²=0`
  - `dense_boundary_matrix(n)` / `D[n]`：兼容旧接口的惰性稠密坐标矩阵（不建议用于大图）

### `primitive_homology(digraph, max_degree=2, *, prime=DEFAULT_PRIME, max_paths=DEFAULT_MAX_PATHS, with_generators=False, field="Fp") → HomologyResult`

- `HomologyResult` 字段：`betti`、`generators`、`field`、`prime`（Q 时为 `None`）、`max_degree`、`omega_dims`、`path_counts`。
- 系数为 Q 时 `generators` 中的系数是精确 `Fraction`；`to_dict()` 将整数输出为 int、非整数输出为精确字符串。
- `to_dict()` 返回 JSON 友好字典。

### `relative_homology(G, G0, max_degree=2, *, prime=..., max_paths=..., field="Fp") → HomologyResult`

`G0` 必须是 `G` 的子高阶交互有向图（否则 `ValueError`）。返回相对 Betti 数
（`omega_dims` 为商链维数 `dim Ω_n(G) − dim Ω_n(G0)`）。实现使用对的长正合列，
与定义 6.1 的商复形逐项等价（见验证报告）。

### `induced_chain_map(G, H, mapping, max_degree=2, *, prime=..., max_paths=..., field="Fp") → Dict[int, List[List[Any]]]`

严格同态诱导的链映射矩阵；`{n: 矩阵}`，形状 `dim Ω_n(H) × dim Ω_n(G)`。

### `induced_homology_map(G, H, mapping, degree=1, *, prime=..., max_paths=..., field="Fp") → InducedHomologyMap`

字段：`degree`、`matrix`（`β_degree(H) × β_degree(G)`，元素为域元素）、`domain_betti`、`codomain_betti`、`field`、`prime`（Q 时为 `None`）。

### `mayer_vietoris_conditions(G1, G2, max_degree=2, *, prime=..., max_paths=..., field="Fp") → dict`

按引理 6.6 校验：`G = G1 ∪ G2`、`G0 = G1 ∩ G2`，返回
`{"holds", "path_containment", "surjective", "checked_through_degree", "path_details", "surj_details", "union", "intersection"}`。

## 3. 骨架过滤持续同调

### `skeleton_persistence(G, degree=1, *, prime=..., max_paths=..., field="Fp") → List[dict]`

返回条形码 `[{"degree", "birth", "death" (int 或 None), "multiplicity"}]`。
区间记号沿用论文：`[birth, death]`，`death=None` 表示存活到最后一层（`∞`）。

### `skeleton_rank_invariant(G, degree=1, *, prime=..., max_paths=..., field="Fp") → Dict[(i,j), int]`

秩不变量 `R(i,j)=rank(H_degree(D^i)→H_degree(D^j))`（`i ≤ j`）。

### `barcode_rank_invariant(bars, n_levels) → Dict[(i,j), int]`

由条形码重建秩不变量；与 `skeleton_rank_invariant` 互为验证。

### `format_barcode(bars) → str`

格式化输出，例如 `"{ [1,∞], [2,∞]x2 }"`。

## 4. 数据桥与工具

- `hyperedges_to_higher_order_digraph(vertices, edges, *, sign_mode="mixed", min_weight=0.0, triple_form="active", bracketing="left")`
  - 边对象可为 dict 或带属性的对象，字段 `tail`、`head`、可选 `sign`、`weight`。
  - `sign_mode`：`mixed`（非零）、`pos`、`neg`、`all`。
  - `tail` 长度 1 → 1 阶 `(a,h)`；长度 m≥2 → 按字符串序规范伙伴后左/右结合嵌套（默认左结合），交互阶为 m。
  - 已嵌套的单个伙伴交互传 `tail=[nested_interaction]` 可原样接到 `head`。
  - **不同括号方式给出不同 HOI 图**，做跨数据比较前应固定约定并做敏感性分析。
- `boundary_chain(chain, p)`：对 `{path: coef}` 施加全路径模边界；0-路径边界为 0。
- `chain_to_vector`、`vector_to_chain`：兼容坐标转换。

## 5. 稀疏域线性代数模块（`hoi_toolkit.sparse_field`）

不直接在顶层包导出，但为公开文档化的算法模块（支持 `F_p` 与 `Q`）：

- `is_prime(n)`（确定性 Miller–Rabin，64 位）、`validate_prime(p)`（要求素数且 `< 2^64`）
- 域对象：`Field`、`PrimeField(p)`、`RationalField()`、`RATIONAL`、`as_field(spec)`
  （`spec` 可为素数 int、`"Q"`/`"QQ"`、`None` 或域对象）
- `clean_vector(vec, field)`、`sparse_rank(vectors, field)`
- `SparseEchelon(field)`：增量基（`.add(vec)`, `.rank`, `.reduce`, `.contains`）
- `kernel_of_columns(columns, field)`：列向量矩阵右零空间的一组基
- `CoordinateSolver(basis_vectors, field)`：`.solve(target)`, `.contains(target)`

## 6. 错误类型

| 异常 | 触发条件 |
|---|---|
| `ValueError` | 非法输入（非素数、负次数、重复顶点、非法交互、非子对象、映射不满足定义等） |
| `TypeError` | 传入了错误类型（如非 `FlatDigraph`/`HigherOrderDigraph`） |
| `ComputationLimitError` | 允许路径数超过 `max_paths` 预算 |
| `AssertionError` | `check_boundary_squared()` 发现内部一致性失败（理论上不应出现） |

## 7. MCP server（`hoi_toolkit.mcp_server`，0.7 新增）

纯标准库实现的 MCP（Model Context Protocol）stdio server，让 AI 客户端把工具包当工具直接调用。

- 启动：`python -m hoi_toolkit.mcp_server`、安装后的 `hoi-mcp`、`python -m hoi_toolkit mcp`，
  或直接运行 `hoi_toolkit/mcp_server.py`。
- 可嵌入测试的入口：`serve_stdio(stdin=None, stdout=None, server=None) → int`、
  `McpServer().handle(message) → dict | None`。
- 协议：逐行 UTF-8 JSON-RPC 2.0；支持协议版本 `2024-11-05`、`2025-03-26`、`2025-06-18`；
  能力只有 `tools`（`listChanged: false`）；支持 `initialize`、`ping`、`tools/list`、`tools/call`。
- 6 个只读工具：`validate_higher_order_digraph`、`flatten_higher_order_digraph`、
  `primitive_homology`、`relative_homology`、`skeleton_persistence`、`hyperedges_homology`。
- 结果：`content[0].text` 为格式化 JSON，同时提供 `structuredContent`；参数/计算错误以
  `result.isError=true` 返回；未知工具 `-32602`、未知方法 `-32601`、坏 JSON `-32700`。
- 预算：`max_degree` 1–6、`max_paths` ≤ 2,000,000；`field="Q"` 时不得传 `prime`。
- 客户端配置与完整示例见 [`docs/mcp_server.md`](mcp_server.md)。

## 8. 最小示例

```python
from hoi_toolkit import (
    HigherOrderDigraph, primitive_homology, relative_homology,
    skeleton_persistence, skeleton_rank_invariant, barcode_rank_invariant,
    format_barcode, example_7_2,
)

G = HigherOrderDigraph(
    vertices=[0, 1, 2],
    interactions=[(0, 1), (1, 2), (2, 0), (0, (1, 2))],
)
print(G.order)                                  # 2
print(primitive_homology(G, max_degree=2).betti)  # {0: 1, 1: 1, 2: 0}

G0 = HigherOrderDigraph(vertices=[0, 1, 2], interactions=[(0, 1), (1, 2), (0, (1, 2))])
print(relative_homology(G, G0, max_degree=2).betti)  # {0: 0, 1: 1, 2: 0}

# 精确有理数域 Q（特征 0）
print(primitive_homology(G, max_degree=2, field="Q").betti)  # {0: 1, 1: 1, 2: 0}
print(primitive_homology(G, max_degree=2, field="Q").to_dict()["field"])  # "Q"

H = example_7_2()
bars = skeleton_persistence(H, degree=1)
print(format_barcode(bars))                      # { [1,∞], [2,∞]x2 }
R = skeleton_rank_invariant(H, degree=1)
assert barcode_rank_invariant(bars, H.order + 1) == R
```
