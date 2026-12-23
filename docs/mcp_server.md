# MCP Server 使用指南（hoi_toolkit 0.7.0）

`hoi_toolkit` 自带一个**零第三方依赖**的 [MCP（Model Context Protocol）](https://modelcontextprotocol.io/)
server。它通过 stdio 暴露 6 个只读工具，让 Claude Desktop、Cursor、WorkBuddy
等支持 MCP 的 AI 客户端直接调用高阶交互有向图校验、原始 GLMY 同调、相对同调、
骨架过滤持续条形码和超边分析，不需要 AI 自己写 Python。

实现：`hoi_toolkit/mcp_server.py`（纯标准库，JSON-RPC 2.0，一行一条 UTF-8 JSON 消息）。

---

## 1. 启动方式

三种等价方式，任选其一：

```bash
# A. 模块方式（安装后或仓库根目录）
python -m hoi_toolkit.mcp_server

# B. 安装后提供的命令（pip install 后）
hoi-mcp

# C. 复用 CLI
python -m hoi_toolkit mcp

# D. 不安装，直接指向脚本路径
python /path/to/hoi-toolkit/hoi_toolkit/mcp_server.py
```

要求 Python ≥ 3.8，无需任何第三方包。也可用官方 Inspector 调试（需要 Node）：

```bash
npx @modelcontextprotocol/inspector python -m hoi_toolkit.mcp_server
```

---

## 2. 客户端配置

### 通用 stdio 配置

Claude Desktop（`claude_desktop_config.json`）、Cursor（`.cursor/mcp.json`）、
WorkBuddy 自定义 MCP 连接器等都接受同样的 `mcpServers` 结构：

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

先安装到该 Python 环境（固定到版本标签，结果可复现）：

```bash
pip install "git+https://github.com/XJBQXMBT/hoi-toolkit.git@v0.7.0"
```

**不安装的写法**（直接运行仓库里的脚本）：

```json
{
  "mcpServers": {
    "hoi-toolkit": {
      "command": "python",
      "args": ["E:/path/to/hoi-toolkit/hoi_toolkit/mcp_server.py"]
    }
  }
}
```

**Windows 注意**：若 `python` 不在 PATH，把 `command` 换成 `python.exe` 的完整路径
（或某个虚拟环境里的 `Scripts\\python.exe`），JSON 中反斜杠要写成 `\\`。

**WorkBuddy 用户**：可在连接器管理页右上角「自定义连接器」添加上述本地 stdio
命令；或写入 `C:\Users\<你>\.workbuddy\mcp.json` 的 `mcpServers`，然后在连接器
管理页对该 server 点「信任 / Trust」启用。也可以直接把命令交给 WorkBuddy 帮你写入
配置（注意注入的 `mcpServers` 键值格式）。

配置保存后重启客户端或刷新连接器，即可在对话里让 AI 调用，例如：

> 用 hoi-toolkit 校验这个高阶交互有向图 `{...}`，再用 max_degree=2、with_generators=true
> 算原始 GLMY 同调，并告诉我 H₁ 的生成元由哪些路径组成。

> 这批有向超边在我的 `edges.json` 里。请用 hyperedges_homology，sign_mode=pos，
> persistence_degree=1，汇报 Betti 数与持续条形码。

---

## 3. 工具一览

| 工具 | 作用 | 关键参数 |
|---|---|---|
| `validate_higher_order_digraph` | 校验图：递归项合法性、非退化、向下封闭（输入是否已闭合 / 自动补齐多少项）、阶数、各阶数量、展平图顶点/边数 | `digraph` |
| `flatten_higher_order_digraph` | 返回关联展平有向图 D(G)（定义 3.7）的顶点与边 | `digraph` |
| `primitive_homology` | 原始 GLMY 同调 `H_n(G)`：Betti 数、`Ω_n` 维数、允许路径数；可选生成元（代表闭链） | `digraph`, `max_degree`(默认 2，1–6), `field`("Fp" 默认/"Q"), `prime`, `max_paths`, `with_generators` |
| `relative_homology` | 相对同调 `H_n(G, G0)`（定义 6.1 / 命题 6.3），`subgraph` 必须是 `digraph` 的子对象 | `digraph`, `subgraph`, `max_degree`, `field`, `prime`, `max_paths` |
| `skeleton_persistence` | 骨架过滤持续同调条形码（第 7 节）：`bars`（birth/death，death=null 表示 +∞，multiplicity）与 `barcode` 字符串 | `digraph`, `degree`(默认 1), `field`, `prime`, `max_paths` |
| `hyperedges_homology` | 有向超边列表 → 编码为 HOI 有向图 → 原始同调；可选同时算持续条形码、返回编码后的图定义 | `vertices`, `edges`, `sign_mode`, `min_weight`, `bracketing`, `persistence_degree`, `return_graph`, `field`, `prime`, `max_degree`, `max_paths`, `with_generators` |

所有工具只读、确定性、无副作用；结果同时放在 MCP 的 `content[0].text`（格式化 JSON）
与 `structuredContent`（结构化对象）中。工具级参数错误返回 `isError: true`。

---

## 4. 图输入格式

```json
{
  "vertices": [0, 1, 2],
  "interactions": [[0, 1], [1, 2], [2, 0], [0, [1, 2]]]
}
```

这是论文例 3.5 的 2 阶交互有向图：

- `vertices` 是基础顶点（0 阶交互），字符串或数字；可省略，叶子会自动收集；
- `interactions` 的每个元素是基础顶点或递归二元数组 `[source, target]`：
  - `[0, 1]` 表示 1 阶交互 `0 → 1`；
  - `[0, [1, 2]]` 表示 2 阶交互 `0 → (1→2)`（0 作用于“1 作用于 2”这条关系）；
  - `[[1, 2], 3]` 表示 `(1→2) → 3`；
  - 源与靶相同（如 `[0, 0]`）非法（退化）；
- 缺省子交互会自动补齐（向下封闭）。若需要严格检查，`validate_higher_order_digraph`
  会报告 `input_downward_closed` 与 `auto_closed_added_terms`；研究要求显式闭合时请把
  子交互也列在 `interactions` 中。
- 也接受直接传入交互项数组（不带 `vertices` 包装）。

### 超边输入（`hyperedges_homology`）

```json
{
  "vertices": ["A", "B", "C", "D"],
  "edges": [
    {"tail": ["A", "B"], "head": "C", "sign": 1, "weight": 0.9},
    {"tail": ["C"], "head": "A", "sign": -1, "weight": 0.8},
    {"tail": ["A"], "head": "B", "sign": 1, "weight": 0.7}
  ],
  "sign_mode": "pos",
  "persistence_degree": 1,
  "return_graph": true
}
```

固定编码约定（`encoding` 字段会回显）：

- 2 体超边 `tail=[a] → head=h` → 1 阶交互 `(a, h)`；
- 3 体超边 `tail=[a,b] → head=h` → 2 阶交互 `((a,b), h)`，并自动补 `(a,b)` 种子边；
- 4 体及以上：伙伴按字符串序排序后，按 `bracketing="left"`（默认）或 `"right"` 嵌套；
- `sign_mode`：`mixed`（sign≠0，默认）/ `pos`（sign>0）/ `neg`（sign<0）/ `all`；
- `return_graph=true` 时结果包含 `graph_definition`，可直接作为 `digraph` 传给其他工具；
- 不同 `bracketing` 会产生不同的高阶交互有向图与可能不同的同调结果，跨数据集比较需固定约定。

---

## 5. 返回结果要点

`primitive_homology` / `hyperedges_homology` 主要字段：

```json
{
  "field": "Fp",
  "prime": 1000003,
  "max_degree": 2,
  "betti": {"0": 1, "1": 1, "2": 0},
  "betti_text": "β0=1 β1=1 β2=0",
  "omega_dims": {"0": 4, "1": 4, "2": 0},
  "path_counts": {"0": 4, "1": 4, "2": 4},
  "generators": {"1": [[{"path": [2, 0], "coef": 1}, ...]]},
  "generators_text": {"1": ["(2, 0) + (1, 2) + (0, 1)"]},
  "graph": {"order": 2, "n_base_vertices": 3, "n_interactions": 4, "levels": {"0": 3, "1": 3, "2": 1}}
}
```

- `betti` 的键是次数的字符串形式（JSON 对象键必须是字符串）；`generators` 仅在
  `with_generators=true` 时出现，路径元素为递归数组（交互顶点会嵌套）。
- `skeleton_persistence` 返回 `bars`（每项 `{degree, birth, death, multiplicity}`，
  `death=null` 表示 ∞）与 `barcode` 字符串。论文例 7.2：`degree=1` 得到
  `{ [1,∞], [2,∞]x2 }`；`degree=0` 得到 `{ [0,∞], [0,1]x3, [1,2]x2 }`。
- `field="Q"` 时 `prime` 为 `null`，精确有理系数以整数或字符串（如 `"1/2"`）输出；
  不能同时指定 `prime`。`Q` 使用 `fractions.Fraction`，较大图会明显慢于 `Fp`。
- 相对同调只返回 Betti 数与商链维数，不返回代表闭链。

---

## 6. 协议与限制

- **协议版本**：支持 `2024-11-05`、`2025-03-26`、`2025-06-18`；`initialize` 会回显客户端
  请求的受支持版本，否则回落到最新支持版本 `2025-06-18`。
- **能力**：仅 `tools`（`listChanged: false`）；不提供 resources / prompts 能力。
- **通知**：`notifications/initialized` 等通知不产生响应；未知通知忽略。
- **错误码**：坏 JSON → `-32700`；非对象或批量消息 → `-32600`；未知工具或非法参数结构 →
  `-32602`；未知方法 → `-32601`；内部异常 → `-32603`。工具执行期输入错误以
  `result.isError=true` 返回，不终止连接。
- **预算**：`max_degree` 限 1–6；`max_paths` 默认 200,000、上限 2,000,000；
  允许路径数超限时返回 `isError`（提示 `ComputationLimitError`），不会静默截断。
- **stdout 纯净**：协议消息独占 stdout，诊断信息只写 stderr（异常时含 traceback）；
  使用 UTF-8 二进制 I/O，避免 Windows 默认 GBK/cp936 终端导致中文乱码。
- **并发**：单进程顺序处理请求（长计算会阻塞后续请求直到完成）；若客户端支持超时，
  大图可先降低 `max_degree` 或抽样。

---

## 7. 与 Python / CLI 的对应

| MCP 工具 | Python API | CLI |
|---|---|---|
| `validate_higher_order_digraph` | `HigherOrderDigraph(...).validate()` / `.levels` | — |
| `flatten_higher_order_digraph` | `G.flatten()` | — |
| `primitive_homology` | `primitive_homology(G, ...)` | `hoi primitive --demo/--graph ...` |
| `relative_homology` | `relative_homology(G, G0, ...)` | `hoi primitive --demo 6.2` |
| `skeleton_persistence` | `skeleton_persistence(G, degree=...)` | `hoi primitive --barcode-degree ...` |
| `hyperedges_homology` | `hyperedges_to_higher_order_digraph(...)` + `primitive_homology` | `hoi primitive --hyperedges edges.json ...` |

---

## 8. 验证

`tests/test_mcp_server.py` 通过真实子进程（`python -m hoi_toolkit.mcp_server`
与直接脚本路径两种启动方式）做端到端测试：

- `initialize` 协议版本回显/回落、`notifications/initialized` 不响应、`ping`、`tools/list` 6 个工具与只读注解、`instructions`；
- 论文例 3.5 的 `betti`（`β0=1 β1=1 β2=0`）与 H₁ 生成元（三条红边路径）、例 6.2 相对同调、例 7.2 的 H₀/H₁ 两条条形码；
- `field="Q"` 与 `field="Q"`+`prime` 冲突、合数 `prime`、`max_degree` 越界、退化交互、非子对象 `subgraph`、空 `tail`、`persistence_degree` 越界；
- 校验工具对已闭合/未闭合输入的区分与自动补齐计数；展平图包含升格后的交互顶点；
- 超边 JSON → `graph_definition` → `primitive_homology` 往返一致；
- 未知工具 `-32602`、未知方法 `-32601`、坏 JSON `-32700`、批量消息 `-32600`，随后正常请求仍可处理。

运行：

```bash
python tests/test_mcp_server.py
# 或全量：python -m pytest -q
```
