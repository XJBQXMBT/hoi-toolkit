# hoi_toolkit

从时间序列估计**高阶相互作用超网络**，并计算它的拓扑形状。零第三方依赖，纯 Python 标准库。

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
pip install -e .
# 或直接使用（无需安装）
export PYTHONPATH=/path/to/hoi_toolkit_repo
```

要求 Python ≥ 3.8，**无第三方依赖**。

## 快速开始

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
python tests/test_correctness.py     # 28 项，约 5 秒
```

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
| API | `0.2.x` 未冻结 |
| 测试覆盖 | 28 项集中在核心路径；`six.py`/`fourway.py`/`triad.py`/`six_fit.py` 未纳入测试 |
| 置信区间 | 有 LOO 与置换检验，无 bootstrap CI |
| 性能 | 物种 > 8 或 `max_factors=3` 明显变慢（纯 Python） |
| 平台 | 仅在 Windows + CPython 3.13 验证过 |

**不适用**：通用点云持久同调（请用 GUDHI / Ripser）；六阶以上相互作用；绝对丰度重建。

## 数据与出处

本仓库**不包含任何第三方实验数据**。方法来自：

- PNAS 2024, *Hypernetwork modeling and topology of high-order interactions for complex systems* — [10.1073/pnas.2412220121](https://doi.org/10.1073/pnas.2412220121)
- Liu et al., arXiv:2412.02806 — 相互作用树复形的定义
- GLMY 路径同调 — Grigor'yan, Lin, Murran, Yau

数值骨架（Legendre 基、SAD(1) 协方差、RK4）参考 idopNetwork 与作者公开的 R 脚本，但为独立实现。

## 许可

MIT，见 `LICENSE`。内嵌的 PathHomFast 亦为 MIT，其许可证与来源见 `hoi_toolkit/vendor/pathhomfast/LICENSE` 与 `NOTICE.md`。
