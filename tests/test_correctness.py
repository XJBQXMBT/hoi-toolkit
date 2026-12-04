# -*- coding: utf-8 -*-
"""工具正确性测试：每一层都用**已知答案**检验，不依赖外部数据。

    python tests/test_correctness.py            # 全部
    python tests/test_correctness.py --fast     # 跳过较慢的统计检验

设计原则
--------
1. **精确答案优先**：能用解析解/已知定理检验的，不用"看起来合理"代替。
2. **生成—恢复**：估计器一律用「造已知真值的数据 → 盲估 → 比对」检验。
3. **不变量**：∂²=0、秩-零化度、Betti 非负、过参数化时 LOO 必须为 None。
4. 每个断言都写明「期望值从哪来」，避免测试本身成为循环论证。
"""
from __future__ import annotations

import math
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hoi_toolkit import Dataset, analyze
from hoi_toolkit.additive import additive_basis, fit_strain, logistic_curve
from hoi_toolkit.benchmarks import simplicial_betti
from hoi_toolkit.intcomplex import IntComplex, boundary, drop_leaf, leaves
from hoi_toolkit.linalg import nullspace, rank, ridge, solve
from hoi_toolkit.model import fit_species, permutation_null, quantile
from hoi_toolkit.pipeline import feature_count

PASS, FAIL = [], []


def check(name, fn):
    try:
        detail = fn()
        PASS.append((name, detail or ""))
        print("  PASS  %-42s %s" % (name, detail or ""))
    except AssertionError as exc:
        FAIL.append((name, str(exc)))
        print("  FAIL  %-42s %s" % (name, exc))
    except Exception as exc:                     # noqa: BLE001
        FAIL.append((name, "%s: %s" % (type(exc).__name__, exc)))
        print("  ERR   %-42s %s: %s" % (name, type(exc).__name__, exc))


# ---------------------------------------------------------------- 1. 线性代数

def t_solve():
    """3×3 方程，解已知。"""
    A = [[4, 1, 2], [1, 3, 0], [2, 0, 5]]
    x = [1.0, 2.0, 3.0]
    b = [sum(A[i][j] * x[j] for j in range(3)) for i in range(3)]
    got = solve(A, b)
    assert max(abs(got[i] - x[i]) for i in range(3)) < 1e-10, got
    return "误差 < 1e-10"


def t_ridge_normal_eq():
    """岭回归必须满足正规方程 (XᵀX+λI)c = Xᵀy。"""
    rnd = random.Random(0)
    X = [[1.0] + [rnd.gauss(0, 1) for _ in range(3)] for _ in range(15)]
    y = [rnd.gauss(0, 1) for _ in range(15)]
    lam = 0.7
    c = ridge(X, y, lam)
    p = len(X[0])
    resid = []
    for i in range(p):
        lhs = sum(sum(r[i] * r[j] for r in X) * c[j] for j in range(p)) + lam * c[i]
        rhs = sum(X[r][i] * y[r] for r in range(len(X)))
        resid.append(abs(lhs - rhs))
    assert max(resid) < 1e-8, max(resid)
    return "正规方程残差 < 1e-8"


def t_rank_nullity():
    """秩-零化度定理，且零空间向量必须真的落在核里。"""
    rnd = random.Random(1)
    M = [[rnd.randint(0, 5) for _ in range(7)] for _ in range(4)]
    r = rank(M, 7)
    ns = nullspace(M, 7)
    assert r + len(ns) == 7, (r, len(ns))
    for v in ns:
        for row in M:
            assert sum(a * b for a, b in zip(row, v)) % 1000000007 == 0
    return "rank %d + null %d = 7" % (r, len(ns))


# ---------------------------------------------------------------- 2. 树与边界

def t_drop_leaf():
    """删叶：父节点由存活兄弟顶替。"""
    t = (("a", "b"), "c")
    assert leaves(t) == 3
    assert drop_leaf(t, 2) == ("a", "b")
    assert drop_leaf(t, 0) == ("b", "c")
    assert drop_leaf(t, 1) == ("a", "c")
    return "3 种删叶结果正确"


def t_boundary_square_zero():
    """∂²=0：对 1–4 叶的全部树形穷举。"""
    def trees(n):
        if n == 1:
            return ["x"]
        out = []
        for k in range(1, n):
            for a in trees(k):
                for b in trees(n - k):
                    out.append((a, b))
        return out

    bad = []
    for n in range(2, 5):
        for t in trees(n):
            acc = {}
            for f, c in boundary(t).items():
                for g, e in boundary(f).items():
                    acc[g] = acc.get(g, 0) + c * e
            if any(v for v in acc.values()):
                bad.append(t)
    assert not bad, bad[:3]
    return "1–4 叶全部树形，∂²=0"


# ---------------------------------------------------------------- 3. 复形与同调

def t_paper_triangle():
    """论文点名的三条边构成 2 维闭链：β₂=1；补上三元生成元后归零。"""
    three = {("S5", "S4"): 0.0, ("S4", "S3"): 0.0, ("S5", "S3"): 0.0}
    b = IntComplex(three).betti()
    assert b[2] == 1, b
    filled = dict(three)
    filled[(("S5", "S4"), "S3")] = 1.0
    assert IntComplex(filled).betti()[2] == 0
    return "β₂ = 1 → 0"


def t_betti_nonnegative():
    """随机滤流下 Betti 不得为负（负值意味着边界像被高估）。"""
    names = ["a", "b", "c", "d", "e"]
    gens = [(a, b) for a in names for b in names if a < b]
    gens += [((a, b), c) for a, b in gens[:6] for c in names if c not in (a, b)]
    for seed in range(40):
        rnd = random.Random(seed)
        sub = rnd.sample(gens, rnd.randint(3, 12))
        wt = {t: rnd.uniform(0, 1) for t in sub}
        cx = IntComplex(wt)
        for thr in sorted(wt.values()):
            b = cx.betti(thr)
            assert all(v >= 0 for v in b.values()), (seed, thr, b)
    return "40 组随机滤流 × 全阈值"


def t_betti_full_complex():
    """滤流取满时，Betti 必须等于该复形的直接计算值。"""
    wt = {("a", "b"): 0.1, ("b", "c"): 0.2, ("a", "c"): 0.3,
          (("a", "b"), "c"): 0.4}
    cx = IntComplex(wt)
    b = cx.betti(max(wt.values()))
    # 实心三角形：β₀=1，其余为 0
    assert b[1] == 1 and b[2] == 0, b
    return "实心三角形 β₀=1，其余 0"


def t_simplicial_spaces():
    """6 个标准空间：答案来自教科书。"""
    for name, (faces, expect) in simplicial_spaces().items():
        got = simplicial_betti(faces, max_dim=3)[0]
        vec = tuple(got[d] for d in range(4))
        assert vec == expect, "%s: %s != %s" % (name, vec, expect)
    return "6 个空间（含环面）全对"


def simplicial_spaces():
    from hoi_toolkit.benchmarks import SPACES
    return SPACES


# ---------------------------------------------------------------- 4. 数据集

def t_dataset_csv():
    """CSV 往返：有表头/无表头都要正确，时间标签要读进来。"""
    rows = ["time,0,1,2", "A,10,20,30", "B,5,8,12"]
    d = tempfile.mkdtemp()
    p = os.path.join(d, "t.csv")
    open(p, "w", encoding="utf-8").write("\n".join(rows))
    ds = Dataset.from_csv(p)
    assert ds.labels == ["A", "B"], ds.labels
    assert ds.matrix == [[10, 20, 30], [5, 8, 12]], ds.matrix
    assert ds.times == [0.0, 1.0, 2.0], ds.times
    return "标签/矩阵/时间全对"


def t_dataset_transform():
    """预处理三步：首点对齐、整体非负、差值等于 log((y_i+1)/(y_{i-1}+1))。"""
    ds = Dataset.from_matrix([[10, 20, 40], [5, 5, 20]], labels=["A", "B"])
    t = ds.transformed()
    assert abs(t.matrix[0][0] - t.matrix[1][0]) < 1e-12
    assert min(min(r) for r in t.matrix) >= -1e-12
    got = [t.matrix[0][i] - t.matrix[0][i - 1] for i in range(1, 3)]
    want = [math.log(21 / 11), math.log(41 / 21)]
    assert max(abs(a - b) for a, b in zip(got, want)) < 1e-12, (got, want)
    return "首点对齐、非负、差值为 log((y+1) 比值)"


def t_dataset_multunit():
    """多单元：单元数、样本行数、平移量全局一致。"""
    units = [[[1, 2, 4], [3, 4, 5]], [[1, 1, 9], [3, 3, 3]]]
    ds = Dataset.from_units(units, ["A", "B"], times=[0, 1, 2])
    assert ds.n_units == 2 and ds.matrix == units[0]
    t = ds.transformed()
    assert t.n_units == 2
    assert min(min(r) for u in t.units for r in u) >= -1e-12
    return "2 单元，全局平移"


def t_dataset_long():
    """长表读取：unit/species/time/value → 多单元矩阵，缺失补 0。"""
    lines = ["unit,species,time,value"]
    for u, base in (("r1", 10), ("r2", 20)):
        for s, k in (("A", 1), ("B", 2)):
            for t in (0, 1, 2):
                lines.append("%s,%s,%d,%d" % (u, s, t, base * k + t))
    d = tempfile.mkdtemp()
    p = os.path.join(d, "long.csv")
    open(p, "w", encoding="utf-8").write("\n".join(lines))
    ds = Dataset.from_csv_long(p)
    assert ds.labels == ["A", "B"], ds.labels
    assert ds.times == [0.0, 1.0, 2.0], ds.times
    assert ds.n_units == 2
    assert ds.units[0][0] == [10, 11, 12], ds.units[0][0]
    assert ds.units[1][1] == [40, 41, 42], ds.units[1][1]
    return "2 单元 × 2 物种 × 3 时间点"


def t_dataset_long_guard():
    """物种组成不同的单元必须报错，不能静默补 0。"""
    lines = ["unit,species,time,value",
             "u1,A,0,1", "u1,A,1,2", "u1,B,0,1", "u1,B,1,2",
             "u2,A,0,1", "u2,A,1,2", "u2,C,0,1", "u2,C,1,2"]
    d = tempfile.mkdtemp()
    p = os.path.join(d, "hetero.csv")
    open(p, "w", encoding="utf-8").write("\n".join(lines))
    try:
        Dataset.from_csv_long(p)
    except ValueError as exc:
        assert "物种集合不一致" in str(exc), exc
    else:
        raise AssertionError("物种组成不同却未报错")
    # 显式允许时才补 0
    ds = Dataset.from_csv_long(p, require_same_species=False)
    assert ds.labels == ["A", "B", "C"], ds.labels
    assert ds.units[1][1] == [0.0, 0.0], ds.units[1][1]
    return "异构单元报错；显式允许时补 0"


def t_dataset_errors():
    """非法输入必须报错，而不是静默算错。"""
    for bad in (lambda: Dataset(["A"], []),
                lambda: Dataset(["A", "B"], [[1, 2]]),
                lambda: Dataset(["A"], [[1, 2], [3, 4]]),
                lambda: Dataset(["A"], [[1, 2]], times=[0])):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("应当报 ValueError")
    return "4 类非法输入均报错"


# ---------------------------------------------------------------- 5. 估计器

TIMES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def _sim_units(n_species, rhs_factory, R=40, spread=2.0, noise=0.0, seed=5):
    rnd = random.Random(seed)

    def sim(init):
        def rhs(v):
            return rhs_factory(v)
        y = list(init)
        out = [list(y)]
        for _ in range(len(TIMES) - 1):
            for _ in range(20):
                h = 1 / 20
                q1 = rhs(y)
                q2 = rhs([y[i] + h / 2 * q1[i] for i in range(n_species)])
                q3 = rhs([y[i] + h / 2 * q2[i] for i in range(n_species)])
                q4 = rhs([y[i] + h * q3[i] for i in range(n_species)])
                y = [max(y[i] + h / 6 * (q1[i] + 2 * q2[i] + 2 * q3[i] + q4[i]),
                         1e-6) for i in range(n_species)]
            out.append([v * (1 + rnd.gauss(0, noise)) if noise else v for v in y])
        return [[out[t][j] for t in range(len(TIMES))] for j in range(n_species)]

    units = [sim([math.exp(rnd.uniform(-spread, spread)) + 0.5
                  for _ in range(n_species)]) for _ in range(R)]
    return units


def t_additive_basis():
    """B₀(t)=∫1·P ds：取 P≡1 时应精确等于 t−t₀。"""
    times = [0, 1, 2, 3, 4]
    B = additive_basis(times, [1.0] * 5, order=1)
    assert max(abs(B[0][i] - times[i]) for i in range(5)) < 1e-9, B[0]
    return "解析积分吻合（误差 < 1e-9）"


def t_additive_exact():
    """加性模型给定 (a,k,r) 时对 c 线性，应精确还原。"""
    partner = [math.log(1 + 200 * math.exp(0.6 * t)) for t in TIMES]
    base = (0.8, 8.0, 1.2)
    lg = logistic_curve(*base, 1.0, TIMES)
    B = additive_basis(TIMES, partner, 3)
    true = [0.010, -0.004, 0.002]
    y = [lg[i] + sum(true[m] * B[m][i] for m in range(3)) for i in range(len(TIMES))]
    c, _, r2 = fit_strain(y, partner, TIMES, base, order=3)
    err = max(abs(c[m] - true[m]) for m in range(3))
    assert err < 1e-8, err
    return "误差 %.1e" % err


def t_model_recovery():
    """乘性模型：3 个已知系数的恢复（正/零/负）。"""
    A, K = 0.6, 20.0
    out = []
    for C in (0.0, 0.02, -0.03):
        def rhs_factory(v, C=C):
            return [v[0] * (A * (1 - v[0] / K) + C * v[1]),
                    v[1] * (A * (1 - v[1] / K))]
        units = _sim_units(2, rhs_factory, R=30)
        ds = Dataset.from_units(units, ["A", "B"], TIMES)
        r = fit_species(ds, 0, max_factors=1, lam=1e-6, min_effect=0.0)
        c = r["terms"].get(("B",), 0.0)
        if C == 0:
            ok = abs(c) < 0.003
        else:
            ok = abs(c - C) / abs(C) < 0.10
        assert ok, "c=%.5f 真值 %.3f" % (c, C)
        out.append("%.4f" % c)
    return "0/±0.02/±0.03 → " + ", ".join(out)


def t_model_triple():
    """三阶项恢复：A、B 联合作用于 C。"""
    C3 = 0.0015

    def rhs_factory(v):
        return [v[0] * (0.6 * (1 - v[0] / 20)),
                v[1] * (0.6 * (1 - v[1] / 20)),
                v[2] * (0.6 * (1 - v[2] / 20) + C3 * v[0] * v[1])]

    units = _sim_units(3, rhs_factory, R=30, spread=2.0)
    ds = Dataset.from_units(units, ["A", "B", "C"], TIMES)
    r = fit_species(ds, 2, max_factors=2, lam=1e-6, min_effect=0.0)
    got = r["terms"].get(("A", "B"), 0.0)
    assert abs(got - C3) / C3 < 0.10, got
    return "%.6f（真 %.6f）" % (got, C3)


def t_model_units():
    """报告的系数必须是原始单位：与另一次独立的一元 OLS 斜率一致。

    设计列是 (v-m)/s，若直接把标准化系数当原始系数报出去，会差 1/s 倍。
    这里用「拿原始特征单独回归」作为独立参照：两者在 lam→0 时必须相等。
    """
    from hoi_toolkit.model import _raw_design
    from hoi_toolkit.linalg import ridge as _ridge

    def rhs_factory(v):
        return [v[0] * (0.6 * (1 - v[0] / 20) + 0.02 * v[1]),
                v[1] * (0.6 * (1 - v[1] / 20))]

    units = _sim_units(2, rhs_factory, R=30)
    ds = Dataset.from_units(units, ["A", "B"], TIMES)
    r = fit_species(ds, 0, max_factors=1, lam=1e-9, min_effect=0.0)
    c = r["terms"].get(("B",), 0.0)

    # 独立参照：用未标准化的特征做一元回归
    X, g, names, unit_of, scales, mids = _raw_design(ds, 0, 1, standardize=False)
    target = [g[i] - r["base"][i] for i in range(len(g))]
    ref = _ridge([[1.0, row[1]] for row in X], target, 1e-9)[1]
    assert abs(c - ref) < 1e-6 * max(1.0, abs(ref)), (c, ref)
    return "报告 %.6f = 独立 OLS %.6f" % (c, ref)


def t_end_to_end():
    """端到端：已知超图 → analyze → 唯一一条边且符号正确。"""
    C3 = 0.0015

    def rhs_factory(v):
        return [v[0] * (0.6 * (1 - v[0] / 20)),
                v[1] * (0.6 * (1 - v[1] / 20)),
                v[2] * (0.6 * (1 - v[2] / 20) + C3 * v[0] * v[1])]

    units = _sim_units(3, rhs_factory, R=40, spread=2.0, noise=0.02)
    ds = Dataset.from_units(units, ["A", "B", "C"], TIMES)
    res = analyze(ds, max_factors=2, lam=1e-6, min_effect=0.05)
    assert res.n_edges == 1, [(e["tail"], e["head"]) for e in res.edges]
    e = res.edges[0]
    assert e["tail"] == ["A", "B"] and e["head"] == "C" and e["sign"] > 0, e
    assert abs(e["coef"] - C3) / C3 < 0.15, e["coef"]
    return "唯一超边 A+B→C，coef %.5f" % e["coef"]


def t_feature_budget():
    """特征预算公式：C(n-1,1)+…+C(n-1,m)。"""
    assert feature_count(6, 1) == 5
    assert feature_count(6, 2) == 5 + 10
    assert feature_count(6, 3) == 5 + 10 + 10
    return "6 物种 → 5 / 15 / 25"


def t_loo_guard():
    """过参数化时 LOO R² 必须返回 None，而不是编一个漂亮数字。"""
    units = _sim_units(6, lambda v: [x * 0.5 for x in v], R=4, spread=1.0)
    ds = Dataset.from_units(units, ["A", "B", "C", "D", "E", "F"], TIMES)
    r = fit_species(ds, 0, max_factors=2, lam=1.0, min_effect=0.0)
    assert r["loo_r2"] is None, r["loo_r2"]
    return "h→1 时返回 None"


def t_permutation_multunit():
    """置换零分布必须保留单元数（早期版本会压成 1 个单元）。"""
    units = _sim_units(2, lambda v: [x * 0.5 for x in v], R=8, spread=1.0)
    ds = Dataset.from_units(units, ["A", "B"], TIMES)
    vals = permutation_null(ds, max_factors=1, n_perm=2, min_effect=0.0)
    assert vals, "置换样本为空"
    assert len(vals) >= 2 * 2, len(vals)
    return "%d 个零分布样本" % len(vals)


def t_null_threshold():
    """纯噪声数据上，置换阈值法不应留下强边。"""
    units = _sim_units(3, lambda v: [x * 0.5 for x in v], R=20, spread=2.0,
                       noise=0.05, seed=11)
    ds = Dataset.from_units(units, ["A", "B", "C"], TIMES)
    vals = permutation_null(ds, max_factors=1, n_perm=6, min_effect=0.0, seed=3)
    thr = quantile(vals, 0.95)
    r = fit_species(ds, 0, max_factors=1, lam=1.0, min_effect=thr)
    assert len(r["terms"]) <= 1, r["terms"]
    return "阈值 %.3f → 留下 %d 条" % (thr, len(r["terms"]))


# ---------------------------------------------------------------- 6. 报告

def t_run_csv():
    """迁移测试：给一个真实 CSV 文件 → run_csv → 出报告，且不谎报可识别。"""
    from hoi_toolkit.pipeline import run_csv

    def rhs_factory(v):
        return [v[0] * (0.6 * (1 - v[0] / 20) + 0.02 * v[1]),
                v[1] * (0.6 * (1 - v[1] / 20)),
                v[2] * (0.6 * (1 - v[2] / 20))]

    units = _sim_units(3, rhs_factory, R=1, spread=0.0, seed=9)
    d = tempfile.mkdtemp()
    path = os.path.join(d, "demo.csv")
    lines = ["strain," + ",".join(str(t) for t in TIMES)]
    for j, sp in enumerate(["A", "B", "C"]):
        lines.append("%s,%s" % (sp, ",".join("%.6g" % v for v in units[0][j])))
    open(path, "w", encoding="utf-8").write("\n".join(lines))

    res = run_csv(path, out_dir=os.path.join(d, "out"))
    assert os.path.exists(os.path.join(d, "out", "demo_report.html"))
    assert res.params["n_units"] == 1
    # 单单元无法把独立增长与相互作用分开，必须如实标注
    from hoi_toolkit.dataset import Dataset
    from hoi_toolkit.model import fit_species
    r = fit_species(Dataset.from_csv(path), 0, max_factors=1, min_effect=0.0)
    assert r["identifiable"] is False, "单单元被误判为可识别"
    return "报告已生成；单单元已标注不可识别"


def t_roundtrip_hypergraph():
    """图复现：4 物种、3 条已知作用 → 恢复的边集必须与真值逐边一致。

    这是「工具能不能画出对的图」的直接检验：答案已知，比的是边集与符号。
    """
    truth = [({"B"}, "A", 0.020), ({"C"}, "A", -0.015), ({"A", "B"}, "C", 0.0020)]
    names = ["A", "B", "C", "D"]
    idx = {s: i for i, s in enumerate(names)}

    def rhs(v):
        d = []
        for j, sp in enumerate(names):
            yj = max(v[j], 1e-9)
            g = 0.6 * (1 - yj / 25.0)
            for tail, head, c in truth:
                if idx[head] == j:
                    pr = 1.0
                    for s in tail:
                        pr *= max(v[idx[s]], 1e-9)
                    g += c * pr
            d.append(yj * g)
        return d

    def sim(init, nsub=20):
        y = list(init)
        out = [list(y)]
        for _ in range(len(TIMES) - 1):
            for _ in range(nsub):
                h = 1 / nsub
                q1 = rhs(y)
                q2 = rhs([y[i] + h / 2 * q1[i] for i in range(4)])
                q3 = rhs([y[i] + h / 2 * q2[i] for i in range(4)])
                q4 = rhs([y[i] + h * q3[i] for i in range(4)])
                y = [max(y[i] + h / 6 * (q1[i] + 2 * q2[i] + 2 * q3[i] + q4[i]),
                         1e-9) for i in range(4)]
            out.append(list(y))
        return [[out[t][j] for t in range(len(TIMES))] for j in range(4)]

    rnd = random.Random(7)
    units = [sim([math.exp(rnd.uniform(-2, 2)) + 0.5 for _ in range(4)])
             for _ in range(40)]
    ds = Dataset.from_units(units, names, TIMES)
    res = analyze(ds, max_factors=2, lam=1e-6, min_effect=0.05)

    got = {(frozenset(e["tail"]), e["head"]) for e in res.edges}
    want = {(frozenset(t), h) for t, h, _ in truth}
    assert got == want, "恢复 %s != 真值 %s" % (got, want)
    cmap = {(frozenset(e["tail"]), e["head"]): e["coef"] for e in res.edges}
    for t, h, c in truth:
        est = cmap[(frozenset(t), h)]
        assert abs(est - c) / abs(c) < 0.10, (t, h, est, c)
    return "3/3 精确命中，系数误差 <10%"


def t_report():
    """报告必须自包含、无残留占位符、表格数与网络数一致。"""
    from hoi_toolkit.report import render

    units = _sim_units(3, lambda v: [x * 0.5 for x in v], R=6, spread=1.0)
    ds = Dataset.from_units(units, ["A", "B", "C"], TIMES)
    res = analyze(ds, max_factors=1, lam=1.0, min_effect=0.05)
    html = render(res)
    assert "<html" in html and "</html>" in html
    assert "__" not in html, "存在未替换的占位符"
    assert html.count("<table") == html.count("</table>")
    assert html.count("<svg") == html.count("</svg>")
    return "%d KB，%d 表" % (len(html.encode()) // 1024, html.count("<table"))


# ---------------------------------------------------------------- 主流程

def main():
    fast = "--fast" in sys.argv
    print("=" * 66)
    print("hoi_toolkit 正确性测试")
    print("=" * 66)

    print("\n[1] 线性代数")
    for n, f in [("高斯消元解已知方程", t_solve),
                 ("岭回归满足正规方程", t_ridge_normal_eq),
                 ("秩-零化度定理", t_rank_nullity)]:
        check(n, f)

    print("\n[2] 树与边界算子")
    for n, f in [("删叶规则", t_drop_leaf),
                 ("∂²=0（1–4 叶穷举）", t_boundary_square_zero)]:
        check(n, f)

    print("\n[3] 复形与同调")
    for n, f in [("论文三条边 β₂=1", t_paper_triangle),
                 ("Betti 非负（随机滤流）", t_betti_nonnegative),
                 ("满滤流 = 直接计算", t_betti_full_complex),
                 ("6 个标准空间", t_simplicial_spaces)]:
        check(n, f)

    print("\n[4] 数据集")
    for n, f in [("CSV 往返", t_dataset_csv),
                 ("预处理不变量", t_dataset_transform),
                 ("多单元结构", t_dataset_multunit),
                 ("长表读取（多单元）", t_dataset_long),
                 ("长表物种一致性保护", t_dataset_long_guard),
                 ("非法输入报错", t_dataset_errors)]:
        check(n, f)

    print("\n[5] 估计器")
    for n, f in [("加性基底 vs 解析积分", t_additive_basis),
                 ("加性系数精确还原", t_additive_exact),
                 ("乘性系数恢复（正/零/负）", t_model_recovery),
                 ("三阶项恢复", t_model_triple),
                 ("系数单位换算", t_model_units),
                 ("特征预算公式", t_feature_budget),
                 ("过参数化 LOO 保护", t_loo_guard)]:
        check(n, f)

    if not fast:
        print("\n[6] 统计与端到端")
        for n, f in [("端到端超图恢复", t_end_to_end),
                     ("图复现：已知超图逐边一致", t_roundtrip_hypergraph),
                     ("置换保留多单元", t_permutation_multunit),
                     ("零模型阈值", t_null_threshold),
                     ("CSV 迁移入口", t_run_csv),
                     ("报告渲染", t_report)]:
            check(n, f)

    print("\n" + "=" * 66)
    print("通过 %d 项，失败 %d 项" % (len(PASS), len(FAIL)))
    if FAIL:
        for n, e in FAIL:
            print("  ✗ %s: %s" % (n, e))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
