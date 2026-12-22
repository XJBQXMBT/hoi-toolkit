# -*- coding: utf-8 -*-
"""核心：数据、数值、三物种耦合模型、拟合。零第三方依赖。"""
import csv, io, math, os, random
from dataclasses import dataclass

# 三菌（E/P/S）12 张表的示例数据目录。默认留空：请用环境变量 HOI_TRIAD_DATA
# 指向你自己的数据目录，或改用 Dataset.from_csv() 载入任意格式的数据。
BASE = os.environ.get("HOI_TRIAD_DATA", "")
FILES = ["01_单培养_大肠杆菌E.csv","02_单培养_铜绿假单胞菌P.csv","03_单培养_金黄色葡萄球菌S.csv",
         "04_两两EP_测大肠杆菌E.csv","05_两两EP_测铜绿假单胞菌P.csv",
         "06_两两ES_测大肠杆菌E.csv","07_两两ES_测金黄色葡萄球菌S.csv",
         "08_两两SP_测铜绿假单胞菌P.csv","09_两两SP_测金黄色葡萄球菌S.csv",
         "10_三三ESP_测大肠杆菌E.csv","11_三三ESP_测铜绿假单胞菌P.csv","12_三三ESP_测金黄色葡萄球菌S.csv"]
LABELS = ["mo_E","mo_P","mo_S","EP_E","EP_P","ES_E","ES_S","SP_P","SP_S","ESP_E","ESP_P","ESP_S"]
TIMES = [0.5,1,1.5,2,4,6,8,10,12,16,20,24,30,36]
SPECIES = ["E", "P", "S"]

# ---------------------------------------------------------------- 数据

def load_matrix():
    """12 张表 × 第 i 行 -> 12×14 矩阵（log + 基线平移，与作者代码一致）。"""
    if not BASE or not os.path.isdir(BASE):
        raise FileNotFoundError(
            "未设置三菌示例数据目录。请设置环境变量 HOI_TRIAD_DATA 指向含 %s 的目录，"
            "或改用 hoi_toolkit.Dataset.from_csv() 载入你自己的数据。" % FILES[0])
    raw = []
    for fn in FILES:
        rows = list(csv.reader(io.StringIO(open(os.path.join(BASE, fn), "rb").read().decode("utf-8-sig"))))
        raw.append([[float(v) for v in r[2:16]] for r in rows[1:] if r and r[0].strip()])
    out = []
    for k in range(100):
        logs = [[math.log(v) for v in raw[t][k]] for t in range(12)]
        base = [[x - row[0] for x in row] for row in logs]
        shift = abs(min(min(r) for r in base))
        out.append([[x + shift for x in r] for r in base])
    return out   # out[strain][table][time]

def triad_data(mats, strain):
    """返回一个 triad 的三条曲线 {E,P,S}（三菌表）。"""
    return {"E": mats[strain][9], "P": mats[strain][10], "S": mats[strain][11]}

def species_ranges(mats):
    """用全部 100 组估计 v 的映射范围，保证不同 triad 的系数可比。"""
    R = {}
    for sp, idx in [("E", 9), ("P", 10), ("S", 11)]:
        vals = [v for m in mats for v in m[idx]]
        R[sp] = (min(vals), max(vals))
    for a, b, name in [("P", "S", "PS"), ("E", "S", "ES"), ("E", "P", "EP")]:
        ia, ib = {"E": 9, "P": 10, "S": 11}[a], {"E": 9, "P": 10, "S": 11}[b]
        vals = [m[ia][t] + m[ib][t] for m in mats for t in range(14)]
        R[name] = (min(vals), max(vals))
    return R

# ---------------------------------------------------------------- 数值

def legendre(v, order=3):
    P = [1.0, v]
    for n in range(1, order - 1):
        P.append(((2 * n + 1) * v * P[n] - n * P[n - 1]) / (n + 1))
    return P[:order]

def map_v(x, lo, hi):
    return 0.0 if hi <= lo else 2.0 * (x - lo) / (hi - lo) - 1.0

def sad1(times, rho=0.6, sigma=0.8):
    n = len(times)
    S = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            k0, k1 = i + 1, j + 1
            v = sigma ** 2 * rho ** (k1 - k0) * (1 - rho ** (2 * k0)) / (1 - rho ** 2)
            S[i][j] = S[j][i] = v
    return S

def cholesky(A):
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            L[i][j] = math.sqrt(max(A[i][i] - s, 1e-12)) if i == j else (A[i][j] - s) / L[j][j]
    return L

def chol_solve(L, b):
    n = len(L)
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(L[i][k] * y[k] for k in range(i))) / L[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(L[k][i] * x[k] for k in range(i + 1, n))) / L[i][i]
    return x

def mvn_nll(resid, S):
    L = cholesky(S)
    z = chol_solve(L, resid)
    n = len(resid)
    logdet = 2 * sum(math.log(L[i][i]) for i in range(n))
    return 0.5 * (n * math.log(2 * math.pi) + logdet + sum(v * v for v in z))

def interp(times, vals, t):
    if t <= times[0]:
        return vals[0]
    if t >= times[-1]:
        return vals[-1]
    for i in range(len(times) - 1):
        if times[i] <= t <= times[i + 1]:
            w = (t - times[i]) / (times[i + 1] - times[i])
            return vals[i] * (1 - w) + vals[i + 1] * w
    return vals[-1]

def rk4_scalar(f, y0, times, nsub=4):
    ys = [y0]; y = y0
    for i in range(len(times) - 1):
        t0, t1 = times[i], times[i + 1]
        h = (t1 - t0) / nsub
        for s in range(nsub):
            t = t0 + s * h
            k1 = f(t, y)
            k2 = f(t + h / 2, y + h * k1 / 2)
            k3 = f(t + h / 2, y + h * k2 / 2)
            k4 = f(t + h, y + h * k3)
            y += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        ys.append(y)
    return ys

def rk4_system(f, y0, times, nsub=4):
    ys = [list(y0)]
    y = list(y0)
    for i in range(len(times) - 1):
        t0, t1 = times[i], times[i + 1]
        h = (t1 - t0) / nsub
        for s in range(nsub):
            t = t0 + s * h
            k1 = f(t, y)
            k2 = f(t + h / 2, [y[j] + h * k1[j] / 2 for j in range(len(y))])
            k3 = f(t + h / 2, [y[j] + h * k2[j] / 2 for j in range(len(y))])
            k4 = f(t + h, [y[j] + h * k3[j] for j in range(len(y))])
            y = [y[j] + h * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]) / 6 for j in range(len(y))]
        ys.append(list(y))
    return ys

def nelder_mead(f, x0, steps, max_iter=1200, tol=1e-8):
    n = len(x0)
    simplex = [list(x0)]
    for i in range(n):
        p = list(x0); p[i] += steps[i]; simplex.append(p)
    vals = [f(p) for p in simplex]
    for _ in range(max_iter):
        idx = sorted(range(n + 1), key=lambda i: vals[i])
        simplex = [simplex[i] for i in idx]; vals = [vals[i] for i in idx]
        if abs(vals[-1] - vals[0]) < tol * (abs(vals[0]) + tol):
            break
        cen = [sum(simplex[i][j] for i in range(n)) / n for j in range(n)]
        xr = [cen[j] + (cen[j] - simplex[-1][j]) for j in range(n)]
        fr = f(xr)
        if fr < vals[0]:
            xe = [cen[j] + 2 * (cen[j] - simplex[-1][j]) for j in range(n)]
            fe = f(xe)
            simplex[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        else:
            xc = [cen[j] + 0.5 * (simplex[-1][j] - cen[j]) for j in range(n)]
            fc = f(xc)
            if fc < vals[-1]:
                simplex[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    simplex[i] = [(simplex[i][j] + simplex[0][j]) / 2 for j in range(n)]
                    vals[i] = f(simplex[i])
    best = min(range(n + 1), key=lambda i: vals[i])
    return simplex[best], vals[best]

# ---------------------------------------------------------------- 模型

class TriadModel:
    """
    三个物种耦合：
      dy_j/dt = a_j y_j (1-(y_j/k_j)^r_j)
                + y_j [ Q_j1(v_other1) + Q_j2(v_other2) + Q_jH(v_sum) ]
    每个 Q 用 order=3 的 Legendre 展开，3 个系数。
    每个物种 12 个参数：a,k,r + 3×3 系数。总共 36。
    """
    def __init__(self, ranges, order=3, nsub=4, rho=0.6, sigma=0.8):
        self.ranges = ranges
        self.order = order
        self.nsub = nsub
        self.rho, self.sigma = rho, sigma
        self.S = sad1(TIMES, rho, sigma)

    def unpack(self, theta):
        out = []
        for j in range(3):
            p = theta[j * 12:(j + 1) * 12]
            out.append({"a": p[0], "k": p[1], "r": p[2],
                        "c1": p[3:6], "c2": p[6:9], "ch": p[9:12]})
        return out

    def _q(self, coefs, x, lo, hi):
        v = map_v(x, lo, hi)
        P = legendre(v, self.order)
        return sum(coefs[m] * P[m] for m in range(self.order))

    def rhs(self, t, y, theta):
        ps = self.unpack(theta)
        d = []
        for j in range(3):
            a = max(min(ps[j]["a"], 20.0), -20.0)
            k = max(abs(ps[j]["k"]), 1e-3)
            r = max(min(ps[j]["r"], 10.0), 0.05)
            yj = min(max(y[j], 1e-9), 1e6)
            base = a * yj * (1 - (yj / k) ** r)
            o1, o2 = (j + 1) % 3, (j + 2) % 3
            lo1, hi1 = self.ranges[SPECIES[o1]]
            lo2, hi2 = self.ranges[SPECIES[o2]]
            sum_key = "".join(sorted([SPECIES[o1], SPECIES[o2]]))
            loH, hiH = self.ranges[sum_key]
            dep = (self._q(ps[j]["c1"], y[o1], lo1, hi1)
                   + self._q(ps[j]["c2"], y[o2], lo2, hi2)
                   + self._q(ps[j]["ch"], y[o1] + y[o2], loH, hiH))
            d.append(base + y[j] * dep)
        return d

    def simulate(self, theta, y0):
        return rk4_system(lambda t, y: self.rhs(t, y, theta), y0, TIMES, self.nsub)

    def focal_predict(self, p, j, data):
        """只积分焦点物种，邻居曲线用实测值（对应作者 R 代码的做法）。"""
        a = max(min(p[0], 20.0), -20.0)
        k, r = max(abs(p[1]), 1e-3), max(min(p[2], 10.0), 0.05)
        c1, c2, ch = p[3:6], p[6:9], p[9:12]
        o1, o2 = (j + 1) % 3, (j + 2) % 3
        y1, y2 = data[SPECIES[o1]], data[SPECIES[o2]]
        lo1, hi1 = self.ranges[SPECIES[o1]]
        lo2, hi2 = self.ranges[SPECIES[o2]]
        loH, hiH = self.ranges["".join(sorted([SPECIES[o1], SPECIES[o2]]))]

        def rhs(t, y):
            base = 0.0
            if y > 1e-9:
                try:
                    ratio_pow = (y / k) ** r
                except OverflowError:
                    ratio_pow = 1e30
                base = a * y * (1.0 - ratio_pow)
            v1 = interp(TIMES, y1, t)
            v2 = interp(TIMES, y2, t)
            dep = (self._q(c1, v1, lo1, hi1) + self._q(c2, v2, lo2, hi2)
                   + self._q(ch, v1 + v2, loH, hiH))
            return base + y * dep

        return rk4_scalar(rhs, data[SPECIES[j]][0], TIMES, self.nsub)

    def nll(self, theta, data):
        y0 = [data["E"][0], data["P"][0], data["S"][0]]
        try:
            sim = self.simulate(theta, y0)
            total = 0.0
            for j, sp in enumerate(SPECIES):
                resid = [data[sp][i] - sim[i][j] for i in range(14)]
                total += mvn_nll(resid, self.S)
            return total if math.isfinite(total) else 1e12
        except (OverflowError, ValueError, ZeroDivisionError):
            return 1e12

# ---------------------------------------------------------------- 拟合

def init_theta(data):
    """初值：独立项粗估，系数全 0。"""
    theta = []
    for sp in SPECIES:
        y = data[sp]
        theta += [0.5, max(y[-1], 2.0), 1.0] + [0.0] * 9
    return theta

def focal_nll(theta, model, data):
    """三个物种各自（用实测邻居）的 nll 之和。"""
    total = 0.0
    for j, sp in enumerate(SPECIES):
        p = theta[j*12:(j+1)*12]
        sim = model.focal_predict(p, j, data)
        resid = [data[sp][i] - sim[i] for i in range(14)]
        total += mvn_nll(resid, model.S)
    return total

def fit_fast(data, model, max_iter=600, l2=0.5):
    """快模式：逐物种拟合 12 个参数（邻居曲线用实测，加 L2 防爆）。"""
    theta = init_theta(data)
    for j, sp in enumerate(SPECIES):
        p0 = theta[j*12:(j+1)*12]

        def f(p):
            try:
                sim = model.focal_predict(p, j, data)
                resid = [data[sp][i] - sim[i] for i in range(14)]
                if not all(math.isfinite(x) for x in resid):
                    return 1e12
                return mvn_nll(resid, model.S) + l2 * sum(x * x for x in p[3:])
            except (OverflowError, ValueError, ZeroDivisionError):
                return 1e12

        p, _ = nelder_mead(f, p0, [0.08, 0.8, 0.12] + [0.02] * 9, max_iter)
        theta[j*12:(j+1)*12] = list(p)
    return theta, focal_nll(theta, model, data)

def fit_full(data, model, theta0=None, rounds=2, max_iter=400):
    """全模式：耦合积分 + 逐物种交替优化。每个物种只对自己的残差负责。"""
    theta = list(theta0) if theta0 else init_theta(data)
    y0 = [data["E"][0], data["P"][0], data["S"][0]]
    for _ in range(rounds):
        for j in range(3):
            sp = SPECIES[j]

            def f(p):
                th = list(theta)
                th[j*12:(j+1)*12] = list(p)
                sim = model.simulate(th, y0)
                resid = [data[sp][i] - sim[i][j] for i in range(14)]
                return mvn_nll(resid, model.S)

            p, _ = nelder_mead(f, theta[j*12:(j+1)*12],
                               [0.05, 0.5, 0.08] + [0.02] * 9, max_iter)
            theta[j*12:(j+1)*12] = list(p)
    return theta, model.nll(theta, data)
