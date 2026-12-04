# -*- coding: utf-8 -*-
"""
六菌焦点物种的 miODE 拟合（Legendre Q + RK4 + MVN 似然）。

每个焦点物种：
  dy/dt = a y (1-(y/k)^r) + y * Σ_i Q_i(v_i)
  协变量 = 其余 5 个物种 + 10 个两两和 = 15 个，每个 3 个 Legendre 系数。
  参数 = 3 + 45 = 48。
拟合方式：分组坐标下降（每次只调一个 Q 的 3 个系数）。
"""
import math
from itertools import combinations
from .core import (TIMES, legendre, map_v, sad1, mvn_nll, rk4_scalar, interp,
                   nelder_mead)
from .six import load_six, SIX_TIMES

class SixFocal:
    def __init__(self, labels, mat, focal, order=3, nsub=4, rho=0.6, sigma=0.8):
        self.labels = labels
        self.mat = mat
        self.focal = focal
        self.j = labels.index(focal)
        self.order = order
        self.nsub = nsub
        self.S = sad1(SIX_TIMES, rho, sigma)
        self.others = [k for k in range(len(labels)) if k != self.j]
        self.pairs = list(combinations(self.others, 2))
        self.cov = [mat[k] for k in self.others] + \
                   [[mat[a][t] + mat[b][t] for t in range(11)] for a, b in self.pairs]
        self.ranges = [(min(c), max(c)) for c in self.cov]
        self.n_group = len(self.cov)
        self.ymax = max(mat[self.j])

    def predict(self, theta):
        # 生理边界：内禀增长率、环境容纳量、曲线陡度都不允许跑到病态区
        a = max(min(theta[0], 3.0), -3.0)
        k = max(min(abs(theta[1]), self.ymax * 50.0), self.ymax * 0.05)
        r = max(min(abs(theta[2]), 6.0), 0.1)
        coefs = [theta[3 + g*3: 3 + (g+1)*3] for g in range(self.n_group)]
        y = self.mat[self.j]
        cov = self.cov
        rng = self.ranges

        def rhs(t, yy):
            yy = max(min(yy, 4.0 * self.ymax), 0.0)   # 状态限幅，防止积分爆掉
            yj = max(yy, 1e-9)
            ratio = min(yj / k, 1e6) if k > 0 else 1e6
            try:
                powered = ratio ** r
            except OverflowError:
                powered = 1e30
            base = a * yj * (1 - min(powered, 1e30))
            dep = 0.0
            for g in range(self.n_group):
                v = map_v(interp(SIX_TIMES, cov[g], t), rng[g][0], rng[g][1])
                P = legendre(v, self.order)
                dep += sum(coefs[g][m] * P[m] for m in range(self.order))
            dep = max(min(dep, 4.0), -4.0)
            # 导数限幅：防止乘性反馈把积分推爆
            d = base + yj * dep
            cap = 40.0 * self.ymax
            return max(min(d, cap), -cap)

        return rk4_scalar(rhs, y[0], SIX_TIMES, self.nsub)

    def nll(self, theta):
        pred = self.predict(theta)
        resid = [self.mat[self.j][t] - pred[t] for t in range(11)]
        return mvn_nll(resid, self.S)

    def _reg(self, theta, lam):
        """带 L2 的负对数似然：只惩罚依赖项系数，不惩罚 a/k/r。"""
        return self.nll(theta) + lam * sum(c * c for c in theta[3:])

    def r2(self, theta):
        pred = self.predict(theta)
        y = self.mat[self.j]
        mean = sum(y) / len(y)
        ss_res = sum((y[t] - pred[t]) ** 2 for t in range(11))
        ss_tot = sum((y[t] - mean) ** 2 for t in range(11))
        return 1 - ss_res / ss_tot if ss_tot else 0.0

    def rmse(self, theta):
        """对数尺度上的均方根误差，比 R² 更适合近常数序列。"""
        pred = [max(min(x, 1e3), -1e3) for x in self.predict(theta)]
        y = self.mat[self.j]
        return math.sqrt(sum((y[t] - pred[t]) ** 2 for t in range(11)) / 11)

    def fit_quality(self, theta):
        """R² 与 RMSE 一起报告，避免近常数序列被 R² 误导。"""
        y = self.mat[self.j]
        spread = max(y) - min(y)
        return {"r2": self.r2(theta), "rmse": self.rmse(theta), "spread": spread}

    def init_coefs(self, lam=2.0):
        """用观测的比增长率做岭回归，给依赖项一个合理初值。

        (y_{t+1}-y_t)/dt/y_t ≈ a + Σ_g Q_g(v_g)
        比全零起步好得多——六菌里 S2、S6 是崩塌型曲线，零初值几乎没梯度。
        """
        from .six import _solve
        y = self.mat[self.j]
        X, Y = [], []
        for t in range(len(SIX_TIMES) - 1):
            dt = SIX_TIMES[t + 1] - SIX_TIMES[t]
            g = (y[t + 1] - y[t]) / dt / max(y[t], 1e-6)
            row = []
            for gi in range(self.n_group):
                v = map_v(self.cov[gi][t], self.ranges[gi][0], self.ranges[gi][1])
                row.extend(legendre(v, self.order))
            X.append(row)
            Y.append(g)

        n = self.n_group * self.order
        XtX = [[sum(X[r][i] * X[r][j] for r in range(len(X))) + (lam if i == j else 0.0)
                for j in range(n)] for i in range(n)]
        Xty = [[sum(X[r][i] * Y[r] for r in range(len(X)))] for i in range(n)]
        # 解 XtX · c = Xty
        M = [XtX[i] + Xty[i] for i in range(n)]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(M[r][col]))
            M[col], M[piv] = M[piv], M[col]
            if abs(M[col][col]) < 1e-12:
                continue
            for r in range(n):
                if r != col and abs(M[r][col]) > 1e-15:
                    f = M[r][col] / M[col][col]
                    for c in range(col, n + 1):
                        M[r][c] -= f * M[col][c]
        c = [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]
        # 截断极端值，避免一开始就发散
        return [max(min(x, 3.0), -3.0) for x in c]

    def fit_independent(self, max_iter=260):
        """只拟合 a、k、r（依赖项全零），多起点避免落到平坡。"""
        y = self.mat[self.j]
        ymax = max(y)
        span = max(ymax - min(y), 1e-3)

        def f(p):
            return self.nll([p[0], p[1], p[2]] + [0.0] * (self.n_group * 3))

        best = None
        for a0 in (-1.2, 0.0, 0.9):
            for k0 in (0.5 * ymax, 0.95 * ymax, ymax + 1.5 * span):
                p, v = nelder_mead(f, [a0, k0, 1.0], [0.3, max(k0 * 0.3, span), 0.5],
                                   max_iter // 2)
                if best is None or v < best[1]:
                    best = (list(p), v)
        return best

    def _ridge(self, X, Y, lam):
        """岭回归：解 (XᵀX + λI)c = XᵀY。"""
        n = len(X[0])
        XtX = [[sum(X[r][i] * X[r][j] for r in range(len(X))) + (lam if i == j else 0.0)
                for j in range(n)] for i in range(n)]
        Xty = [sum(X[r][i] * Y[r] for r in range(len(X))) for i in range(n)]
        M = [XtX[i] + [Xty[i]] for i in range(n)]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(M[r][col]))
            M[col], M[piv] = M[piv], M[col]
            if abs(M[col][col]) < 1e-12:
                continue
            for r in range(n):
                if r != col and abs(M[r][col]) > 1e-15:
                    f = M[r][col] / M[col][col]
                    for c in range(col, n + 1):
                        M[r][c] -= f * M[col][c]
        return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]

    def fit_linear(self, lam=5.0):
        """两步法：独立项用非线性格点搜索，依赖项用线性回归。

        做法是把观测的比增长率拆成两部分：
            g_t = (y_{t+1}-y_t)/dt/y_t ≈ a(1-(y_t/k)^r) + Σ_g Q_g(v_g)
        「独立部分」固定后，「依赖部分」对 45 个基函数是线性的，
        一次岭回归就能解出，不必在 ODE 里反复试。
        """
        p, _ = self.fit_independent()
        a, k, r = p
        y = self.mat[self.j]
        X, Y = [], []
        for t in range(len(SIX_TIMES) - 1):
            dt = SIX_TIMES[t + 1] - SIX_TIMES[t]
            g = (y[t + 1] - y[t]) / dt / max(y[t], 1e-6)
            ratio = min(max(y[t], 1e-9) / max(k, 1e-6), 1e6)
            try:
                base = a * (1 - min(ratio ** r, 1e30))
            except OverflowError:
                base = a * (1 - 1e30)
            row = []
            for gi in range(self.n_group):
                v = map_v(self.cov[gi][t], self.ranges[gi][0], self.ranges[gi][1])
                row.extend(legendre(v, self.order))
            X.append(row)
            Y.append(g - base)
        c = self._ridge(X, Y, lam)
        theta = [a, k, r] + [max(min(x, 4.0), -4.0) for x in c]
        return theta

    def fit(self, rounds=1, max_iter=70, lam=5.0, refine_independent=True, polish=False):
        """默认走两步法；polish=True 时再用 ODE 似然微调 a、k、r。"""
        theta = self.fit_linear(lam=lam)
        if not polish:
            return theta, self.nll(theta)

        y = self.mat[self.j]
        span = max(max(y) - min(y), 1e-3)
        best = self.nll(theta)

        def g3(p):
            th = list(theta)
            th[0], th[1], th[2] = p
            return self.nll(th)

        p, v = nelder_mead(g3, theta[:3], [0.1, span * 0.2, 0.2], max_iter)
        if v < best:
            theta[:3] = list(p)
            best = v
        return theta, best

    def q_summary(self, theta, grid=15):
        out = []
        names = [self.labels[k] for k in self.others] + \
                ["%s+%s" % (self.labels[a], self.labels[b]) for a, b in self.pairs]
        for g in range(self.n_group):
            coefs = theta[3 + g*3: 3 + (g+1)*3]
            lo, hi = self.ranges[g]
            vals = []
            for i in range(grid):
                x = lo + (hi - lo) * i / (grid - 1)
                v = map_v(x, lo, hi)
                P = legendre(v, self.order)
                vals.append(sum(coefs[m] * P[m] for m in range(self.order)))
            mean = sum(vals) / len(vals)
            out.append((names[g], mean, min(vals), max(vals),
                        sum(abs(x) for x in vals)/len(vals)))
        return out
