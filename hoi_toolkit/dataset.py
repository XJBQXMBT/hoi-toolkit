# -*- coding: utf-8 -*-
"""数据集抽象：任何「物种 × 时间」的丰度矩阵都能进来。

约定：
    labels  —— 物种名，长度 n
    matrix  —— n 行 × T 列，每行是一个物种的时间序列
    times   —— 长度 T 的时间点（默认 0..T-1）

支持三种来源：CSV 文件、内存矩阵、pandas DataFrame（若有）。
"""
from __future__ import annotations

import csv
import io
import math
import os


class Dataset:
    def __init__(self, labels, matrix, times=None, name="dataset", units=None):
        if units is not None:
            mats = [[[float(v) for v in row] for row in u] for u in units]
            matrix = mats[0]
        else:
            matrix = [[float(v) for v in row] for row in matrix]
            mats = [matrix]
        if not matrix or not matrix[0]:
            raise ValueError("矩阵为空")
        if len(labels) != len(matrix):
            raise ValueError("labels 与矩阵行数不一致")
        T = len(matrix[0])
        for u in mats:
            if len(u) != len(labels):
                raise ValueError("每个单元的行数必须与 labels 一致")
            if any(len(r) != T for r in u):
                raise ValueError("各行长度不一致")
        if times is None:
            times = list(range(T))
        if len(times) != T:
            raise ValueError("times 长度与列数不一致")

        self.labels = [str(x) for x in labels]
        self.units = mats                 # 多个重复单元时 >1
        self.matrix = matrix              # 第一单元，向后兼容
        self.times = list(times)
        self.name = name

    # ---------------------------------------------------------- 构造

    @classmethod
    def from_csv(cls, path, times=None, name=None):
        """读 CSV：第一列是物种名，其余列是各时间点。

        支持首行为时间标签（会被读取），也支持无表头。
        自动处理 UTF-8 BOM 与 GBK。
        """
        raw = open(path, "rb").read()
        for enc in ("utf-8-sig", "utf-8", "gbk"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError("无法解码文件：%s" % path)

        rows = [r for r in csv.reader(io.StringIO(text)) if r and any(x.strip() for x in r)]
        header_times = None
        first = rows[0]
        has_header = _looks_like_header(first)
        if has_header:
            header_times = rows[0][1:]
            rows = rows[1:]

        labels, matrix = [], []
        for r in rows:
            labels.append(r[0].strip())
            matrix.append([float(x) for x in r[1:]])

        if times is None and header_times:
            try:
                times = [float(x) for x in header_times if x.strip() != ""]
            except ValueError:
                times = None
        return cls(labels, matrix, times, name=name or os.path.basename(path))

    @classmethod
    def from_csv_long(cls, path, unit_col="unit", species_col="species",
                      time_col="time", value_col="value", name=None,
                      require_same_species=True):
        """读长表（tidy）：每行一个观测，列为 单元 / 物种 / 时间 / 数值。

        这是多菌株数据最自然的存法（100 株 × 3 物种 × 15 时间点 = 4500 行），
        也是 `Dataset.from_units()` 的文件版本。

        `require_same_species=True`（默认）会检查各单元的物种集合是否一致。
        不一致时直接报错，而不是缺的补 0——补 0 会把「这个物种不在该单元里」
        伪装成「它的丰度为 0」，模型随即失真（实测：8 个各含 6 物种的群落
        被拼成 24 维，拟合全部作废）。确实需要补 0 时显式传 False。
        """
        raw = open(path, "rb").read()
        for enc in ("utf-8-sig", "utf-8", "gbk"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError("无法解码文件：%s" % path)

        rows = [r for r in csv.reader(io.StringIO(text))
                if r and any(x.strip() for x in r)]
        head = [h.strip().lower() for h in rows[0]]
        idx = {}
        for want, default in ((unit_col, "unit"), (species_col, "species"),
                              (time_col, "time"), (value_col, "value")):
            for cand in (want, default):
                if cand.lower() in head:
                    idx[want] = head.index(cand.lower())
                    break
            else:
                raise ValueError("长表缺少列：%s（现有列：%s）"
                                 % (want, ", ".join(head)))

        cells = {}
        times = set()
        species_order = []
        unit_order = []
        for r in rows[1:]:
            u = r[idx[unit_col]].strip()
            s = r[idx[species_col]].strip()
            t = float(r[idx[time_col]])
            v = float(r[idx[value_col]])
            if u not in cells:
                cells[u] = {}
                unit_order.append(u)
            if s not in species_order:
                species_order.append(s)
            cells[u].setdefault(s, {})[t] = v
            times.add(t)

        times = sorted(times)

        if require_same_species:
            sets = {u: set(cells[u]) for u in unit_order}
            union = set().union(*sets.values())
            bad = {u: len(s) for u, s in sets.items() if s != union}
            if bad:
                raise ValueError(
                    "各单元的物种集合不一致，不能直接拼成一个数据集。\n"
                    "  并集 %d 个物种；不符合并集的单元：%s\n"
                    "  缺失会被补 0，等于把「该物种不在这个单元里」当成「丰度为 0」。\n"
                    "  解决：对每个单元单独分析（Dataset.from_units([mat]) 逐个跑），\n"
                    "  或确认确实要补 0 时传 require_same_species=False。"
                    % (len(union), ", ".join("%s(%d)" % (u, n)
                                            for u, n in list(bad.items())[:5])))

        units = []
        for u in unit_order:
            mat = []
            for s in species_order:
                series = cells[u].get(s, {})
                mat.append([series.get(t, 0.0) for t in times])
            units.append(mat)
        return cls(species_order, units[0], times, name=name or os.path.basename(path),
                   units=units)

    @classmethod
    def from_units(cls, units, labels, times=None, name="units"):
        """多个重复单元：每个单元是一个 物种 × 时间 矩阵。

        100 株菌就是 100 个单元——跨单元的初始条件差异正是可识别性的来源。
        """
        return cls(labels, units[0], times, name=name, units=units)

    @classmethod
    def from_matrix(cls, matrix, labels=None, times=None, name="dataset"):
        n = len(matrix)
        labels = labels or ["S%d" % (i + 1) for i in range(n)]
        return cls(labels, matrix, times, name=name)

    # ---------------------------------------------------------- 预处理

    def transformed(self, log=True, baseline=True, shift=True):
        """作者 Data processing.R 的三步：log(v+1) → 减首点 → 平移到非负。

        多单元时，平移量取**所有单元的全局最小值**，保证尺度一致。
        """
        def one(mat):
            mat = [list(r) for r in mat]
            if log:
                mat = [[math.log(v + 1.0) for v in r] for r in mat]
            if baseline:
                mat = [[x - r[0] for x in r] for r in mat]
            return mat

        mats = [one(u) for u in self.units]
        if shift:
            mn = min(min(r) for u in mats for r in u)
            mats = [[[x - mn for x in r] for r in u] for u in mats]
        return Dataset(self.labels, mats[0], self.times, name=self.name, units=mats)

    def range_of(self):
        return [(min(r), max(r)) for r in self.matrix]

    def __len__(self):
        return len(self.labels)

    @property
    def n_units(self):
        return len(self.units)

    def __repr__(self):
        return "<Dataset %s: %d 物种 × %d 时间点 × %d 单元>" % (
            self.name, len(self.labels), len(self.times), len(self.units))


def _is_number(x):
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


# 常见的「时间列」表头名。表头首格写成这些词时，说明整行是表头。
_TIME_WORDS = {
    "time", "t", "hour", "hours", "h", "day", "days", "d", "min", "minute",
    "时间", "小时", "天", "时刻", "培养时间",
}


def _looks_like_header(row):
    """判断第一行是表头还是数据。

    判据（任一成立即视为表头）：
    1. 首格为空——最常见的写法 `,0,1,2`；
    2. 首行除首格外有非数值（如 `time,0h,1h`）；
    3. 首格是常见时间列名（time / 时间 / hour …）。

    只靠「第二格不是数字」不够：`time,0,1,2` 里 0 是数字，
    会把表头当数据读，物种名变成 "time"（已由测试捕获）。
    """
    if len(row) < 2:
        return False
    if row[0].strip() == "":
        return True
    if any(not _is_number(x) for x in row[1:] if x.strip() != ""):
        return True
    return row[0].strip().lower() in _TIME_WORDS
