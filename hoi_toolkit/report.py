# -*- coding: utf-8 -*-
"""把 pipeline.Result 渲染成自包含的 HTML 报告。"""
from __future__ import annotations

from html import escape

DIM_NAME = {1: "β₁ 连通", 2: "β₂ 二元环", 3: "β₃ 三元环", 4: "β₄ 四元环", 5: "β₅ 五元环"}
COLORS = {1: "#2f6f5e", 2: "#c2703a", 3: "#5b4b8a", 4: "#a8324a", 5: "#2a6a9a"}
TITLES = {"pos": "正作用", "neg": "负作用", "mixed": "混合"}


def _panel(net, width=330, height=None):
    dims = sorted(net.betti.keys()) or [1]
    height = height or 30 + 46 * len(dims) + 16
    bars = {}
    for b in net.barcodes:
        bars.setdefault(b["degree"], []).extend(
            [(b["birth"], b["death"])] * b["multiplicity"])

    vals = [v for b in net.barcodes for v in (b["birth"], b["death"]) if v is not None]
    lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
    left, right, top, row_h = 46, width - 14, 28, 46

    def X(v):
        return left if hi <= lo else left + (v - lo) / (hi - lo) * (right - left)

    s = ['<svg viewBox="0 0 %d %d" width="100%%" role="img">' % (width, height)]
    s.append('<text x="%d" y="17" font-size="13" font-weight="700" fill="currentColor">%s</text>'
             % (left, TITLES.get(net.name, net.name)))
    for i, d in enumerate(dims):
        y0 = top + i * row_h
        s.append('<text x="6" y="%d" font-size="11" fill="currentColor" opacity="0.65">%s</text>'
                 % (y0 + 4, DIM_NAME.get(d, "β%d" % d)))
        s.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="currentColor" stroke-opacity="0.12"/>'
                 % (left, y0 + 12, right, y0 + 12))
        rows = sorted(bars.get(d, []), key=lambda x: (x[0], 1e9 if x[1] is None else x[1]))
        for k, (b, e) in enumerate(rows[:5]):
            y = y0 + 9 + k * 7
            x1, x2 = X(b), (X(e) if e is not None else right)
            c = COLORS.get(d, "#555")
            s.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="2.6"/>'
                     % (x1, y, x2, y, c))
            s.append('<circle cx="%.1f" cy="%.1f" r="2.2" fill="%s"/>' % (x1, y, c))
            if e is None:
                s.append('<path d="M%.1f %.1f l6 2.6 -6 2.6 Z" fill="%s"/>' % (x2 - 5, y - 2.6, c))
        s.append('<text x="%d" y="%d" font-size="10" fill="currentColor" opacity="0.5">%d 根</text>'
                 % (right - 26, y0 + 4, len(rows)))
    s.append('<text x="%d" y="%d" font-size="9" fill="currentColor" opacity="0.45">'
             '滤流值小 → 强作用先进入</text>' % (left, height - 6))
    s.append("</svg>")
    return "\n".join(s)


def render(res):
    dims = sorted({d for n in res.networks.values() for d in n.betti})
    head = "".join("<th>β%d</th>" % d for d in dims)
    rows = []
    for mode in ("pos", "neg", "mixed"):
        n = res.networks.get(mode)
        if not n:
            continue
        cells = "".join("<td>%d</td>" % n.betti.get(d, 0) for d in dims)
        rows.append("<tr><td>%s</td><td>%d</td><td>%s</td>%s</tr>"
                    % (TITLES[mode], n.n_trees,
                       " / ".join(str(v) for _, v in sorted(n.by_order.items())), cells))

    panels = "".join('<div class="panel">%s</div>' % _panel(res.networks[m])
                     for m in ("pos", "neg", "mixed") if m in res.networks)

    def _fmt(v):
        if not isinstance(v, dict):
            return "%.3f" % v
        loo = v.get("loo_r2")
        return "%.3f" % v["r2"] + "</td><td>" + (
            "—（过参数化，无法泛化）" if loo is None else "%.3f" % loo)

    fit_rows = "".join(
        "<tr><td>%s</td><td>%s</td></tr>" % (k, _fmt(v)) for k, v in res.fit.items())

    edge_rows = "".join(
        "<tr><td>%s</td><td>%s</td><td>%d</td><td>%+.4f</td></tr>"
        % ("+".join(escape(x) for x in e["tail"]), escape(e["head"]),
           e["order"], e["coef"])
        for e in res.edges[:20])

    return """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>HOI 超网络与同调报告 · {name}</title>
<style>
:root{{--ink:#1a1f1c;--muted:#6b7570;--line:#d9e0dc;--bg:#f7f9f8;--card:#fff}}
@media (prefers-color-scheme:dark){{:root{{--ink:#e6ece9;--muted:#9aa5a0;--line:#333b37;--bg:#141816;--card:#1b211e}}}}
*{{box-sizing:border-box}}
body{{margin:0;padding:28px 20px 48px;background:var(--bg);color:var(--ink);
 font:15px/1.8 "Noto Serif SC","Songti SC",serif}}
.wrap{{max-width:1080px;margin:0 auto}}
h1{{font-size:24px;margin:0 0 6px}}
.sub{{color:var(--muted);font-size:13px;margin-bottom:20px}}
h2{{font-size:17px;margin:28px 0 10px;padding-left:10px;border-left:3px solid #2f6f5e}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}}
.panel{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}}
table{{width:100%;border-collapse:collapse;font-size:13.5px;margin:10px 0}}
th,td{{padding:6px 9px;border-bottom:1px solid var(--line);text-align:center}}
th{{color:var(--muted);font-size:12.5px}}
td:first-child,th:first-child{{text-align:left}}
code{{background:rgba(47,111,94,.1);padding:1px 5px;border-radius:4px;font-size:13px}}
</style></head><body><div class="wrap">
<h1>HOI 超网络与同调报告</h1>
<div class="sub">数据集 <code>{name}</code> · {nsp} 物种 × {nt} 时间点 ·
超边 {ne} 条 · 岭回归 λ={lam} · 因子上限 {mf}</div>

<h2>三套网络的持久条码</h2>
<div class="grid">{panels}</div>

<h2>同调类数量</h2>
<table><thead><tr><th>网络</th><th>生成元</th><th>各阶数量</th>{head}</tr></thead>
<tbody>{rows}</tbody></table>

<h2>各物种的回归拟合优度</h2>
<table><thead><tr><th>物种</th><th>R²（样本内）</th><th>R²（留一交叉验证）</th></tr></thead><tbody>{fit}</tbody></table>

<h2>最强的 20 条超边</h2>
<table><thead><tr><th>伙伴</th><th>焦点</th><th>阶</th><th>系数</th></tr></thead>
<tbody>{edges}</tbody></table>
</div></body></html>""".format(
        name=escape(res.dataset), nsp=len(res.labels), nt=len(res.times),
        ne=res.n_edges, lam=res.params["lam"], mf=res.params["max_factors"],
        panels=panels, head=head, rows="".join(rows),
        fit=fit_rows, edges=edge_rows)
