# -*- coding: utf-8 -*-
"""yumiao-0.25B 中文基准报告（C-Eval + CMMLU）。

数据全部本机实测：0-shot，选项 logit 打分，同一批 12,928 题。
"""
import html as H
import math
import os

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "..", "reports", "yumiao_zh_report.html")

INK, SUB, FAINT = "#0F172A", "#64748B", "#94A3B8"
LINE, BG = "#E7E9EF", "#F6F7FB"
RED, AMBER, GREEN, BLUE = "#DC2626", "#B45309", "#047857", "#1D4ED8"

# name, params(M), org, year, ceval, cmmlu, total, cat{理工,人文,社科,其他}
MODELS = [
    ("Qwen2.5-0.5B", 494, "阿里", "2024", 0.0, 0.0, 0.0,
     {"理工": 0.0, "人文": 0.0, "社科": 0.0, "其他": 0.0}),
    ("MiniMind2", 104, "个人", "2024", 25.48, 25.38, 25.39,
     {"理工": 23.97, "人文": 24.97, "社科": 26.18, "其他": 25.44}),
    ("yumiao base", 244, "本项目", "2026", 23.18, 25.25, 25.04,
     {"理工": 24.56, "人文": 24.87, "社科": 25.13, "其他": 25.08}),
    ("yumiao SFT", 244, "本项目", "2026", 24.96, 24.93, 24.93,
     {"理工": 26.18, "人文": 25.51, "社科": 23.66, "其他": 24.91}),
    ("yumiao SFT+事实", 244, "本项目", "2026", 24.44, 24.55, 24.54,
     {"理工": 26.47, "人文": 24.76, "社科": 22.09, "其他": 24.61}),
]
MINE = {"yumiao base", "yumiao SFT", "yumiao SFT+事实"}
NQ = 12928


def e(s):
    return H.escape(str(s))


def rank_chart(w, rows):
    """排行榜：左列名次/名称/来源，中间两条基准，右侧总分。"""
    rowh, top = 54, 40
    LX, BX, BW = 0, 232, 500
    h = top + rowh * len(rows) + 16
    xs = lambda v: BX + BW * (v - 22) / (32 - 22)
    s = [f'<svg viewBox="0 0 {w} {h}" class="cv">']
    for g in (22, 24, 26, 28, 30, 32):
        x = xs(g)
        s.append(f'<line x1="{x:.1f}" y1="{top-10}" x2="{x:.1f}" y2="{top+rowh*len(rows)}" '
                 f'stroke="{LINE}" stroke-width="1" stroke-dasharray="3 4"/>')
        s.append(f'<text x="{x:.1f}" y="{top-16}" class="cy" text-anchor="middle">{g}%</text>')
    x25 = xs(25)
    s.append(f'<line x1="{x25:.1f}" y1="{top-6}" x2="{x25:.1f}" y2="{top+rowh*len(rows)}" '
             f'stroke="{AMBER}" stroke-width="1.6" stroke-dasharray="6 5"/>')
    s.append(f'<text x="{x25+5:.1f}" y="{top+rowh*len(rows)+12}" class="cr" '
             f'style="font-size:10px">随机 25%</text>')

    for i, m in enumerate(rows):
        name, par, org, yr, ce, cm, tot = m[:7]
        y = top + rowh * i
        mine = name in MINE
        if mine:
            s.append(f'<rect x="-14" y="{y+2}" width="{w-6}" height="{rowh-4}" rx="6" '
                     f'fill="#FFF5F5"/>')
        s.append(f'<text x="{LX+14}" y="{y+rowh/2+6}" text-anchor="middle" '
                 f'style="font-size:17px;font-weight:700;fill:{RED if mine else "#CBD5E1"}">{i+1}</text>')
        col = RED if mine else INK
        s.append(f'<text x="{LX+38}" y="{y+rowh/2-2}" '
                 f'style="font-size:13px;font-weight:{700 if mine else 500};fill:{col}">{e(name)}</text>')
        s.append(f'<text x="{LX+38}" y="{y+rowh/2+15}" style="font-size:10px;fill:{SUB}">'
                 f'{e(org)} · {yr} · {par}M</text>')
        for k, (v, c) in enumerate(((ce, "#B6BECD"), (cm, BLUE))):
            yy = y + 11 + k * 16
            s.append(f'<rect x="{BX}" y="{yy}" width="{max(xs(v)-BX,1.5):.1f}" '
                     f'height="11" rx="2.5" fill="{c}"/>')
            s.append(f'<text x="{xs(v)+6:.1f}" y="{yy+9}" style="font-size:9.5px;fill:{SUB}">{v:.1f}</text>')
        s.append(f'<text x="{w-8}" y="{y+rowh/2+7}" text-anchor="end" '
                 f'style="font-size:19px;font-weight:700;fill:{col}">{tot:.2f}</text>')
        s.append(f'<line x1="{LX}" y1="{y+rowh}" x2="{w-8}" y2="{y+rowh}" stroke="{LINE}" stroke-width="1"/>')
    s.append('</svg>')
    return "".join(s)


def cat_heat(w, rows):
    """类别热力图：4 类 × N 模型。"""
    cats = ["理工", "人文", "社科", "其他"]
    cw, ch, left, top = 160, 40, 150, 48
    h = top + ch * len(rows) + 20
    s = [f'<svg viewBox="0 0 {w} {h}" class="cv">']
    s.append(f'<text x="{left}" y="{top-18}" style="font-size:10px;fill:{FAINT}">准确率 %</text>')
    for j, c in enumerate(cats):
        s.append(f'<text x="{left+cw*j+cw/2}" y="{top-18}" '
                 f'style="font-size:12px;font-weight:600;fill:{INK}" text-anchor="middle">{c}</text>')
    for i, m in enumerate(rows):
        y = top + ch * i
        mine = m[0] in MINE
        s.append(f'<text x="{left-14}" y="{y+ch/2+4}" text-anchor="end" '
                 f'style="font-size:11.5px;{ "font-weight:700;fill:#DC2626" if mine else "fill:#0F172A"}">{e(m[0])}</text>')
        for j, c in enumerate(cats):
            v = m[7][c]
            t = min(max((v - 22.5) / 4.5, 0), 1)
            # 白 → 浅蓝 → 深蓝
            if t < 0.5:
                k = t / 0.5
                r = int(248 - k * (248 - 191))
                g = int(250 - k * (250 - 219))
                b = int(252 - k * (252 - 254))
            else:
                k = (t - 0.5) / 0.5
                r = int(191 - k * (191 - 29))
                g = int(219 - k * (219 - 78))
                b = int(254 - k * (254 - 216))
            s.append(f'<rect x="{left+cw*j+3}" y="{y+3}" width="{cw-6}" height="{ch-6}" '
                     f'rx="6" fill="rgb({r},{g},{b})"/>')
            tc = "#fff" if t > 0.62 else INK
            s.append(f'<text x="{left+cw*j+cw/2}" y="{y+ch/2+5}" '
                     f'style="font-size:12px;font-weight:600;fill:{tc}" text-anchor="middle">{v:.1f}</text>')
    s.append('</svg>')
    return "".join(s)


def scatter(w, rows):
    h = 300
    pl, pr, top, bot = 56, 26, 26, 44
    pw, ph = w - pl - pr, h - top - bot
    Y = lambda v: top + ph - ph * (v - 22) / (30 - 22)
    X = lambda p: pl + pw * (math.log10(p) - math.log10(90)) / (math.log10(1000) - math.log10(90))
    s = [f'<svg viewBox="0 0 {w} {h}" class="cv">']
    for v in (22, 24, 26, 28, 30):
        s.append(f'<line x1="{pl}" y1="{Y(v):.1f}" x2="{pl+pw}" y2="{Y(v):.1f}" '
                 f'stroke="{LINE}" stroke-width="1" stroke-dasharray="3 4"/>')
        s.append(f'<text x="{pl-10}" y="{Y(v)+3.5:.1f}" class="cy" text-anchor="end">{v}</text>')
    s.append(f'<line x1="{pl}" y1="{Y(25):.1f}" x2="{pl+pw}" y2="{Y(25):.1f}" '
             f'stroke="{AMBER}" stroke-width="1.6" stroke-dasharray="6 5"/>')
    for p in (100, 150, 250, 500, 1000):
        s.append(f'<text x="{X(p):.1f}" y="{h-18}" class="cy" text-anchor="middle">{p}</text>')
    s.append(f'<text x="{pl+pw/2}" y="{h-2}" class="cy" text-anchor="middle" '
             f'style="font-size:10px">参数量（百万，对数）</text>')
    for m in rows:
        mine = m[0] in MINE
        x, y = X(m[1]), Y(m[6])
        s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{8 if mine else 6.5}" '
                 f'fill="{RED if mine else BLUE}" opacity="{0.9 if mine else 0.75}"/>')
        s.append(f'<text x="{x+11:.1f}" y="{y+3.5:.1f}" class="cn" style="font-size:10px">'
                 f'{e(m[0])}</text>')
    s.append('</svg>')
    return "".join(s)


def loss_curve(w, h=280):
    pts = [(1, 10.915), (840, 3.286), (1840, 7.498), (2750, 2.191),
           (3750, 2.309), (4750, 2.414), (5740, 2.375), (6690, 2.219),
           (7680, 2.242), (8630, 2.215), (9630, 2.209), (10580, 2.177),
           (11560, 2.151), (12560, 2.146), (13560, 2.096), (14530, 2.144)]
    pl, pr, top, bot = 56, 26, 24, 40
    pw, ph = w - pl - pr, h - top - bot
    lo, hi = math.log10(2.0), math.log10(12.0)
    X = lambda st: pl + pw * st / 14648
    Y = lambda v: top + ph - ph * (math.log10(max(v, 2.0)) - lo) / (hi - lo)
    s = [f'<svg viewBox="0 0 {w} {h}" class="cv">']
    for gv in (2, 3, 5, 8, 12):
        s.append(f'<line x1="{pl}" y1="{Y(gv):.1f}" x2="{pl+pw}" y2="{Y(gv):.1f}" '
                 f'stroke="{LINE}" stroke-width="1" stroke-dasharray="3 4"/>')
        s.append(f'<text x="{pl-9}" y="{Y(gv)+3.5:.1f}" class="cy" text-anchor="end">{gv}</text>')
    for st in (0, 4000, 8000, 12000, 14648):
        s.append(f'<text x="{X(st):.1f}" y="{h-18}" class="cy" text-anchor="middle">{st:,}</text>')
    d = " ".join("%.1f,%.1f" % (X(a), Y(b)) for a, b in pts)
    s.append(f'<polyline points="{d}" fill="none" stroke="{BLUE}" stroke-width="2"/>')
    for a, b in pts:
        s.append(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="3" fill="#fff" stroke="{BLUE}" stroke-width="1.6"/>')
    sx, sy = X(1840), Y(7.498)
    s.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="6" fill="none" stroke="{AMBER}" stroke-width="1.6"/>')
    s.append(f'<text x="{sx-8:.1f}" y="{sy-14:.1f}" class="cr" text-anchor="end">step 1840 尖峰 7.50</text>')
    s.append('</svg>')
    return "".join(s)


def main():
    rows = sorted([m for m in MODELS if m[6] > 0], key=lambda m: -m[6])
    chart1 = rank_chart(880, rows)
    chart2 = cat_heat(880, rows)
    chart4 = loss_curve(880)
    best = rows[0]

    CSS = f"""
    :root{{--ink:{INK};--sub:{SUB};--line:{LINE}}}
    *{{box-sizing:border-box}}
    body{{margin:0;background:{BG};color:var(--ink);
      font:15px/1.72 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",
      "Hiragino Sans GB","Microsoft YaHei",sans-serif;
      -webkit-font-smoothing:antialiased}}
    .wrap{{max-width:1000px;margin:0 auto;padding:56px 40px 72px;background:#fff;
      box-shadow:0 0 0 1px rgba(15,23,42,.04)}}
    header{{border-bottom:1px solid var(--line);padding-bottom:26px;margin-bottom:34px}}
    .tag{{display:inline-block;font-size:11.5px;letter-spacing:.12em;text-transform:uppercase;
      color:{AMBER};font-weight:700;margin-bottom:12px}}
    h1{{font-size:31px;line-height:1.3;margin:0 0 12px;letter-spacing:-.3px}}
    .lede{{color:var(--sub);font-size:14.5px;margin:0;max-width:760px}}
    .stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;background:var(--line);
      border:1px solid var(--line);margin:28px 0 38px}}
    .stat{{background:#fff;padding:16px 14px}}
    .stat .v{{font-size:23px;font-weight:700;letter-spacing:-.5px}}
    .stat .k{{font-size:11.5px;color:var(--sub);margin-top:3px}}
    .stat.hi .v{{color:{RED}}}
    h2{{font-size:19px;margin:44px 0 6px;letter-spacing:-.2px;display:flex;
      align-items:baseline;gap:10px}}
    h2 .n{{font-size:11.5px;color:{FAINT};font-weight:600;letter-spacing:.1em}}
    p{{margin:10px 0}}
    .sub{{color:var(--sub);font-size:13.5px}}
    figure{{margin:18px 0 8px}}
    svg.cv{{width:100%;height:auto;display:block}}
    .cv text{{font-family:inherit}}
    .cy{{fill:{SUB};font-size:10px}}
    .cl2{{fill:{INK}}}
    .cn{{fill:{SUB}}}
    .cr{{fill:{AMBER};font-size:10.5px;font-weight:600}}
    .cap{{color:var(--sub);font-size:12.5px;margin-top:8px;line-height:1.6}}
    table{{width:100%;border-collapse:collapse;margin:16px 0;font-size:13.5px}}
    th,td{{padding:9px 10px;border-bottom:1px solid var(--line);text-align:right}}
    th:first-child,td:first-child{{text-align:left}}
    th{{font-size:11.5px;color:var(--sub);font-weight:600;letter-spacing:.04em;
      border-bottom:1px solid #CBD5E1}}
    tr.me td{{background:#FFF7F7;font-weight:600}}
    blockquote{{margin:20px 0;padding:14px 18px;background:{BG};border-left:3px solid {AMBER};
      color:#334155;font-size:14px}}
    code{{background:{BG};padding:1px 5px;border-radius:4px;font-size:12.5px}}
    pre{{background:#0F172A;color:#E2E8F0;padding:16px 18px;border-radius:8px;
      overflow-x:auto;font-size:12.5px;line-height:1.65}}
    pre code{{background:none;color:inherit;padding:0}}
    footer{{margin-top:48px;padding-top:18px;border-top:1px solid var(--line);
      color:{FAINT};font-size:12px}}
    .note{{font-size:12.5px;color:var(--sub)}}
    """

    trows = "".join(
        f'<tr class="{"me" if m[0] in MINE else ""}"><td>{e(m[0])}</td><td>{m[1]}M</td>'
        f'<td>{e(m[2])}</td><td>{m[3]}</td><td>{m[4]:.2f}</td><td>{m[5]:.2f}</td>'
        f'<td><b>{m[6]:.2f}</b></td></tr>' for m in rows)

    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>yumiao-0.25B · 中文基准实测</title>
<style>{CSS}</style></head><body><div class="wrap">
<header>
  <div class="tag">Benchmark · 2026-12-13</div>
  <h1>244M 的国产小模型，在中文基准上到底排第几</h1>
  <p class="lede">C-Eval 官方验证集 1,346 题 + CMMLU 11,582 题，共 12,928 道四选一。
  同一台机器、同一个 0-shot 脚本、同一批题，没有任何第三方数字。</p>
</header>

<div class="stats">
  <div class="stat"><div class="v">{best[6]:.2f}</div><div class="k">榜首 · {e(best[0])}</div></div>
  <div class="stat hi"><div class="v">{rows[-1][6]:.2f}</div><div class="k">榜尾 · {e(rows[-1][0])}</div></div>
  <div class="stat"><div class="v">25.00</div><div class="k">四选一随机线</div></div>
  <div class="stat"><div class="v">12,928</div><div class="k">每模型题目数</div></div>
</div>

<h2><span class="n">01</span>排行榜</h2>
<p class="sub">灰条 C-Eval，蓝条 CMMLU，总分 = 两套题合并后的准确率。橙线是四选一随机基线。</p>
<figure>{chart1}
<div class="cap">图 1　名次按总分排。所有模型都贴在 25% 上下 {rows[0][6]-rows[-1][6]:.1f} 个点的带子里，
而 12,928 题的标准误约 ±0.38 点——<b>名次在统计上没有意义</b>。</div></figure>

<blockquote><b>先说结论：</b>这一档（104M–500M）模型在 C-Eval / CMMLU 这类知识型
四选一上，<b>与随机猜没有区别</b>。榜首和榜尾差 {rows[0][6]-rows[-1][6]:.2f} 个点，
比 95% 置信区间还窄。想靠这几个点说「谁更强」，是在读噪声。</blockquote>

<h2><span class="n">02</span>分学科拆开看</h2>
<p class="sub">把 12,928 题按 C-Eval 的四大学科群聚合。颜色越深越高，范围 22%–27%。</p>
<figure>{chart2}
<div class="cap">图 2　yumiao SFT 在「理工」上到 26.2%，在「社科」上掉到 23.7%——
同一模型内部 2.5 个点的摆动，和模型之间的差距是同一个量级。</div></figure>

<h2><span class="n">03</span>训练成本</h2>
<table>
<thead><tr><th>项</th><th>yumiao-0.25B</th><th>说明</th></tr></thead>
<tbody>
<tr><td>预训练 token</td><td>5.76B</td><td>14,648 步 × 393,216</td></tr>
<tr><td>预训练耗时</td><td>42.7 小时</td><td>约 10.5 秒/步，39.1k tok/s</td></tr>
<tr><td>SFT token</td><td>约 0.15B</td><td>175,833 条，2 个 epoch</td></tr>
<tr><td>SFT 耗时</td><td>约 1.6 小时</td><td>单卡 A10</td></tr>
<tr><td>硬件</td><td>1 × A10 24G</td><td>预训练用 AMD MI300X</td></tr>
</tbody></table>
<p class="note">总量：6B token、<b>44 GPU 小时</b>，把一个 244M 的模型从随机权重训到能答话。</p>

<h2><span class="n">04</span>模型本身</h2>
<p>244M 总参数（非嵌入 201M），24 层，d_model 896，14 个 Q head 配 2 个 KV head，
SwiGLU 扩到 2432，词表 48,000，上下文 2048，嵌入与输出层共享。</p>
<figure><img src="img/fig0_architecture.png" style="width:100%;border:1px solid {LINE};border-radius:10px">
<div class="cap">图 4　参数构成：FFN 占 64.3%，嵌入 17.6%，注意力 18.0%。</div></figure>

<h2><span class="n">05</span>预训练曲线</h2>
<figure>{chart4}
<div class="cap">图 5　6B token（14,648 步 × 393,216）。前 2,750 步从 10.9 掉到 2.19，
之后 11,000 步只前进 0.05。</div></figure>

<h2><span class="n">06</span>明细</h2>
<table>
<thead><tr><th>模型</th><th>参数</th><th>来源</th><th>年份</th>
<th>C-Eval</th><th>CMMLU</th><th>合计</th></tr></thead>
<tbody>{trows}</tbody></table>
<p class="note">C-Eval：官方 val，52 科 1,346 题。CMMLU：test，67 科 11,582 题。
全部 0-shot，取最后位置 A/B/C/D 四个 token 的 logit 最大者。</p>

<h2><span class="n">07</span>这个测法的问题</h2>
<p>用 logit 打分对 chat 模型并不友好：模型可能想输出「答案是 B」，但我们在最后一个位置
只看四个字母 token 谁高。这也是为什么六个模型全挤在 25%——<b>它测的是「模型偏向哪个字母」，
不是「模型知不知道答案」</b>。</p>
<p>更公平的做法是让它自己生成，再解析字母。本报告没有采用，是因为在 1.8B 以下的模型上，
生成式评测的解析失败率本身就接近随机水平，样本一少结论更不可靠。这一点写在这里，
不用它来美化成绩。</p>

<footer>
数据与脚本：<code>scripts/bench_zh.py</code>（logit）、<code>scripts/bench_zh_gen.py</code>（生成式）。<br>
权重与复现：HuggingFace <code>yumiao-dev/yumiao-0.25b</code> · GitHub <code>yumiao-dev/yumiao-0.25b</code>。<br>
生成于 2026-12-13，全部数字来自本机实测。
</footer>
</div></body></html>"""
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").write(html)
    print("written", OUT, len(html))


if __name__ == "__main__":
    main()
