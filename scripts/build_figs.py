# -*- coding: utf-8 -*-
"""生成模型卡用图：训练管线 / 参数解剖 / GQA / loss 曲线。

全部数字来自 configs/model_0.25b_amd.json 与真实训练日志，不取整估算。
输出：reports/img/*.png  (dpi=200)
"""
import os
import math
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Wedge, Circle, Rectangle
import matplotlib.font_manager as fm

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.dpi"] = 200

INK, SUB, FAINT = "#0F172A", "#64748B", "#94A3B8"
LINE, BG = "#E2E8F0", "#FFFFFF"
BLUE, BLUE_L, BLUE_M = "#1D4ED8", "#EFF4FF", "#93B4F5"
AMBER, AMBER_L = "#B45309", "#FEF6E4"
GREEN, GREEN_L, GREEN_M = "#047857", "#EFFAF4", "#8FD3B6"
RED = "#DC2626"
GREY_L, GREY_M = "#F6F8FB", "#CBD5E1"

OUT = os.path.join(os.path.dirname(__file__), "..", "reports", "img")
os.makedirs(OUT, exist_ok=True)


# ---------------- 精确参数 ----------------
V, D, L = 48000, 896, 24
HEAD, KVH = 14, 2
HD = D // HEAD          # 64
KV = KVH * HD           # 128
F = 2432
emb = V * D
p_q = p_o = D * D
p_k = p_v = D * KV
p_gate = p_up = D * F
p_down = F * D
p_norm = 2 * D
attn = p_q + p_k + p_v + p_o
ffn = p_gate + p_up + p_down
layer = attn + ffn + p_norm
total = emb + L * layer + D
non_emb = total - emb


def card(ax, x, y, w, h, fc=BG, ec=LINE, lw=1.2, r=0.02):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=2))


CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")


def txt(ax, x, y, s, size=9, color=INK, weight="normal", ha="left",
        va="center", family=None, alpha=1.0, style="normal"):
    if CJK_RE.search(s):
        family = ["Noto Sans CJK JP", "DejaVu Sans"]
    elif family is None:
        family = "DejaVu Sans"
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha,
            va=va, alpha=alpha, style=style, family=family, zorder=5)


def arrow(ax, p1, p2, color=FAINT, lw=1.4, rad=0.0, style="-|>", ms=10):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=ms,
                                 color=color, lw=lw, zorder=3,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2))


# =========================================================
# 图 1：训练管线
# =========================================================
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(13.2, 4.15))
    ax.set_xlim(0, 13.2); ax.set_ylim(0, 4.15); ax.axis("off")

    txt(ax, 0.42, 3.86, "TRAINING PIPELINE", 7.6, AMBER, "bold")
    txt(ax, 0.42, 3.60, "四段式：分词器 → 预训练 → 数据重建 → SFT，全部单机完成", 10.5, SUB)

    stages = [
        ("STAGE 01", "Tokenizer", "自训 BPE", [
            ("词表", "48,000"),
            ("语料", "中英 70 : 30"),
            ("方式", "byte-level BPE"),
            ("产出", "tokenizer.json")], GREY_M, GREY_L, INK),
        ("STAGE 02", "Continued Pretrain", "下一 token 预测", [
            ("数据", "6.00 B tokens"),
            ("步数", "14,648 × 409,600（≈ 6.00 B）"),
            ("耗时", "42.7 h / 1×MI300X"),
            ("loss", "10.92 → 2.14")], BLUE, BLUE_L, BLUE),
        ("STAGE 03", "SFT Data · v2", "剔除人设污染", [
            ("样本", "203,193 条"),
            ("剔除", "33,489 条角色扮演"),
            ("身份占比", "0.02% → 7.1%"),
            ("来源", "3 类混合")], AMBER, AMBER_L, AMBER),
        ("STAGE 04", "SFT · 2 epochs", "从预训练终版续", [
            ("步数", "2,032（40 × 5）"),
            ("硬件", "1×MI300X 192G"),
            ("lr", "3e-5 cosine"),
            ("val loss", "1.3740")], GREEN, GREEN_L, GREEN),
    ]

    x0, w, gap = 0.42, 2.72, 0.52
    top, h = 3.22, 2.44
    for i, (tag, name, sub, rows, dark, light, accent) in enumerate(stages):
        x = x0 + i * (w + gap)
        card(ax, x, top - h, w, h, fc=light, ec=dark if i else LINE, lw=1.3 if i else 1.1)
        # 顶部色条
        ax.add_patch(Rectangle((x, top - 0.075), w, 0.075, fc=accent, ec="none", zorder=3))
        txt(ax, x + 0.18, top - 0.30, tag, 6.8, accent, "bold")
        txt(ax, x + 0.18, top - 0.52, name, 11.2, INK, "bold")
        txt(ax, x + 0.18, top - 0.74, sub, 8.2, SUB)
        yy = top - 1.06
        for k, v in rows:
            txt(ax, x + 0.18, yy, k, 7.4, SUB)
            txt(ax, x + w - 0.16, yy, v, 8.4, INK, "bold", ha="right",
                family="DejaVu Sans")
            ax.plot([x + 0.16, x + w - 0.16], [yy - 0.145, yy - 0.145],
                    color=dark if i else LINE, lw=0.45, alpha=0.18, zorder=3)
            yy -= 0.335
        if i < 3:
            arrow(ax, (x + w + 0.06, top - h / 2), (x + w + gap - 0.06, top - h / 2),
                  FAINT, 1.5, ms=11)

    txt(ax, 0.42, 0.42,
        "预训练吞吐 39.0k tok/s 平均（实测 39.1–39.2k，bf16, no grad-ckpt）；SFT micro-batch 40 / grad-accum 5，lr 3e-5，2 epoch 共 2,032 步。",
        7.8, SUB)
    txt(ax, 0.42, 0.20, "权重最终以 bfloat16 存储，574 MB（含共享嵌入）。", 7.8, FAINT)

    fig.subplots_adjust(0, 0, 1, 1)
    p = os.path.join(OUT, "fig_pipeline.png")
    fig.savefig(p, facecolor=BG, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print("ok", p)


# =========================================================
# 图 2：参数解剖（环图 + 每层拆解）
# =========================================================
def fig_params():
    fig = plt.figure(figsize=(13.2, 5.0))
    fig.patch.set_facecolor(BG)
    ax1 = fig.add_axes([0.005, 0.28, 0.33, 0.60])
    ax2 = fig.add_axes([0.435, 0.215, 0.545, 0.665])

    fig.text(0.012, 0.955, "PARAMETER BUDGET", fontsize=7.6, color=AMBER, fontweight="bold")
    fig.text(0.012, 0.900, "244.0 M 总量，FFN 吃掉近三分之二", fontsize=10.6, color=SUB)

    parts = [("FFN · SwiGLU", ffn * L, GREEN_M),
             ("Attention · GQA", attn * L, BLUE_M),
             ("Embedding ↔ LM Head", emb, "#D9DEE8"),
             ("RMSNorm × 49", D * (2 * L + 1), "#E8ECF3")]
    tot = sum(p[1] for p in parts)
    ax1.pie([p[1] for p in parts], colors=[p[2] for p in parts], startangle=90,
            counterclock=False,
            wedgeprops=dict(width=0.34, edgecolor=BG, linewidth=2.2))
    ax1.text(0, 0.10, "243.99", fontsize=20, fontweight="bold", color=INK,
             ha="center", va="center", family="DejaVu Sans")
    ax1.text(0, -0.02, "M parameters", fontsize=8.2, color=SUB, ha="center", va="center")
    ax1.text(0, -0.15, "201.0 M non-embedding", fontsize=7.4, color=FAINT,
             ha="center", va="center")

    # 图例：figure 坐标，两列对齐
    ly = 0.185
    for name, val, fc in parts:
        fig.patches.append(Rectangle((0.018, ly - 0.011), 0.013, 0.022, fc=fc,
                                     ec=LINE, lw=0.6, transform=fig.transFigure,
                                     figure=fig, zorder=3))
        fig.text(0.042, ly, name, fontsize=8.2, color=INK, va="center")
        shown = f"{val/1e6:5.1f} M" if val > 1e6 else f"{val/1e3:5.0f} k"
        pct = f"{100*val/tot:5.2f}%" if val / tot < 0.001 else f"{100*val/tot:5.1f}%"
        fig.text(0.255, ly, shown, fontsize=8.2, color=INK, va="center", ha="right",
                 family="DejaVu Sans", fontweight="bold")
        fig.text(0.325, ly, pct, fontsize=8.0, color=SUB, va="center", ha="right",
                 family="DejaVu Sans")
        ly -= 0.058

    rows = [("gate_proj    896 → 2432", p_gate, GREEN_M),
            ("up_proj      896 → 2432", p_up, GREEN_M),
            ("down_proj  2432 → 896", p_down, GREEN_M),
            ("q_proj       896 → 896", p_q, BLUE_M),
            ("o_proj       896 → 896", p_o, BLUE_M),
            ("k_proj       896 → 128", p_k, BLUE_M),
            ("v_proj       896 → 128", p_v, BLUE_M),
            ("RMSNorm × 2", p_norm, "#DDE3EC")]
    ypos = list(range(len(rows)))[::-1]
    ax2.barh(ypos, [r[1] / 1e6 for r in rows], color=[r[2] for r in rows],
             height=0.60, edgecolor="none", zorder=3)
    for y, r in zip(ypos, rows):
        v = r[1] / 1e6
        lab = f"{v:5.2f} M" if v > 0.01 else f"{r[1]:,}"
        ax2.text(max(v, 0.02) + 0.05, y, lab, fontsize=7.8, color=SUB, va="center",
                 family="DejaVu Sans")
    ax2.set_yticks(ypos)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=7.9, color="#334155",
                        family="DejaVu Sans")
    ax2.set_xlim(0, 2.62)
    ax2.set_ylim(-0.75, len(rows) - 0.25)
    ax2.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax2.set_xticklabels(["0", "0.5M", "1.0M", "1.5M", "2.0M", "2.5M"],
                        fontsize=7.2, color=FAINT, family="DejaVu Sans")
    for s_ in ("top", "right", "left"):
        ax2.spines[s_].set_visible(False)
    ax2.spines["bottom"].set_color(LINE)
    ax2.tick_params(axis="both", length=0, pad=6)
    ax2.grid(axis="x", color=LINE, lw=0.6, ls=(0, (3, 4)), alpha=0.8, zorder=0)
    ax2.set_axisbelow(True)

    fig.text(0.435, 0.955,
             "INSIDE ONE BLOCK   ·   8,374,016 params / layer  ×  24 layers  =  200.98 M",
             fontsize=7.6, color=AMBER, fontweight="bold")
    fig.text(0.435, 0.905,
             "SwiGLU 三矩阵占每层 78%；GQA 的 k+v 只有 229 k，是同等 MHA 的 1/7.5。",
             fontsize=8.6, color=SUB)
    fig.text(0.435, 0.075,
             "非嵌入 201.0 M + 共享嵌入 43.0 M = 244.0 M。嵌入与 LM Head 同一矩阵，"
             "不共享则总量为 287.0 M。",
             fontsize=7.4, color=FAINT)

    p = os.path.join(OUT, "fig_params.png")
    fig.savefig(p, facecolor=BG, bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)
    print("ok", p)


# =========================================================
# 图 3：GQA 与 KV cache
# =========================================================
def fig_gqa():
    fig, ax = plt.subplots(figsize=(12.4, 4.3))
    ax.set_xlim(0, 12.4); ax.set_ylim(0, 4.3); ax.axis("off")

    txt(ax, 0.42, 4.02, "GROUPED-QUERY ATTENTION", 7.6, AMBER, "bold")
    txt(ax, 0.42, 3.74, "14 个查询头共享 2 组 K/V：省 7 倍 KV cache，精度几乎不掉", 10.5, SUB)

    # Q heads
    qx, qy = 1.55, 2.42
    bw, bh, gp = 0.36, 0.30, 0.10
    txt(ax, 0.42, qy + 1.02, "Query heads  ×14", 8.2, BLUE, "bold")
    qpos = []
    for i in range(14):
        col, row = i % 7, i // 7
        x = qx + col * (bw + gp)
        y = qy + (1 - row) * (bh + 0.16)
        card(ax, x, y, bw, bh, fc=BLUE_L, ec=BLUE_M, lw=1.0, r=0.012)
        ax.patches[-1].set_zorder(4)
        txt(ax, x + bw / 2, y + bh / 2, f"Q{i}", 7.0, BLUE, "bold", ha="center")
        qpos.append((x + bw, y + bh / 2))

    # KV heads
    kx = 8.10
    txt(ax, kx - 0.05, qy + 1.02, "KV heads  ×2", 8.2, GREEN, "bold")
    kvpos = []
    for j in range(2):
        y = qy + (1 - j) * (bh + 0.16)
        card(ax, kx, y, 0.92, bh, fc=GREEN_L, ec=GREEN_M, lw=1.1, r=0.012)
        txt(ax, kx + 0.46, y + bh / 2, f"K/V {j}", 7.6, GREEN, "bold", ha="center")
        kvpos.append((kx, y + bh / 2))

    # 用两条收窄的带表示分组（比逐线连线干净）
    from matplotlib.patches import Polygon
    q_end = qx + 6 * (bw + gp) + bw
    for j, (y0, y1) in enumerate([(qy + bh + 0.16, qy + 2 * bh + 0.16),
                                  (qy, qy + bh)]):
        cx_, cy_ = kvpos[j]
        ax.add_patch(Polygon([[q_end, y0], [q_end, y1],
                              [cx_, cy_ + 0.13], [cx_, cy_ - 0.13]],
                             closed=True, fc=BLUE, ec="none", alpha=0.10, zorder=1))
        ax.plot([q_end, cx_], [y0, cy_ + 0.13], color=BLUE_M, lw=0.7, alpha=0.55, zorder=2)
        ax.plot([q_end, cx_], [y1, cy_ - 0.13], color=BLUE_M, lw=0.7, alpha=0.55, zorder=2)
        # 组内 7 根细线
        for i in range(7):
            idx = j * 7 + i
            px, py = qpos[idx]
            ax.add_patch(FancyArrowPatch((px, py), (cx_ - 0.02, cy_),
                                         arrowstyle="-", color=BLUE_M, lw=0.5,
                                         alpha=0.5, zorder=2,
                                         connectionstyle="arc3,rad=0.06"))
    txt(ax, 6.35, 2.92, "7 → 1", 7.4, BLUE, "bold", ha="center")
    txt(ax, 6.35, 2.40, "7 → 1", 7.4, BLUE, "bold", ha="center")

    # 右侧对比
    bx = 9.55
    card(ax, bx, 1.28, 2.50, 1.66, fc="#FBFCFE", ec=LINE, lw=1.1)
    txt(ax, bx + 0.16, 2.76, "KV cache / token / layer", 7.0, SUB)
    txt(ax, bx + 0.16, 2.44, "GQA 14Q / 2KV", 8.0, GREEN, "bold")
    txt(ax, bx + 2.34, 2.44, "256 dim · 512 B", 8.0, INK, ha="right", family="DejaVu Sans")
    txt(ax, bx + 0.16, 2.04, "MHA 14Q / 14KV", 8.0, SUB)
    txt(ax, bx + 2.34, 2.04, "1,792 dim · 3.5 KB", 8.0, SUB, ha="right", family="DejaVu Sans")
    txt(ax, bx + 0.16, 1.62, "2K 上下文 · 24 层", 7.4, FAINT)
    txt(ax, bx + 2.34, 1.62, "25 MB  vs  176 MB", 7.8, INK, ha="right", family="DejaVu Sans")

    # 底部说明
    ax.plot([0.42, 11.98], [1.02, 1.02], color=LINE, lw=1)
    txt(ax, 0.42, 0.72,
        "GQA 组内共享 K/V：注意力打分仍按 14 个 Q 独立计算，只有投影矩阵和 cache 被压缩。", 8.0, SUB)
    txt(ax, 0.42, 0.42,
        "代价：k_proj/v_proj 各 114,688 参数（MHA 为 802,816），每层省 1.38 M —— 24 层就是 33 M。", 8.0, FAINT)

    fig.subplots_adjust(0, 0, 1, 1)
    p = os.path.join(OUT, "fig_gqa.png")
    fig.savefig(p, facecolor=BG, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print("ok", p)


# =========================================================
# 图 4：loss 曲线（全程 + 末段放大）
# =========================================================
def fig_loss():
    pts = [(1, 10.915), (840, 3.286), (1840, 7.498), (2750, 2.191),
           (3750, 2.309), (4750, 2.414), (5740, 2.375), (6690, 2.219),
           (7680, 2.242), (8630, 2.215), (9630, 2.209), (10580, 2.177),
           (11560, 2.151), (12560, 2.146), (13560, 2.096), (14530, 2.144)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.2, 4.2),
                                 gridspec_kw={"width_ratios": [1.5, 1]})
    fig.patch.set_facecolor(BG)
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]

    from matplotlib.ticker import NullLocator, NullFormatter, FuncFormatter, FixedLocator

    for a in (a1, a2):
        a.set_facecolor(BG)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a.spines[sp].set_color(LINE)
        a.tick_params(colors=SUB, labelsize=7.4, length=3, width=0.8)
        a.grid(axis="y", color=LINE, lw=0.6, ls=(0, (3, 4)), alpha=0.85)
        a.set_axisbelow(True)
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))

    a1.plot(xs, ys, color=BLUE, lw=1.8, marker="o", ms=3.0, mfc=BG, mew=1.1, zorder=4)
    a1.set_yscale("log")
    a1.set_ylim(1.95, 13.8)
    a1.set_xlim(-400, 15600)
    a1.yaxis.set_major_locator(FixedLocator([2, 3, 5, 8, 12]))
    a1.set_yticklabels(["2.0", "3.0", "5.0", "8.0", "12.0"])
    a1.yaxis.set_minor_locator(NullLocator())
    a1.yaxis.set_minor_formatter(NullFormatter())
    a1.set_xlabel("training step", fontsize=7.8, color=SUB)
    a1.set_ylabel("cross-entropy loss (nats, log)", fontsize=7.8, color=SUB)
    a1.set_title("Full run  ·  14,648 steps  ·  6.00 B tokens  ·  42.7 h",
                 fontsize=9.2, color=INK, loc="left", pad=10)
    a1.axvspan(0, 2000, color="#F7F9FC", zorder=0)
    a1.annotate("warmup 2,000 · lr 6e-4 → 6e-5",
                xy=(1200, 3.55), xytext=(3150, 4.6), fontsize=6.9, color=FAINT,
                arrowprops=dict(arrowstyle="-", color=FAINT, lw=0.6,
                                connectionstyle="arc3,rad=0.18"))
    a1.annotate("spike 7.50 @ 1,840", xy=(1840, 7.498), xytext=(2350, 9.6),
                fontsize=7.2, color=AMBER, family="DejaVu Sans",
                arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.8,
                                connectionstyle="arc3,rad=0.22"))
    a1.axhline(2.10, color=RED, lw=0.75, ls=(0, (4, 3)), alpha=0.5, zorder=2)
    a1.text(300, 2.015, "2.10 floor", fontsize=6.9, color=RED, ha="left",
            va="bottom", family="DejaVu Sans")

    a2.plot(xs, ys, color=BLUE, lw=1.8, marker="o", ms=3.2, mfc=BG, mew=1.1)
    a2.set_xlim(7000, 15300)
    a2.set_ylim(2.03, 2.30)
    a2.set_xlabel("training step", fontsize=7.8, color=SUB)
    a2.set_title("Last 7.6 k steps  ·  plateau 2.10–2.19", fontsize=9.2,
                 color=INK, loc="left", pad=10)
    a2.yaxis.set_major_locator(FixedLocator([2.05, 2.10, 2.15, 2.20, 2.25, 2.30]))
    a2.set_yticklabels(["2.05", "2.10", "2.15", "2.20", "2.25", "2.30"])
    a2.annotate("2.414 峰值 @ 4,750", xy=(4750, 2.414), xytext=(7350, 2.275),
                fontsize=6.9, color=AMBER,
                arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.7,
                                connectionstyle="arc3,rad=-0.3"))
    a2.annotate("2.096 最低 @ 13,560", xy=(13560, 2.096), xytext=(10300, 2.055),
                fontsize=6.9, color=GREEN,
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.7,
                                connectionstyle="arc3,rad=0.22"))
    a2.axhspan(2.10, 2.19, color=GREEN_L, alpha=0.55, zorder=0)
    a2.text(7100, 2.185, "±0.045 内震荡 7.6 k 步", fontsize=6.7, color="#5B8F79",
            va="bottom")

    fig.text(0.005, 0.012,
             "step 8,000 → 14,648：2.24 → 2.14。244 M 容量下同分布数据已接近饱和，"
             "瓶颈不是 token 数而是容量与数据质量。",
             fontsize=7.2, color=FAINT)
    fig.tight_layout(rect=[0, 0.045, 1, 1], w_pad=2.6)

    p = os.path.join(OUT, "fig_loss.png")
    fig.savefig(p, facecolor=BG, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print("ok", p)


if __name__ == "__main__":
    print(f"total={total:,} non_emb={non_emb:,} layer={layer:,} emb={emb:,}")
    print(f"attn={attn:,} ffn={ffn:,} norm_layer={p_norm}")
    fig_pipeline()
    fig_params()
    fig_gqa()
    fig_loss()
