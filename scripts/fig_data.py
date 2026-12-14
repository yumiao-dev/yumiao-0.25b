# -*- coding: utf-8 -*-
"""数据构成图：8.015B 预训练池里，哪部分是真实语料、哪部分是大模型生成的合成数据。

数字来自 data/bin8b/meta.json 的逐源统计（tokenize 后实测，不是配额估算）。
输出：reports/img/fig_data.png
"""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.dpi"] = 200

INK, SUB, FAINT = "#0F172A", "#64748B", "#94A3B8"
LINE, BG = "#E2E8F0", "#FFFFFF"
BLUE, BLUE_M = "#1D4ED8", "#93B4F5"
AMBER, AMBER_M = "#B45309", "#E9A23B"
GREEN, GREEN_M = "#047857", "#8FD3B6"
RED = "#DC2626"

OUT = os.path.join(os.path.dirname(__file__), "..", "reports", "img")
os.makedirs(OUT, exist_ok=True)

CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")


def txt(ax, x, y, s, size=9, color=INK, weight="normal", ha="left",
        va="center", family=None, alpha=1.0, clip=False, zorder=5):
    fam = ["Noto Sans CJK JP", "DejaVu Sans"] if CJK_RE.search(s) else "DejaVu Sans"
    if family:
        fam = family
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
            alpha=alpha, clip_on=clip, zorder=zorder, family=fam)


# (key, 显示名, 生成者/性质, token, 类别)
SRC = [
    ("zh_cosmo", "chinese-cosmopedia", "纯合成 · 5 种体裁", 2_300_000_000, "pure"),
    ("zh_few34", "FineWeb-Edu-Chinese 3_4", "真实网页 · 分类器筛", 1_900_000_000, "real"),
    ("en_cosmo", "Cosmopedia-v2", "Mixtral-8x7B 蒸馏", 1_103_111_958, "pure"),
    ("en_wiki", "英文维基", "真实", 650_000_000, "real"),
    ("zh_l3qa", "Ultra-FineWeb-L3 · 中文 QA", "Qwen3-30B-A3B 生成", 550_000_000, "gen"),
    ("en_l3", "Ultra-FineWeb-L3 · 英文", "半合成问答", 500_000_000, "rewrite"),
    ("zh_l3ms", "Ultra-FineWeb-L3 · 中文正文", "MiniCPM4 改写", 474_909_925, "rewrite"),
    ("zh_wiki", "中文维基", "真实", 200_000_000, "real"),
    ("zh_few45", "FineWeb-Edu-Chinese 4_5", "真实网页 · 高分档", 183_307_744, "real"),
    ("en_omr", "OpenMathReasoning", "DeepSeek-R1 推理链", 154_063_621, "gen"),
]
TOT = sum(s[3] for s in SRC)
assert TOT == 8_015_393_248, TOT

COLOR = {"pure": AMBER, "gen": AMBER_M, "rewrite": BLUE_M, "real": GREEN_M}
LABEL = {"pure": "纯合成", "gen": "生成的问答 / 推理链",
         "rewrite": "大模型改写 · 半合成", "real": "真实语料"}
syn = sum(s[3] for s in SRC if s[4] != "real")
real = TOT - syn

fig = plt.figure(figsize=(10.4, 6.5))
fig.patch.set_facecolor(BG)
ax = fig.add_axes([0.285, 0.105, 0.415, 0.735])
ax.set_facecolor(BG)

rows = sorted(SRC, key=lambda s: -s[3])
ypos = list(range(len(rows)))[::-1]
for y, (k, name, by, tok, kind) in zip(ypos, rows):
    ax.barh(y, tok / 1e9, color=COLOR[kind], height=0.60, edgecolor="none", zorder=3)
    ax.text(tok / 1e9 + 0.05, y, f"{tok/1e9:.2f} B", fontsize=9.4, color=SUB,
            va="center", family="DejaVu Sans", zorder=4)
    ax.text(tok / 1e9 + 0.44, y, f"{100*tok/TOT:.1f}%", fontsize=8.6, color=FAINT,
            va="center", family="DejaVu Sans", zorder=4)
    ax.text(-0.06, y + 0.13, name, fontsize=9.2, color=INK, ha="right", va="center")
    ax.text(-0.06, y - 0.16, by, fontsize=7.8, color=FAINT, ha="right", va="center")

ax.set_yticks([])
ax.set_xlim(0, 2.72)
ax.set_ylim(-1.00, len(rows) - 0.35)
ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
ax.set_xticklabels(["0", "0.5", "1.0", "1.5", "2.0", "2.5 B tokens"],
                   fontsize=8.2, color=FAINT, family="DejaVu Sans")
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(LINE)
ax.tick_params(axis="both", length=0, pad=6)
ax.grid(axis="x", color=LINE, lw=0.6, ls=(0, (3, 4)), alpha=0.85, zorder=0)
ax.set_axisbelow(True)

fig.text(0.012, 0.960, "PRETRAINING CORPUS   ·   8.02 B tokens, 10 sources", fontsize=8.6,
         color=AMBER, fontweight="bold")
fig.text(0.012, 0.895, "六成以上是大模型生成的合成数据", fontsize=15.0, color=INK,
         fontweight="bold")
fig.text(0.012, 0.845, f"真实语料只有 {real/1e9:.2f} B（{100*real/TOT:.1f}%）；"
                       f"合成 {syn/1e9:.2f} B（{100*syn/TOT:.1f}%）",
         fontsize=10.2, color=SUB)

# ---- 右侧：100% 堆叠条（下=真实，上=合成）----
ax2 = fig.add_axes([0.805, 0.410, 0.075, 0.400])
ax2.set_xlim(0, 1)
ax2.set_ylim(0, TOT)
ax2.axis("off")
bottom = 0
for kind in ["real", "rewrite", "gen", "pure"]:
    v = sum(s[3] for s in SRC if s[4] == kind)
    ax2.add_patch(Rectangle((0, bottom), 1, v, fc=COLOR[kind], ec=BG, lw=1.4, zorder=3))
    bottom += v

# 合成段括号
ax2.plot([1.30, 1.46, 1.46, 1.30], [real, real, TOT, TOT], color=RED, lw=1.1, clip_on=False)
fig.text(0.885, 0.755, f"{100*syn/TOT:.1f}%", fontsize=17.5, color=RED, fontweight="bold",
         family="DejaVu Sans")
fig.text(0.883, 0.725, "synthetic", fontsize=7.8, color=RED, family="DejaVu Sans")
fig.text(0.885, 0.465, f"{100*real/TOT:.1f}%", fontsize=17.5, color=GREEN, fontweight="bold",
         family="DejaVu Sans")
fig.text(0.883, 0.435, "real web / wiki", fontsize=7.8, color=GREEN, family="DejaVu Sans")

# 图例
ly = 0.362
for kind in ["pure", "gen", "rewrite", "real"]:
    v = sum(s[3] for s in SRC if s[4] == kind)
    fig.patches.append(Rectangle((0.795, ly - 0.009), 0.013, 0.018, fc=COLOR[kind],
                                 ec=LINE, lw=0.5, transform=fig.transFigure, figure=fig))
    fig.text(0.825, ly, LABEL[kind], fontsize=7.8, color=INK, va="center")
    fig.text(0.986, ly, f"{v/1e9:.2f} B", fontsize=7.4, color=SUB, va="center",
             ha="right", family="DejaVu Sans")
    ly -= 0.042

fig.text(0.795, 0.172,
         "没有加载任何教师模型，\n没有用教师 logits 训练，\n也没有借用他人权重。\n"
         "但这 63% 的语料本身\n就是大模型产出的。",
         fontsize=8.4, color=SUB, linespacing=1.55, va="top")

fig.text(0.012, 0.075,
         "实际训练从该池按 zh : en = 70 : 30 抽 6.00 B token（≈0.75 遍），合成占比同为 63.4%。\n"
         "SFT 另 20.3 万条，主体为小米 mimo-v2.6-flash 生成的公开语料（CC BY-NC 4.0）。",
         fontsize=8.0, color=FAINT, va="top", linespacing=1.5)

p = os.path.join(OUT, "fig_data.png")
fig.savefig(p, facecolor=BG, bbox_inches="tight", pad_inches=0.24)
plt.close(fig)
print("ok", p)
