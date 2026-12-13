# -*- coding: utf-8 -*-
"""生成 yumiao-0.25B 架构解剖图（纯 SVG，无外部依赖）。

输出：reports/img/fig0_architecture.svg
参数全部按 configs/model_0.25b_amd.json 精确计算，不取整估算。
"""
import os

W, H = 1200, 700
INK, SUB, FAINT = "#0F172A", "#64748B", "#94A3B8"
LINE, CARD = "#E3E7EF", "#FCFDFF"
RED, AMBER, GREEN, BLUE = "#DC2626", "#B45309", "#047857", "#1D4ED8"

# ---- 精确参数 ----
V, D, L = 48000, 896, 24
HEAD, KVH = 14, 2
HD = D // HEAD
KV = KVH * HD
F = 2432
emb = V * D
q = D * D
k = D * KV
vv = D * KV
o = D * D
gate = D * F
up = D * F
down = F * D
attn = q + k + vv + o
ffn = gate + up + down
nrm_layer = 2 * D
layer = attn + ffn + nrm_layer
nrm_all = L * nrm_layer + D
total = emb + L * layer + D
non_emb = total - emb

S = []
add = S.append


def box(x, y, w, h, fill="#fff", stroke=LINE, rx=10, sw=1.2, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')


def txt(x, y, s, size=12, fill=INK, anchor="start", weight="400",
        mono=False, op=1.0):
    fam = (' font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"'
           if mono else "")
    add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
        f'text-anchor="{anchor}" font-weight="{weight}" opacity="{op}"'
        f'{fam}>{s}</text>')


def arrow(x1, y1, x2, y2, color=FAINT, w=1.4):
    add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
        f'stroke-width="{w}" marker-end="url(#ah)"/>')


add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
    f'width="{W}" height="{H}" font-family="Inter, -apple-system, '
    f'Segoe UI, PingFang SC, Microsoft YaHei, sans-serif">')
add('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" '
    'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
    f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{FAINT}"/></marker></defs>')
add(f'<rect width="{W}" height="{H}" fill="#fff"/>')

# ================= 头部 =================
txt(48, 42, "Yumiao-0.25B　架构与参数解剖", 23, INK, weight="700")
txt(48, 68, "decoder-only · 24 层 · d_model 896 · GQA 14Q/2KV · SwiGLU 2432 · "
            "RoPE θ=10000 · RMSNorm · vocab 48k · ctx 2048 · 权重共享",
    12, SUB)

# ================= 主链路 =================
y0, hh = 92, 72
box(48, y0, 106, hh, CARD)
txt(101, y0 + 29, "token ids", 11.5, INK, "middle", "600")
txt(101, y0 + 48, "B × T", 10, FAINT, "middle", mono=True)
arrow(154, y0 + 36, 174, y0 + 36)

box(174, y0, 196, hh, "#FFF7ED", "#F3D8B0")
txt(272, y0 + 29, "Token Embedding", 12, INK, "middle", "600")
txt(272, y0 + 48, f"{V:,} × {D}　·　{emb/1e6:.1f} M（tied）", 10, AMBER,
    "middle", mono=True)
arrow(370, y0 + 36, 400, y0 + 36)

box(400, y0, 196, hh, "#EFF4FF", "#C3D2F5", sw=1.8)
txt(498, y0 + 29, "Transformer Block × 24", 12, BLUE, "middle", "700")
txt(498, y0 + 48, f"{layer/1e6:.2f} M / 层", 10, BLUE, "middle", mono=True)
arrow(596, y0 + 36, 626, y0 + 36)

box(626, y0, 116, hh, "#FFFBEB", "#F0DCA6")
txt(684, y0 + 29, "final RMSNorm", 11, INK, "middle", "600")
txt(684, y0 + 48, f"{D} 维", 10, AMBER, "middle", mono=True)
arrow(742, y0 + 36, 772, y0 + 36)

box(772, y0, 164, hh, "#FFF7ED", "#F3D8B0")
txt(854, y0 + 29, "LM Head（tied）", 12, INK, "middle", "600")
txt(854, y0 + 48, "复用 Embedding 矩阵", 10, AMBER, "middle")
arrow(936, y0 + 36, 966, y0 + 36)

box(966, y0, 120, hh, CARD)
txt(1026, y0 + 29, "logits", 11.5, INK, "middle", "600")
txt(1026, y0 + 48, f"{V:,}", 10, FAINT, "middle", mono=True)

# ================= Block 展开 =================
by = 190
box(48, by, 1104, 236, "#FCFDFF", LINE, 14)
txt(72, by + 26, "Transformer Block　×24（结构完全相同，逐层不共享）", 12.5, INK,
    weight="700")
txt(1128, by + 26, f"每层 {layer:,} 参数", 11, SUB, "end", mono=True)

ay = by + 42
# lane A
box(72, ay, 100, 56, "#FFFBEB", "#F0DCA6", 8)
txt(122, ay + 23, "RMSNorm", 11, AMBER, "middle", "600")
txt(122, ay + 41, "pre-norm", 9, FAINT, "middle")
arrow(172, ay + 28, 190, ay + 28)

box(190, ay, 452, 56, "#F5F8FF", "#C3D2F5", 8)
txt(206, ay + 22, "GQA Self-Attention", 12, BLUE, "start", "700")
txt(206, ay + 39, f"q {D}×{D} · k {D}×{KV} · v {D}×{KV} · o {D}×{D}", 9.4, SUB, mono=True)
txt(206, ay + 52, "14 Q head × 64 · 2 KV head × 64 · RoPE · causal SDPA", 9.4, SUB)
arrow(642, ay + 28, 668, ay + 28)

# residual A
add(f'<path d="M 62 {ay + 28} H 44 V {ay + 28}" fill="none" stroke="{FAINT}" '
    f'stroke-width="1.2"/>')
add(f'<path d="M 44 {ay + 28} V {ay + 28}" fill="none"/>')
add(f'<path d="M 686 {ay + 28} H 44" fill="none" stroke="{FAINT}" '
    f'stroke-width="1" stroke-dasharray="3 4" opacity="0.0"/>')
add(f'<circle cx="686" cy="{ay + 28}" r="13" fill="#fff" stroke="{LINE}" '
    f'stroke-width="1.2"/>')
txt(686, ay + 32.5, "+", 15, SUB, "middle", "600")

# lane B
byy = ay + 72
box(72, byy, 100, 56, "#FFFBEB", "#F0DCA6", 8)
txt(122, byy + 23, "RMSNorm", 11, AMBER, "middle", "600")
txt(122, byy + 41, "pre-norm", 9, FAINT, "middle")
arrow(172, byy + 28, 190, byy + 28)

box(190, byy, 452, 56, "#F3FBF7", "#B7E0CD", 8)
txt(206, byy + 22, "SwiGLU Feed-Forward", 12, GREEN, "start", "700")
txt(206, byy + 39, f"gate {D}→{F} · up {D}→{F}", 9.4, SUB, mono=True)
txt(206, byy + 52, f"SiLU(gate) ⊙ up → down {F}→{D}", 9.4, SUB, mono=True)
arrow(642, byy + 28, 668, byy + 28)
add(f'<path d="M 686 {ay + 41} V {byy + 15}" fill="none" stroke="{FAINT}" '
    f'stroke-width="1.2" stroke-dasharray="4 4"/>')
add(f'<circle cx="686" cy="{byy + 28}" r="13" fill="#fff" stroke="{LINE}" '
    f'stroke-width="1.2"/>')
txt(686, byy + 32.5, "+", 15, SUB, "middle", "600")
add(f'<path d="M 699 {byy + 28} H 714" fill="none" stroke="{FAINT}" '
    f'stroke-width="1.2" marker-end="url(#ah)"/>')

# 右侧明细表
tx, tw = 760, 368
box(tx, ay - 8, tw, 200, "#fff", LINE, 10)
txt(tx + 16, ay + 12, "单层张量表", 10.5, INK, weight="700")
txt(tx + tw - 16, ay + 12, "参数量", 9.5, FAINT, "end")
rows = [("q_proj", f"{D} × {D}", q), ("k_proj", f"{D} × {KV}", k),
        ("v_proj", f"{D} × {KV}", vv), ("o_proj", f"{D} × {D}", o),
        ("gate_proj", f"{D} × {F}", gate), ("up_proj", f"{D} × {F}", up),
        ("down_proj", f"{F} × {D}", down), ("RMSNorm × 2", f"{D}", nrm_layer)]
ry = ay + 32
for nm, shp, val in rows:
    txt(tx + 16, ry, nm, 9.6, SUB, mono=True)
    txt(tx + 132, ry, shp, 9.6, FAINT, mono=True)
    txt(tx + tw - 16, ry, f"{val:,}", 9.6, INK, "end", mono=True)
    ry += 17.4
add(f'<line x1="{tx+12}" y1="{ry-6:.1f}" x2="{tx+tw-12}" y2="{ry-6:.1f}" '
    f'stroke="{LINE}" stroke-width="1"/>')
txt(tx + 16, ry + 10, "合计 / 层", 9.8, INK, weight="700")
txt(tx + tw - 16, ry + 10, f"{layer:,}", 9.8, INK, "end", "700", mono=True)

txt(72, by + 218,
    f"注意力 {attn/1e6:.2f} M ＋ FFN {ffn/1e6:.2f} M ＋ Norm {nrm_layer:,} = "
    f"{layer:,} 参数/层。GQA 让 KV 只有 Q 的 1/7：每 token 每层 KV cache 仅 "
    f"{2*KV} 维。", 9.8, SUB)

# ================= 参数构成 =================
py = 468
txt(48, py, "参数构成", 14, INK, weight="700")
txt(122, py, "总量 244.0M　·　非嵌入 201.0M", 11, SUB)

bx, bw = 48, 1104
sc = bw / total
segs = [("Embedding（tied）", emb, AMBER, "#FDF2E3"),
        ("Attention × 24", L * attn, BLUE, "#EAF1FF"),
        ("FFN × 24", L * ffn, GREEN, "#EAF8F1"),
        ("Norm", nrm_all, SUB, "#F1F5F9")]
y = py + 20
x = bx
for nm, val, col, fill in segs:
    seg = max(val * sc, 2.0)
    add(f'<rect x="{x:.1f}" y="{y}" width="{seg:.1f}" height="44" fill="{fill}" '
        f'stroke="{col}" stroke-opacity="0.35"/>')
    x += seg
add(f'<rect x="{bx}" y="{y}" width="{bw}" height="44" rx="3" fill="none" '
    f'stroke="{LINE}"/>')

lx = bx
for nm, val, col, fill in segs:
    seg = max(val * sc, 2.0)
    if seg > 92:
        txt(lx + seg / 2, y + 19, nm, 10.5, col, "middle", "700")
        txt(lx + seg / 2, y + 35, f"{val/1e6:.1f} M · {100*val/total:.1f}%",
            9.8, col, "middle", mono=True)
    lx += seg

# 注释三栏
ny = y + 62
notes = [
    ("FFN 是参数大头", AMBER,
     ["64.3% 的权重在 SwiGLU 里，", "896→2432 的 2.71× 扩宽", "就是这笔账的来源。"]),
    ("嵌入被共享", BLUE,
     ["Embedding 与 LM Head 共用", "一个矩阵，43.0M 只算一次；", "不共享则总量 287.0M。"]),
    ("KV 压到 1/7", GREEN,
     ["14 个 Q head 只配 2 个 KV", "head，k/v 合计 5.5M，是同等", "MHA 方案的 1/7。"]),
]
cw = (bw - 24) / 3
for i, (t, col, lines) in enumerate(notes):
    cx = bx + i * (cw + 12)
    box(cx, ny, cw, 88, "#fff", LINE, 10)
    add(f'<rect x="{cx}" y="{ny}" width="3" height="88" rx="1.5" fill="{col}"/>')
    txt(cx + 16, ny + 24, t, 11, INK, weight="700")
    for j, ln in enumerate(lines):
        txt(cx + 16, ny + 45 + j * 15, ln, 9.6, SUB)

txt(48, H - 16, "数据来源：configs/model_0.25b_amd.json。参数量按张量形状逐项相乘求和，"
                "与实际 state_dict 元素数一致（243,985,280）。", 9.4, FAINT)

add("</svg>")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports",
                   "img", "fig0_architecture.svg")
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w", encoding="utf-8").write("".join(S))
print("written", out)
print(f"total={total:,} non_emb={non_emb:,} layer={layer:,} "
      f"attn={attn:,} ffn={ffn:,} kv={k+vv:,}")
