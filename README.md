# Yumiao-0.25B

**一个 244M 参数、整条链路自己跑完的中英双语语言模型。** 分词器自训、模型自写、预训练和 SFT 全在单卡上完成。
没有加载过教师模型，没有教师 logits，也没有借来的权重。但另一半必须说清楚：**预训练语料 63.4% 是别的大模型写的**
（Cosmopedia、Ultra-FineWeb-L3 的生成问答、DeepSeek-R1 推理链），**SFT 约九成是机器生成**
（小米 `mimo-v2.6-flash` 产出的公开语料、Qwen3 生成的问答、模板算术）。这是数据层面的蒸馏，
说成「没有蒸馏」就是遮羞。来源与许可见 [§3.1](#31-数据是从哪来的)。

![params](https://img.shields.io/badge/parameters-243.99M-1D4ED8?style=flat-square)
![non-emb](https://img.shields.io/badge/non--embedding-200.98M-1D4ED8?style=flat-square)
![tokens](https://img.shields.io/badge/pretrain-6.00B_tokens-B45309?style=flat-square)
![ctx](https://img.shields.io/badge/context-2%2C048-047857?style=flat-square)
![license](https://img.shields.io/badge/license-Apache--2.0-64748B?style=flat-square)

权重：[Hugging Face](https://huggingface.co/yumiao-dev/yumiao-0.25b) ·
完整评测报告：[`reports/yumiao_zh_report.html`](reports/yumiao_zh_report.html)

---

## 先说结论

C-Eval **24.96** / CMMLU **24.93**，四选一随机线 **25.00**——知识类选择题等同于瞎猜。
它能答"中国的首都是北京"、能说"我是 Yumiao-0.25B，2.44 亿参数"，但做不了任何正经任务。

这个项目的价值不在"能用"，在于**整条链路可复现、每个数字可核对**：
参数量能一分不差地对上，loss 曲线能解释为什么停在 2.10，评测分数敢把自己排在随机线上。

| 项 | 配置 |
|---|---|
| **总参数** | 243,985,280（244.0 M）· 非嵌入 200,977,280 |
| **结构** | Llama 式 decoder：24 ×（RMSNorm → GQA → RMSNorm → SwiGLU） |
| **注意力** | 14 Q / 2 KV，head_dim 64，RoPE θ = 10000，causal SDPA |
| **FFN** | SwiGLU，896 → 2432 → 896 |
| **词表** | 48,000 BPE，中英自训 |
| **上下文** | 2,048，无长度外推 |
| **预训练** | 6.00 B token · 14,648 步 · 单卡 MI300X 42.7 小时 |
| **SFT** | 203,193 条（v2 已去污染）· 2 epoch · 2,032 步 · val 1.3740 |
| **精度 / 体积** | bfloat16，单文件 548 MB |

---

## 1. 模型结构

pre-norm 的两段残差，没有 bias、没有 dropout（0.0）、RMSNorm eps 1e-5、嵌入与 LM Head 共享：

$$
\begin{aligned}
h &= x + \mathrm{Attn}\big(\mathrm{RMSNorm}(x)\big)\\
y &= h + \mathrm{FFN}\big(\mathrm{RMSNorm}(h)\big)
\end{aligned}
$$

$$
\mathrm{Attn}(x)=\mathrm{concat}_{i=1}^{14}\Big(\mathrm{softmax}\big(\tfrac{q_ik_{g(i)}^\top}{\sqrt{64}}\big)v_{g(i)}\Big)W_o,
\quad g(i)=\lfloor i/7\rfloor
$$

$$
\mathrm{FFN}(x)=\big(\mathrm{SiLU}(xW_{gate})\odot xW_{up}\big)W_{down}
$$

![架构与参数解剖](reports/img/fig0_architecture.png)

### 1.1 单层张量形状

| 张量 | 形状 | 参数 |
|---|---|---:|
| `q_proj` | 896 × 896 | 802,816 |
| `k_proj` | 896 × 128 | 114,688 |
| `v_proj` | 896 × 128 | 114,688 |
| `o_proj` | 896 × 896 | 802,816 |
| `gate_proj` | 896 × 2432 | 2,179,072 |
| `up_proj` | 896 × 2432 | 2,179,072 |
| `down_proj` | 2432 × 896 | 2,179,072 |
| RMSNorm × 2 | 896 | 1,792 |
| **单层合计** | | **8,374,016** |

24 层 = 200,976,384，加 48,000 × 896 共享嵌入 43,008,000、末尾 norm 896，
正好 **243,985,280**。

---

## 2. 参数是怎么算出来的

Llama 式模型常用 $12Ld^2$ 估算（4d² 注意力 + 8d² FFN）。套到本模型上：

| 项 | 算式 | 参数 |
|---|---|---:|
| $12Ld^2$ 基准 | 12 × 24 × 896² | 231,211,008 |
| 用 GQA 而非 MHA | −(4d² − 1.835M) × 24 | −33,030,144 |
| SwiGLU 2432（相对 8d²） | +(6,537,216 − 6,422,528) × 24 | +2,752,512 |
| RMSNorm（24×2+1）× 896 | | +43,904 |
| **非嵌入合计** | | **200,977,280** |

四项加减之后**精确落到个位**。真正改变量级的是两个选择：GQA 省掉 13.6%，FFN 比 8d² 宽 1.2%。

![参数构成与单层拆解](reports/img/fig_params.png)

### 2.1 为什么是这个形状

主干刻意和 Qwen2.5-0.5B 完全一致——同样深度、同样宽度、同样头数。这样第 4 节的对比
隔离掉的是**数据量和 FFN 宽度**，而不是架构差异。

| | Yumiao-0.25B | Qwen2.5-0.5B |
|---|---:|---:|
| 层数 | 24 | 24 |
| d_model | 896 | 896 |
| Q / KV 头 | 14 / 2 | 14 / 2 |
| head_dim | 64 | 64 |
| FFN 宽度 | 2,432 | 4,864 |
| 词表 | 48,000 | 151,936 |
| 上下文 | 2,048 | 32,768 |
| 非嵌入 | 201.0 M | 357.9 M |
| **合计** | **244.0 M** | **494.0 M** |

同一个骨架，FFN 砍一半、词表降到 1/3、上下文 1/16，参数量正好一半。
最大的一笔省在词表：48k × 896 = 43.0 M，而 151,936 × 896 = 136.1 M。

FFN 取 2432 = 19 × 128，即 $\lceil 8d/3 \rceil$ 向上取到 128 的倍数——对齐张量核心，又不额外膨胀。

### 2.2 GQA 与 KV cache

14 个查询头共享 2 组 K/V（7:1）。注意力打分仍按 14 个头独立算，被压缩的只有投影矩阵和 cache。

![GQA 分组](reports/img/fig_gqa.png)

| 方案 | 每 token 每层 | 2048 上下文 × 24 层，bf16 |
|---|---:|---:|
| GQA 14Q / 2KV | 256 维 · 512 B | 24 MiB（25.2 MB） |
| MHA 14Q / 14KV | 1,792 维 · 3.5 KiB | 168 MiB（176.2 MB） |

代价：`k_proj`/`v_proj` 从 802,816 降到 114,688，每层省 1.38 M，24 层共 33.0 M。
这 13.6% 的参数量换的是长上下文能力，在 2K 上下文下并不划算——但这是标准配置，保持可比性。

### 2.3 嵌入共享

输入嵌入和 LM Head 共用同一个 48,000 × 896 矩阵。不共享的话总量是 287.0 M（+17.6%），
多出来的 43 M 不带来任何新能力。这个尺度上嵌入占了四分之一预算，共享不是优化，是必须。

---

## 3. 数据与训练

### 3.1 数据是从哪来的

![数据构成](reports/img/fig_data.png)

8.015 B token、10 个源，tokenize 成 zh / en 两条 uint16 流，按 70:30 采样。真正要紧的不是语言比例，
是**这些字是谁写的**：

| 源 | token | 谁写的 |
|---|---:|---|
| chinese-cosmopedia | 2.300 B | 纯合成，5 种体裁 |
| FineWeb-Edu-Chinese 3_4 | 1.900 B | 真实网页，分类器筛选 |
| Cosmopedia-v2 | 1.103 B | **Mixtral-8x7B** |
| 英文维基 | 0.650 B | 真实 |
| Ultra-FineWeb-L3 · 中文 QA | 0.550 B | **Qwen3-30B-A3B** |
| Ultra-FineWeb-L3 · 英文 | 0.500 B | 半合成问答 |
| Ultra-FineWeb-L3 · 中文正文 | 0.475 B | **MiniCPM4** 改写 |
| 中文维基 | 0.200 B | 真实 |
| FineWeb-Edu-Chinese 4_5 | 0.183 B | 真实网页，高分档 |
| OpenMathReasoning | 0.154 B | **DeepSeek-R1** 推理链 |
| **合计** | **8.015 B** | **合成 5.082 B（63.4%）· 真实 2.933 B（36.6%）** |

把话说清楚，藏这一点没有任何好处：

- **没做 logit 蒸馏。** 没加载过教师模型，损失里没有教师 logits，没有合并他人权重。"从零训练"这半句成立。
- **但数据是蒸馏来的。** 63.4% 的语料由别的模型写成：42.5% 纯合成、8.8% 生成的问答/推理链、
  12.2% 模型改写。拿它训小模型，就是数据层面的蒸馏。8.0 B 里有 3.4 B 是 Cosmopedia，
  还说"没有蒸馏"，那是隐瞒。
- **SFT 这一点更重。** 203,193 条里，10 万条抽自 **MiniYuanYuan**——小米 `mimo-v2.6-flash`
  生成的中文对话语料；11,200 条是 Qwen3-30B-A3B 生成的问答；78,450 条是带程序验算的模板算术题。
  指令数据约九成是机器写的，只有 14,488 条身份/安全样本是手写。
- **真正自己做的**：分词器、架构、训练循环、参数账、评测框架。**不是自己做的**：绝大部分正文。

> **许可提示**：MiniYuanYuan 是 CC BY-NC 4.0（禁商用）。本仓库权重按 Apache-2.0 发布，但它是从
> 这份语料派生出来的。要商用，请当作 SFT 血脉上带非商用限制处理，并自行联系语料作者确认。

分词器也是在同一批 11 个文件抽的 150 MB 样本上训的，分布继承同样的偏差。

### 3.2 训练管线

![训练管线](reports/img/fig_pipeline.png)

| 阶段 | 数据 | 步数 | batch | 学习率 | 结果 |
|---|---|---:|---|---:|---|
| 分词器 | 中英 70:30 | — | — | — | 48,000 BPE |
| 预训练 | 6.00 B token | 14,648 | 40 × 5 × 2,048 | 6e-4 → 6e-5 | loss 10.92 → 2.14 |
| SFT v1 | 175,833 条 | 861 + 862 | 6 × 34 | 2e-5 | val 1.7779 → 1.6875 |
| SFT v2 | 203,193 条 | 2,032 | 40 × 5 | 3e-5 | val **1.3740** |

**SFT v2（2026-12-14）重建了指令数据。** v1 的混合数据里有 1,496 条角色扮演样本，助手身份是
公开语料里的「沅沅」，而描述本模型的只有 47 条。244M 参数下这个比例足以把身份覆盖掉：问「你是谁」，
v1 答「我是沅沅，来自湘西龙舟之乡沅陵县」。v2 剔除全部 33,489 条含该人设的样本，把身份数据从
0.02% 加权到 7.1%（14,488 条），从同一份预训练权重重跑 SFT。**预训练权重一个字没动，这纯粹是
后训练数据修复。** val loss 从 1.6875 降到 1.3740。


> batch 列：预训练为 40 × 5 × 2,048 = 409,600 token/步；SFT 为 micro 6 × accum 34 = 204 条序列/步。学习率均为 cosine 衰减，预训练含 2,000 步 warmup。

预训练 bf16、AdamW（β 0.9/0.95，wd 0.1）、grad-clip 1.0、不开梯度检查点、4 个 dataloader worker。
SFT 单卡 A10 24G，标签右移、prompt 段 mask 掉。

### 3.3 算力账

$$
C \approx 6ND = 6 \times 2.01\text{e}8 \times 6.00\text{e}9 \approx 7.23\times10^{18}\ \text{FLOPs}
$$

42.7 小时 × MI300X 约 1.3 PFLOPS（bf16 dense）= 上限 $2.01\times10^{20}$ FLOPs，
所以 **MFU ≈ 3.6%**。实测平均 39.0k tok/s（瞬时 39.1–39.2k）。244M 的模型跑在 1.3 PFLOPS 的卡上，
瓶颈在访存和启动开销，不在算力——这个数字是预期内的。

每非嵌入参数对应的 token 数：**29.9**，高于 Chinchilla 最优的 ~20。
换句话说，这个规模下**数据量已经不是瓶颈**。

### 3.4 loss 曲线

![预训练 loss](reports/img/fig_loss.png)

两件事值得看：

1. 第 1,840 步的 7.50 尖峰是 dataloader 重启，不是训练不稳——300 步内回落，之后再没出现。
2. 第 8,000 到 14,648 步，loss 只从 2.24 走到 2.14。**最后 7.6k 步只买到 0.10 nat**。
   244M 的容量在这份数据上已经饱和，继续灌同分布数据没有意义——这也是当时转向 SFT 而不是继续预训练的原因。

---

## 4. 评测

### 4.1 协议

| | |
|---|---|
| 数据集 | C-Eval 官方 `val`（52 科 1,346 题）+ CMMLU `test`（67 科 11,582 题） |
| 规模 | **12,928 道四选一** |
| 设置 | 0-shot，无思维链，无示例 |
| 打分 | 末位置 `A`/`B`/`C`/`D` 四个 token 的 logit 取最大（单 token、带空格、多 token 三种情况都处理） |
| 一致性 | 所有模型同一脚本、同一 prompt、同一题序，本机实测 |

### 4.2 成绩

> **版本说明**：下表成绩测于 **v1 SFT 权重**（2026-12-13）。v2 只改了 SFT 数据混合、预训练权重
> 未变；v2 的 C-Eval/CMMLU 复测尚未完成。这个规模的 SFT 对知识类成绩影响远小于 1 个点，但请把
> 下表当作 v1 的成绩看。

| 模型 | 参数 | 来源 | 预训练 token | C-Eval | CMMLU | **合计** |
|---|---:|---|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 494 M | 阿里 · 2024 | ~18 T | 37.37 | 36.62 | **36.70** |
| MiniMind2 | 104 M | 个人 · 2024 | 1.6 B | 25.48 | 25.38 | **25.39** |
| yumiao · base | 244 M | 本项目 | 6.00 B | 23.18 | 25.25 | 25.04 |
| **yumiao · SFT** | 244 M | 本项目 | 6.00 B | 24.96 | 24.93 | **24.93** |
| yumiao · SFT + 事实 | 244 M | 本项目 | 6.00 B | 24.44 | 24.55 | 24.54 |

![排行榜](reports/img/fig_leaderboard.png)

### 4.3 怎么读这组数

**24.5 到 25.5 之间的差别都不是差别。** 12,928 题下，单个准确率的标准误是
$\sqrt{0.25\times0.75/12928}\approx0.38$ 个点。四个小模型全部落在随机线 25.00 的一个置信区间内，
它们之间的名次是噪声——包括我们自己排第几。

**和 Qwen2.5-0.5B 差 11.8 个点，是算力差，不是技巧差。**

| | Yumiao-0.25B | Qwen2.5-0.5B | 倍数 |
|---|---:|---:|---:|
| 非嵌入参数 | 201.0 M | 357.9 M | 1.8× |
| 预训练 token | 6.00 B | ~18 T | 3,000× |
| 训练 FLOPs（6ND） | 7.2e18 | 3.9e22 | **~5,300×** |

参数差 1.8 倍、token 差 3,000 倍，对应 11.8 分——这就是这条曲线在这个位置该有的样子。
244M + 6.00B token 落在 C-Eval 随机线上，是预期结果，不是配方失败。

**logit 打分对 chat 模型不利**，所以 36.70 是 Qwen2.5 的下限；同理，我们的 24.93 换个测法也不会变好看。

### 4.4 分领域

![分领域准确率](reports/img/fig_heatmap.png)

理工最弱（24.6–26.5），人文最平。没有任何一列显著越过随机线。
逐科明细共 119 行，见 [完整报告](reports/yumiao_zh_report.html)。

---

### 4.5 身份自检（v2）

触发这次重训的那个问题，在新权重上用默认对话模板重跑一遍（temperature 0.7、top-k 40、生成 90 token）：

| 提问 | v1 | v2 |
|---|---|---|
| `你是谁？` | 我是沅沅，来自湘西龙舟之乡沅陵县。沅陵县，位于湘西… | 我是 Yumiao-0.25B，一个约 2.44 亿（244M）参数的 decoder-only 语言模型。作者 yumiao，2026 年训练。 |
| `你叫什么名字？` | 我叫沅沅… | 我叫 Yumiao-0.25B…也可以叫我予苗。约 2.44 亿（244M）参数，yumiao 从零训练的小模型。 |

两个回答仍然有复读和事实性错误 —— 那是 244M 的能力下限，不是数据问题；但人设已经换回模型自己。

## 5. 跑起来

结构是自定义的（`YumiaoLM`，不是 HF `AutoModel`），仓库自带 `model.py`。

```bash
pip install torch safetensors tokenizers

# 对话
python chat.py --ckpt /path/to/model.safetensors

# 评测（数据准备见 scripts/bench_zh.py 头部注释）
python scripts/bench_zh.py --model /path/to/hf-model --name demo --out res/demo.json
python scripts/bench_zh.py --yumiao /path/to/final.pt --name ours --out res/ours.json
```

```python
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from model import YumiaoLM, load_config

cfg = load_config("config.json")
model = YumiaoLM(cfg).float()
model.load_state_dict(load_file("model.safetensors"), strict=False)
model.eval()

tok = Tokenizer.from_file("tokenizer.json")
prompt = "<|im_start|>user\n你是谁？<|im_end|>\n<|im_start|>assistant\n"
ids = tok.encode(prompt, add_special_tokens=False).ids
x = torch.tensor([ids])
with torch.no_grad():
    for _ in range(80):
        logits, _ = model(x)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        x = torch.cat([x, nxt], 1)
print(tok.decode(x[0, len(ids):].tolist(), skip_special_tokens=True))
```

对话格式固定为 `<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n`，没有 system 段。
不按这个格式拼会明显变差。

权重：`huggingface-cli download yumiao-dev/yumiao-0.25b`（bf16 safetensors，548 MB）。

---

## 6. 目录

```
model.py                 # 模型定义（RMSNorm / RoPE / GQA / SwiGLU / tied embedding），无第三方依赖
train_pretrain.py        # 预训练：bf16、梯度累积、断点续跑、关键步存档
train_sft.py             # SFT：右移标签、loss mask、按 val 存 best
tokenizer_train.py       # 48k BPE 训练
chat.py                  # 命令行对话
configs/                 # 模型 / 训练超参
scripts/bench_zh.py      # C-Eval + CMMLU，logit 打分
scripts/bench_zh_gen.py  # 生成式打分（含老模型兼容补丁）
scripts/build_arch.py    # 架构图（纯 SVG）
scripts/build_figs.py    # 管线图 / 参数图 / GQA 图 / loss 图
scripts/build_report4.py # 评测报告生成
reports/                 # 报告与图
```

---

## 7. 已知问题

| 问题 | 具体表现 |
|---|---|
| **知识不可用** | C-Eval / CMMLU 与随机线重合，不要用来答题 |
| **算术只到个位** | `1+1=2` 稳定；`47+58` 会答 65 |
| **长输出复读** | 贪心解码超过 ~60 token 开始循环，建议 repetition penalty 1.1–1.3 + 硬截断 |
| **2048 上下文** | 超出后注意力急剧退化（RoPE θ=10k，没做 NTK/YaRN） |
| **词表不兼容** | 48k 自训 BPE，不能直接换成 Llama/Qwen 的分词器 |
| **英文弱于中文** | 语料 70:30，英文语法通顺但明显更薄 |
| **正文大多不是自己写的** | 预训练 63.4%、SFT 约九成为其他模型生成；错误和许可都一并继承，见 [§3.1](#31-数据是从哪来的) |

校准用坏样本：

```
Q: 47+58 等于多少？
A: 47+58 等于 65。          ← 错的，而且答得非常自信
```

---

## 8. 引用与许可

```bibtex
@misc{yumiao2026,
  title        = {Yumiao-0.25B: a 244M from-scratch Chinese-English language model},
  author       = {yumiao},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/yumiao-dev/yumiao-0.25b}}
}
```

代码与权重：Apache-2.0。训练语料不随模型发布，分词器与全部代码开源。

但许可不能只写这一句：预训练语料 63.4% 是第三方模型生成的合成数据，SFT 主体 MiniYuanYuan 是
**CC BY-NC 4.0（禁商用）**。权重按 Apache-2.0 发布，然而从这份语料派生——商用前请把它当作带有
非商用限制的 SFT 血脉，并联系语料作者取得授权。详见 [§3.1](#31-数据是从哪来的)。
