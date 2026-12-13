# Yumiao-0.25B

一个 **244M 参数、从零训练**的中英双语小模型：自己训分词器、自己写 attention、自己在单卡上跑完预训练和 SFT。

不是"调个 Llama 换个壳"，整条链路都是自己搭的：数据 → BPE → 预训练 → SFT → 评测 → 报告。

```
244M 参数  ·  24 层  ·  d_model 896  ·  GQA 14Q/2KV  ·  SwiGLU 2432  ·  vocab 48k  ·  ctx 2048
5.77B 预训练 token  ·  42.7 小时单卡  ·  SFT 175,833 条  ·  val loss 1.6875
```

**先说结论**：这是个"跑通了全流程"的教学级模型，不是能用的助手。C-Eval 24.96% / CMMLU 24.93%，
四选一随机线 25%——<b>知识题等于瞎猜</b>。能答"中国的首都是北京"，但做不了任何正经任务。

---

## 它到底行不行

| 问题 | 回答 |
|---|---|
| 你是谁？ | 我是 Yumiao-0.25B，一个 2.44 亿参数的小语言模型。 ✓ |
| 中国的首都是哪里？ | 中国首都是北京，北京是首都，也是中国最大的城市之一。 ✓ |
| 1+1 等于几？ | 1+1=2 ✓（但接着会自己往下编 1+2=3、1+3=5） |
| 47+58 等于多少？ | 65 ✗ |
| 用三点介绍你自己 | 复读、跑题 ✗ |

## 中文基准实测

同一脚本、同一批 12,928 题（C-Eval 1,346 + CMMLU 11,582），0-shot，选项 logit 打分：

| 模型 | 参数 | 来源 | 预训练 token | C-Eval | CMMLU | 合计 |
|---|---:|---|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 494M | 阿里 2024 | ~18T | 37.37 | 36.62 | **36.70** |
| MiniMind2 | 104M | 个人 2024 | 1.6B | 25.48 | 25.38 | 25.39 |
| yumiao base | 244M | 本项目 | 5.8B | 23.18 | 25.25 | 25.04 |
| **yumiao SFT** | 244M | 本项目 | 5.8B | **24.96** | **24.93** | **24.93** |
| yumiao SFT+事实 | 244M | 本项目 | 5.8B | 24.44 | 24.55 | 24.54 |

![排行榜](reports/img/fig_leaderboard.png)

参数只差 2 倍（244M vs 494M），分数差 **11.8 个点**；token 差 **约 3,000 倍**。
在这条曲线的前半段，加参数没用，加数据才有用——6B token 只够学会"说人话"，不够"记住事"。

完整报告：[`reports/yumiao_zh_report.html`](reports/yumiao_zh_report.html)

![架构](reports/img/fig0_architecture.png)

## 目录

```
model.py              # 模型定义（RMSNorm/RoPE/GQA/SwiGLU/tied embedding），无第三方依赖
train_pretrain.py     # 预训练：bf16、梯度累积、断点续跑、关键步存档
train_sft.py          # SFT：右移标签、loss mask、按 val 存 best
tokenizer_train.py    # 48k BPE 训练
chat.py               # 命令行对话
configs/              # 模型/训练超参
scripts/bench_zh.py   # C-Eval + CMMLU，logit 打分
scripts/bench_zh_gen.py  # 同上，生成式打分（含老模型兼容补丁）
scripts/build_arch.py    # 架构图（纯 SVG）
scripts/build_report4.py # 评测报告生成
reports/              # 报告与图
```

## 跑起来

```bash
pip install torch tokenizers safetensors

# 推理
python chat.py --ckpt /path/to/model.safetensors

# 评测（需要 C-Eval / CMMLU 数据，见 scripts/bench_zh.py 头部注释）
python scripts/bench_zh.py --model /path/to/hf-model --name demo --out res/demo.json
python scripts/bench_zh.py --yumiao /path/to/final.pt --name ours --out res/ours.json
```

权重直接下：`huggingface-cli download yumiao-dev/yumiao-0.25b`（bf16 safetensors，548MB）。

## 踩过的坑（写下来免得再踩）

1. **SFT 标签没右移**：`YumiaoLM.forward` 不做 shift，预训练在数据层 `arr[:,1:]` 移过，
   SFT 忘了 → 变成"预测自己"的恒等任务，loss 秒到 0.0001，输出只会复读"原始原始"。
   修完 loss 从 2.95 正常降到 1.87。
2. **bf16 的 checkpoint 不是权重问题**：本地复现时用了另一份 tokenizer.json，
   中文全变乱码，误判成模型坏了。词表 md5 对一下就好。
3. **魔搭实例没有公网**：GitHub raw / HF 全不通，只有 modelscope 和 hf-mirror。
   传文件走"HF 公开仓 → hf-mirror 拉取"这条路。

## 许可

Apache-2.0。训练数据不随仓库发布。
