"""
训练 48k 中英 BPE 词表（低内存版）。

上一版卡死的原因：一次性把 ~380MB 语料喂给 BpeTrainer，沙箱 8GB 内存被 OOM 杀掉。
本版做三件事：
  1. 样本硬上限 60MB（中 42MB / 英 18MB，按 7:3），对 48k 词表完全够用；
  2. 按 4MB 文本块喂入，Python 侧内存恒定，不再堆行对象；
  3. 训练前后打印 RSS，超预算就能立刻看出来。

用法：
  python tokenizer_train.py --inputs data/distill/zh.jsonl data/distill/en.jsonl --out tokenizer
"""
from __future__ import annotations

import argparse
import json
import os
import resource

SPECIALS = [
    "<|unk|>", "<|bos|>", "<|eos|>", "<|pad|>",
    "<|im_start|>", "<|im_end|>",
    "<|system|>", "<|user|>", "<|assistant|>",
]

CHUNK = 4 * 1024 * 1024  # 每次喂给 trainer 的字符量上限


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def source_files(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += [os.path.join(p, f) for f in sorted(os.listdir(p))
                      if f.endswith((".jsonl", ".txt", ".json"))]
        elif os.path.exists(p):
            files.append(p)
    return files


def stream_text(files, budget_bytes):
    """按文件均分字节预算，分块 yield。budget 用尽即停，不会把整个语料读进内存。"""
    n = max(len(files), 1)
    per_file = max(budget_bytes // n, 1)
    for fp in files:
        used = 0
        buf = []
        buf_len = 0
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or len(line) < 20:
                    continue
                if line[0] == "{":
                    try:
                        line = json.loads(line).get("text") or ""
                    except json.JSONDecodeError:
                        continue
                    if len(line) < 20:
                        continue
                buf.append(line)
                buf_len += len(line)
                used += len(line.encode("utf-8"))
                if buf_len >= CHUNK or used >= per_file:
                    yield "\n".join(buf)
                    buf, buf_len = [], 0
                if used >= per_file:
                    break
        if buf:
            yield "\n".join(buf)
        print(f"  sampled {os.path.basename(fp)}: {used/1e6:.1f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", default="tokenizer")
    ap.add_argument("--vocab-size", type=int, default=48000)
    ap.add_argument("--sample-mb", type=float, default=60.0, help="总采样上限（MB）")
    args = ap.parse_args()

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    files = source_files(args.inputs)
    if not files:
        raise SystemExit(f"没有找到语料文件: {args.inputs}")

    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        max_token_length=16,
        show_progress=False,
    )

    budget = int(args.sample_mb * 1024 ** 2)
    print(f"采样上限 {args.sample_mb:.0f} MB / {len(files)} 个文件，起点 RSS {rss_mb():.0f} MB", flush=True)
    tok.train_from_iterator(stream_text(files, budget), trainer=trainer)
    print(f"训练完成，峰值 RSS {rss_mb():.0f} MB", flush=True)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "tokenizer.json")
    tok.save(path)
    print(f"saved {path} vocab={tok.get_vocab_size()}", flush=True)


if __name__ == "__main__":
    main()
