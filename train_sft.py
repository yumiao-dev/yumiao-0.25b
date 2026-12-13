"""
SFT 训练：只对 assistant 片段算 loss，prompt 部分置 -100。

不需要 attention mask 的原因：一律【右填充】+ 因果掩码，真实 token 只会看到
自己左侧的真实 token，pad 全在右边，天然不可见。这样省掉一份 [B,1,T,T] 的 mask，
24G 卡上能多塞两个样本。

用法：
  python train_sft.py --config configs/model_0.25b.json \
      --ckpt out/pretrain/latest.pt --data data/sft/out \
      --out out/sft --epochs 3 --micro-batch 8 --grad-accum 4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import YumiaoLM, load_config

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
ROLE_MAP = {"system": "system", "user": "user", "assistant": "assistant"}


class ChatDS(Dataset):
    def __init__(self, path, tok, seq_len, max_samples=None):
        self.rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))
        if max_samples:
            self.rows = self.rows[:max_samples]
        self.tok = tok
        self.seq_len = seq_len
        self.ids = {r: tok.token_to_id(f"<|{r}|>") for r in ("im_start", "im_end")}
        self.eos = tok.token_to_id("<|eos|>")

    def __len__(self):
        return len(self.rows)

    def _encode(self, msgs):
        """返回 input_ids 和等长 label（-100 表示不计 loss）。"""
        ids, labels = [], []
        for m in msgs:
            role = ROLE_MAP.get(m["role"])
            if role is None:
                continue
            head = self.tok.encode(f"{IM_START}{role}\n", add_special_tokens=False).ids
            body = self.tok.encode(m["content"], add_special_tokens=False).ids
            tail = self.tok.encode(f"{IM_END}\n", add_special_tokens=False).ids
            ids += head + body + tail
            # "loss": false 的 assistant 轮不计 loss（负样本里首轮错答只给上下文，
            # 只让最后一轮纠偏/补全参与梯度），参考 MiniYuanYuan 的做法。
            if role == "assistant" and m.get("loss", True):
                labels += [-100] * len(head) + body + tail
            else:
                labels += [-100] * (len(head) + len(body) + len(tail))
        return ids[: self.seq_len], labels[: self.seq_len]

    def __getitem__(self, i):
        ids, labels = self._encode(self.rows[i]["messages"])
        if len(ids) < 2:
            ids, labels = [self.eos, self.eos], [-100, -100]
        # forward 不做 shift（与预训练一致，预训练在数据层做 arr[:,1:]）：
        # 这里必须右移一位，输入 t 预测 t+1，否则模型退化成「复制输入」。
        return torch.tensor(ids[:-1]), torch.tensor(labels[1:])


def collate(batch, pad_id, seq_len):
    L = max(len(x[0]) for x in batch)
    B = len(batch)
    x = torch.full((B, L), pad_id, dtype=torch.long)
    y = torch.full((B, L), -100, dtype=torch.long)
    for i, (ids, lab) in enumerate(batch):
        x[i, : len(ids)] = ids
        y[i, : len(lab)] = lab
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/model_0.25b.json")
    ap.add_argument("--ckpt", default=None, help="预训练权重，不传则随机初始化")
    ap.add_argument("--data", default="data/sft/out")
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--out", default="out/sft")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    from tokenizers import Tokenizer

    cfg = load_config(args.config)
    raw = json.load(open(args.config, encoding="utf-8"))
    tcfg = raw.get("train", {})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    tok = Tokenizer.from_file(args.tokenizer)
    if tok.get_vocab_size() != cfg.vocab_size:
        raise SystemExit(f"词表 {tok.get_vocab_size()} != 配置 vocab_size {cfg.vocab_size}，改配置")

    model = YumiaoLM(cfg).to(device)
    model.grad_checkpointing = args.micro_batch >= 96
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck)
        sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"load ckpt: missing={len(missing)} unexpected={len(unexpected)}")

    tr = ChatDS(os.path.join(args.data, "train.jsonl"), tok, cfg.max_seq_len, args.max_samples)
    va_path = os.path.join(args.data, "val.jsonl")
    va = ChatDS(va_path, tok, cfg.max_seq_len) if os.path.exists(va_path) else None
    pad_id = tok.token_to_id("<|pad|>") or 0
    print(f"train {len(tr)}  val {len(va) if va else 0}  params {model.num_params()/1e6:.1f}M")

    dl = DataLoader(tr, batch_size=args.micro_batch, shuffle=True, num_workers=0,
                    collate_fn=lambda b: collate(b, pad_id, cfg.max_seq_len))
    # 注意：step 统计的是【优化器更新次数】，不是 microbatch 次数
    steps_per_epoch = len(dl)
    total_steps = max(1, int(steps_per_epoch * args.epochs // args.grad_accum))

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    warmup = max(50, int(total_steps * 0.03))
    dtype = torch.bfloat16 if tcfg.get("dtype", "bf16") == "bf16" else torch.float16

    def evaluate():
        if not va:
            return None
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(va), args.micro_batch):
                batch = [va[j] for j in range(i, min(i + args.micro_batch, len(va)))]
                x, y = collate(batch, pad_id, cfg.max_seq_len)
                x, y = x.to(device), y.to(device)
                with torch.autocast("cuda" if device == "cuda" else "cpu", dtype=dtype,
                                    enabled=(device == "cuda")):
                    _, loss = model(x, y)
                tot += float(loss)
                n += 1
        model.train()
        return tot / max(n, 1)

    step, best = 0, 1e9
    if args.resume and os.path.exists(args.resume):
        r = torch.load(args.resume, map_location="cpu", weights_only=False)
        sd = r.get("model", {})
        sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
        model.load_state_dict(sd, strict=False)
        if r.get("opt"):
            opt.load_state_dict(r["opt"])
        step = int(r.get("step", 0))
        best = float(r.get("val_loss", 1e9))
        print(f"resume {args.resume}: step {step}/{total_steps}", flush=True)
    skip = step * args.grad_accum  # 粗糙跳过：数据每 epoch 都 shuffle，近似即可
    t0 = time.time()
    model.train()
    opt.zero_grad(set_to_none=True)
    for epoch in range(math.ceil(args.epochs)):
        for bi, (x, y) in enumerate(dl):
            if skip > 0:
                skip -= 1
                continue
            if step >= total_steps:
                break
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda" if device == "cuda" else "cpu", dtype=dtype,
                                enabled=(device == "cuda")):
                _, loss = model(x, y)
            (loss / args.grad_accum).backward()

            if (bi + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                # 线性 warmup + cosine 衰减
                if step < warmup:
                    lr = args.lr * (step + 1) / warmup
                else:
                    p = (step - warmup) / max(total_steps - warmup, 1)
                    lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))
                for g in opt.param_groups:
                    g["lr"] = lr
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1

                if step % 20 == 0 or step >= total_steps:
                    print(f"ep{epoch} step {step}/{total_steps} loss {loss.item():.4f} "
                          f"lr {lr:.2e} {(time.time()-t0)/60:.1f}min", flush=True)

                if step % 200 == 0 or step >= total_steps:
                    v = evaluate()
                    if v is not None:
                        print(f"  [val] step {step} loss {v:.4f}", flush=True)
                        if v < best:
                            best = v
                            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__,
                                        "step": step, "val_loss": v},
                                       os.path.join(args.out, "best.pt"))
                    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": step,
                                "opt": opt.state_dict(), "val_loss": best},
                               os.path.join(args.out, "latest.pt"))

    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": step},
               os.path.join(args.out, "final.pt"))
    print(f"done. best val {best:.4f}  -> {args.out}")


if __name__ == "__main__":
    main()
