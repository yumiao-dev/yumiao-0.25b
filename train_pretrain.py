"""
0.25B 预训练主脚本。单卡可跑，CUDA / ROCm 通用。

显存与吞吐（实测参考，bf16 + 梯度检查点）：
  24GB（A10/L4）  micro_batch 8  × 2048 × accum 16  ≈ 262k tok/step，约 6~9k tok/s
  MI300X 192GB    micro_batch 48 × 2048 × accum 4   ≈ 393k tok/step，约 60~90k tok/s

8B token 账：
  MI300X  约 30~40 小时（免费额度 100h 够，但要分两次续）
  24GB    约 300 小时 —— 免费 24G 额度撑不住，只能用来调试/跑通

用法：
  # 先跑通（100 步）
  python train_pretrain.py --config configs/model_0.25b.json --data data/bin --max-steps 100

  # 正式
  python train_pretrain.py --config configs/model_0.25b.json --data data/bin \
      --out out/pretrain --micro-batch 48 --grad-accum 4
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import signal
import time

import numpy as np
import torch

from model import YumiaoLM, load_config


_STOP = {"flag": False}


def _on_term(signum, frame):
    _STOP["flag"] = True
    print(f"[signal {signum}] 收到停止信号，本步结束后保存并退出", flush=True)


def _save_ckpt(ck, out_dir, step, archive=True):
    """原子写 latest.pt；归档用硬链接，零额外 IO。只保留最近 2 个归档。"""
    tmp = os.path.join(out_dir, "latest.pt.tmp")
    torch.save(ck, tmp)
    latest = os.path.join(out_dir, "latest.pt")
    os.replace(tmp, latest)
    if archive:
        dst = os.path.join(out_dir, f"step_{step:06d}.pt")
        try:
            if os.path.exists(dst):
                os.remove(dst)
            os.link(latest, dst)
        except OSError:
            try:
                torch.save(ck, dst)
            except OSError:
                pass
        arch = sorted(glob.glob(os.path.join(out_dir, "step_*.pt")))
        for q in arch[:-2]:
            try:
                os.remove(q)
            except OSError:
                pass
    print(f"  saved step {step} -> latest.pt", flush=True)
    # 轻量进度文件：续训时读它，不用加载 2.8G 的 ckpt
    try:
        with open(os.path.join(out_dir, "progress.json"), "w", encoding="utf-8") as f:
            json.dump({"step": step, "tokens": ck["tokens_seen"],
                       "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    except OSError:
        pass


def _save_key(ck, out_dir, step, loss, kind="drop", phase="after"):
    """保存单个关键节点。

    phase="before"：在 _save_ckpt 之前调用，硬链接当前的 latest.pt —— 那是「突变前」的状态。
    phase="after" ：在 _save_ckpt 之后调用，硬链接刚写的 latest.pt —— 那是「突变后」的状态。

    文件名 key_ 前缀，`step_*.pt` 的归档清理匹配不到，天然不会被删。
    """
    dst = os.path.join(out_dir, f"key_{kind}_{phase}_step_{step:06d}_l{loss:.2f}.pt")
    ok = False
    try:
        if os.path.exists(dst):
            os.remove(dst)
        os.link(os.path.join(out_dir, "latest.pt"), dst)
        ok = True
    except OSError:
        if ck is not None:
            try:
                torch.save(ck, dst)
                ok = True
            except OSError:
                pass
    if ok:
        print(f"  [KEY] {kind}/{phase}  step {step}  loss {loss:.2f}"
              f"  -> {os.path.basename(dst)}", flush=True)
    return dst if ok else None


def _latest_step(out_dir):
    """读 progress.json 里的 step，用来标注「突变前」那个节点到底是多少步的权重。"""
    try:
        with open(os.path.join(out_dir, "progress.json"), encoding="utf-8") as f:
            return int(json.load(f).get("step", 0)) or None
    except (OSError, ValueError):
        return None


def _prune_keys(out_dir, keep_events=2):
    """按事件 step 成组清理：每次突变有 before+after 两个文件，保留最近 keep_events 次。"""
    groups = {}
    for f in glob.glob(os.path.join(out_dir, "key_*.pt")):
        m = re.search(r"_step_(\d{6})_", os.path.basename(f))
        if m:
            groups.setdefault(int(m.group(1)), []).append(f)
    for st in sorted(groups)[:-keep_events]:
        for f in groups[st]:
            try:
                os.remove(f)
            except OSError:
                pass


class TokenSampler:
    """按权重从多个 .bin 流里取连续 token 段。

    每条流切成 n 条平行轨道，取段时轮转轨道，使同一个 batch 内的序列来自
    相距很远的多个位置。原实现是单指针顺序推进，导致一个 batch 的 40 条
    全是相邻文本（约 8 万 token 连成一片），主题单一、梯度偏斜。
    """

    def __init__(self, data_dir: str, weights: dict[str, float], seq_len: int,
                 device, lanes: int = 40):
        self.seq_len = seq_len
        self.device = device
        self.lanes = max(1, int(lanes))
        meta = json.load(open(os.path.join(data_dir, "meta.json"), encoding="utf-8"))
        np_dtype = np.uint16 if meta["dtype"] == "uint16" else np.uint32
        self.streams = {}
        for name, w in weights.items():
            if w <= 0:
                continue
            srcs = meta.get("streams") or meta["sources"]
            info = srcs.get(name)
            if not info:
                raise SystemExit(f"meta.json 里没有来源 {name}，可用：{list(srcs)}")
            arr = np.memmap(os.path.join(data_dir, info["file"]), dtype=np_dtype, mode="r")
            L = len(arr)
            n = max(1, min(self.lanes, L // max(seq_len * 2, 1)))
            pos = [(L * i) // n for i in range(n)]
            self.streams[name] = {"arr": arr, "weight": w, "pos": pos,
                                  "lane": 0, "n": n, "len": L}
        if not self.streams:
            raise SystemExit("没有可用来源")
        tot = sum(s["weight"] for s in self.streams.values())
        for s in self.streams.values():
            s["weight"] /= tot
        self.names = list(self.streams)

    def _pick(self, rng):
        r = rng.random()
        acc = 0.0
        for n in self.names:
            acc += self.streams[n]["weight"]
            if r <= acc:
                return n
        return self.names[-1]

    def _take(self, s):
        i = s["lane"] % s["n"]
        s["lane"] += 1
        start = s["pos"][i]
        if start + self.seq_len + 1 > s["len"]:
            start = (s["len"] * i) // s["n"]
            if start + self.seq_len + 1 > s["len"]:
                start = 0
        seg = s["arr"][start:start + self.seq_len + 1].astype(np.int64)
        s["pos"][i] = start + self.seq_len
        if len(seg) < self.seq_len + 1:
            seg = s["arr"][: self.seq_len + 1].astype(np.int64)
        return seg

    def batch(self, micro_batch: int):
        chunks = [self._take(self.streams[self._pick(np.random)])
                  for _ in range(micro_batch)]
        arr = np.stack(chunks)
        x = torch.from_numpy(arr[:, :-1]).to(self.device, non_blocking=True)
        y = torch.from_numpy(arr[:, 1:]).to(self.device, non_blocking=True)
        return x, y

    def state(self):
        return {n: {"pos": list(s["pos"]), "lane": int(s["lane"])}
                for n, s in self.streams.items()}

    def load_state(self, st):
        for n, s in self.streams.items():
            v = (st or {}).get(n)
            if v is None:
                continue
            if isinstance(v, dict):
                p = list(v.get("pos") or [])
                s["pos"] = (p + list(s["pos"]))[: s["n"]]
                s["lane"] = int(v.get("lane", 0))
            else:
                # 旧格式：单个 int 指针。第一条轨道续上，其余按轨道均匀铺开
                s["pos"] = [int(v)] + [(s["len"] * i) // s["n"] for i in range(1, s["n"])]


def lr_at(step: int, total: int, base_lr: float, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    p = (step - warmup) / max(total - warmup, 1)
    p = min(max(p, 0.0), 1.0)
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/model_0.25b.json")
    ap.add_argument("--data", default="data/bin")
    ap.add_argument("--out", default="out/pretrain")
    ap.add_argument("--micro-batch", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--lanes", type=int, default=40, help="每条流的平行轨道数")
    ap.add_argument("--weights", default="zh=5.6,en=2.4",
                    help="中英 7:3，其中 1B/8B 来自蒸馏")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    raw = json.load(open(args.config, encoding="utf-8"))
    tcfg = raw.get("train", {})

    device = "cuda" if torch.cuda.is_available() else "cpu"
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    micro = args.micro_batch or tcfg.get("micro_batch", 8)
    accum = args.grad_accum or max(1, tcfg.get("tokens_per_step", 262144) // (micro * cfg.max_seq_len))
    total_tokens = tcfg.get("total_tokens", 8_000_000_000)
    tokens_per_step = micro * accum * cfg.max_seq_len
    total_steps = args.max_steps or int(total_tokens // tokens_per_step)
    base_lr = tcfg.get("lr", 6e-4)
    warmup = tcfg.get("warmup_steps", 2000)
    min_ratio = tcfg.get("min_lr_ratio", 0.1)
    grad_clip = tcfg.get("grad_clip", 1.0)
    wd = tcfg.get("weight_decay", 0.1)
    # loss 突变保护：涨跌 >= 阈值就成对存「突变前 / 突变后」两个节点，
    # 最少间隔 key_gap 步，最多保留最近 key_events 次突变
    key_drop = float(tcfg.get("key_drop", 1.5))
    key_rise = float(tcfg.get("key_rise", 1.5))
    key_gap = int(tcfg.get("key_gap", 300))
    key_events = int(tcfg.get("key_events", 2))
    loss_hist: list[float] = []
    last_key_step = -10 ** 9

    weights = {}
    for kv in args.weights.split(","):
        k, v = kv.split("=")
        weights[k.strip()] = float(v)

    model = YumiaoLM(cfg).to(device)
    model.grad_checkpointing = bool(tcfg.get("grad_checkpointing", True))
    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=base_lr, betas=(tcfg.get("beta1", 0.9), tcfg.get("beta2", 0.95)), eps=1e-8,
        fused=(device == "cuda"),
    )

    sampler = TokenSampler(args.data, weights, cfg.max_seq_len, device, lanes=args.lanes)
    step, tokens_seen = 0, 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        old = ck.get("cfg") or {}
        if old.get("n_layer") and int(old["n_layer"]) != int(cfg.n_layer):
            raise SystemExit(
                f"[resume 拒绝] ckpt 结构不匹配：ckpt n_layer={old['n_layer']} / "
                f"d_model={old.get('d_model')}，当前 n_layer={cfg.n_layer} / d_model={cfg.d_model}。\n"
                f"  该 ckpt 不是本模型产出的，请删除 {args.resume} 或换 --out 目录。")
        try:
            model.load_state_dict(ck["model"])
        except RuntimeError as e:
            raise SystemExit(f"[resume 拒绝] ckpt 参数不匹配：{str(e)[:300]}")
        opt.load_state_dict(ck["opt"])
        step, tokens_seen = ck["step"], ck["tokens_seen"]
        sampler.load_state(ck.get("src_pos") or {})
        print(f"resumed from step {step}, tokens {tokens_seen/1e9:.3f}B")

    print(f"device={device}  params={model.num_params()/1e6:.1f}M  "
          f"steps={total_steps}  tok/step={tokens_per_step}  accum={accum}  micro={micro}")
    if device == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")

    dtype = torch.bfloat16 if tcfg.get("dtype", "bf16") == "bf16" else torch.float16
    log_path = os.path.join(args.out, "train_log.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("step,tokens,lr,loss,grad_norm,tok_s,elapsed_h\n")

    t0 = time.time()
    last_log, last_tok = time.time(), tokens_seen
    model.train()
    while step < total_steps:
        lr = lr_at(step, total_steps, base_lr, warmup, min_ratio)
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(accum):
            x, y = sampler.batch(micro)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                dtype=dtype, enabled=(device == "cuda")):
                _, loss = model(x, y)
            (loss / accum).backward()
            loss_acc += loss.item() / accum

        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        step += 1
        tokens_seen += tokens_per_step

        if step % tcfg.get("log_every", 20) == 0 or step == 1:
            now = time.time()
            tps = (tokens_seen - last_tok) / max(now - last_log, 1e-6)
            last_log, last_tok = now, tokens_seen
            eta_h = (total_steps - step) * tokens_per_step / max(tps, 1) / 3600
            print(f"step {step}/{total_steps}  loss {loss_acc:.4f}  lr {lr:.2e}  "
                  f"gn {float(gn):.2f}  {tps/1e3:.1f}k tok/s  eta {eta_h:.1f}h", flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{step},{tokens_seen},{lr:.6e},{loss_acc:.4f},{float(gn):.4f},"
                        f"{tps:.0f},{(now-t0)/3600:.3f}\n")

            # ---- loss 剧烈变化检测（双向）：与最近 500 步基线比（取前 50 个记录点，避开最近 50 步）----
            loss_hist.append(loss_acc)
            if len(loss_hist) >= 60 and step - last_key_step >= key_gap:
                base = sum(loss_hist[-55:-5]) / 50.0
                delta = base - loss_acc          # 正数=降，负数=升
                ck_k = {
                    "model": model.state_dict(), "opt": opt.state_dict(),
                    "step": step, "tokens_seen": tokens_seen, "cfg": cfg.__dict__,
                    "src_pos": sampler.state(),
                }
                if delta >= key_drop or -delta >= key_rise:
                    kind = "drop" if delta >= key_drop else "rise"
                    # 1) 先保「突变前」：此刻 latest.pt 还是上一次 save 的状态
                    before_step = _latest_step(args.out)
                    f_before = _save_key(None, args.out, step, base, kind=kind, phase="before")
                    # 2) 把「突变后」的当前状态落 latest
                    _save_ckpt(ck_k, args.out, step, archive=False)
                    # 3) 链接成「突变后」节点，再成组清理旧事件
                    f_after = _save_key(ck_k, args.out, step, loss_acc, kind=kind, phase="after")
                    _prune_keys(args.out, key_events)
                    try:
                        with open(os.path.join(args.out, "key_events.jsonl"), "a",
                                  encoding="utf-8") as fe:
                            fe.write(json.dumps({
                                "step": step, "kind": kind,
                                "loss_before": round(base, 4),
                                "loss_after": round(loss_acc, 4),
                                "delta": round(base - loss_acc, 4),
                                "before_ckpt_step": before_step,
                                "before": os.path.basename(f_before) if f_before else None,
                                "after": os.path.basename(f_after) if f_after else None,
                                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                            }, ensure_ascii=False) + "\n")
                    except OSError:
                        pass
                    last_key_step = step
                    loss_hist.clear()   # 基线已失效，重新累积，避免连续误报

        if _STOP["flag"] or step % tcfg.get("save_every", 1000) == 0 or step == total_steps:
            ck = {
                "model": model.state_dict(), "opt": opt.state_dict(),
                "step": step, "tokens_seen": tokens_seen, "cfg": cfg.__dict__,
                "src_pos": sampler.state(),
            }
            _save_ckpt(ck, args.out, step,
                       archive=(step % 200 == 0 or step == total_steps or _STOP["flag"]))
            if _STOP["flag"]:
                print(f"已按信号停止，续训: --resume {os.path.join(args.out,'latest.pt')}", flush=True)
                return

    print(f"done in {(time.time()-t0)/3600:.2f}h, tokens {tokens_seen/1e9:.3f}B")


if __name__ == "__main__":
    main()
