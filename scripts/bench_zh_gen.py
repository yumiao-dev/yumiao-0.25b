"""中文基准 · 生成式打分：让模型自己说出答案字母，再解析。

为什么不用 logit：在 244M–1.8B 这一档，A/B/C/D 的 logit 排序几乎恒等于随机，
六个模型的 logit 成绩全落在 25%±0.5，没有区分度。生成式至少能测出「模型是否
真的在答题」。

数据：C-Eval val 全量 1346 + CMMLU 每 23 条取 1 条共 500（对所有模型同一批题）。
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time

import torch

LETTERS = "ABCD"
IM_OPEN, IM_END = "<|im_start|>", "<|im_end|>"


def _stub():
    """老 remote code 依赖的已删除 API 打桩。"""
    import types
    import transformers
    import transformers.utils.import_utils as iu

    if not hasattr(transformers, "DisjunctiveConstraint"):
        class _DC:
            def __init__(self, *a, **k):
                pass
        transformers.DisjunctiveConstraint = _DC
    if not hasattr(transformers, "BeamSearchScorer"):
        class _BS:
            def __init__(self, *a, **k):
                pass
        transformers.BeamSearchScorer = _BS
    if not hasattr(iu, "is_torch_fx_available"):
        iu.is_torch_fx_available = lambda: False
    import torch.nn as nn
    if not hasattr(nn.Module, "get_head_mask"):
        def _ghm(self, head_mask, num_hidden_layers, is_attention_chunked=False):
            if head_mask is not None:
                return head_mask
            return [None] * num_hidden_layers
        nn.Module.get_head_mask = _ghm
    try:
        from transformers.cache_utils import DynamicCache
        if not hasattr(DynamicCache, "from_legacy_cache"):
            DynamicCache.from_legacy_cache = classmethod(lambda cls, p=None: cls())
        if not hasattr(DynamicCache, "to_legacy_cache"):
            DynamicCache.to_legacy_cache = lambda self: None
    except Exception:
        pass
    # transformers_stream_generator：Qwen-1.8B 只为流式生成而 import，打桩即可
    if "transformers_stream_generator" not in sys.modules:
        pkg = types.ModuleType("transformers_stream_generator")
        pkg.__path__ = []
        main = types.ModuleType("transformers_stream_generator.main")

        class _M:
            pass
        main.NewGenerationMixin = _M
        main.StreamGenerationConfig = _M
        pkg.main = main
        pkg.TransformerStreamingGenerator = _M
        sys.modules["transformers_stream_generator"] = pkg
        sys.modules["transformers_stream_generator.main"] = main


def load_ceval(root):
    rows = []
    for p in sorted(glob.glob(os.path.join(root, "**", "val", "*_val.csv"),
                              recursive=True)):
        subj = os.path.basename(p).replace("_val.csv", "")
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if not r.get("answer"):
                    continue
                rows.append({"src": "ceval/" + subj, "q": r["question"],
                             "ch": [r.get(k, "") for k in "ABCD"],
                             "a": r["answer"].strip().upper()[:1]})
    return rows


def load_cmmlu(root, step=23, cap=500):
    out = []
    for p in sorted(glob.glob(os.path.join(root, "**", "test", "*.csv"),
                              recursive=True)):
        subj = os.path.basename(p)[:-4]
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                q = r.get("Question") or r.get("question")
                a = r.get("Answer") or r.get("answer")
                if not q or not a:
                    continue
                out.append({"src": "cmmlu/" + subj, "q": q,
                            "ch": [r.get(k, "") for k in "ABCD"],
                            "a": str(a).strip().upper()[:1]})
    return out[::step][:cap]


def body_of(r):
    opts = "".join("%s. %s\n" % (LETTERS[i], str(c).strip())
                   for i, c in enumerate(r["ch"]))
    return "%s\n%s" % (r["q"].strip(), opts)


def parse_letter(txt):
    t = txt.strip()
    for i, ch in enumerate(t):
        if ch in "ABCD":
            # 要求是独立字母：前后不是英文字母
            prev = t[i - 1] if i else " "
            nxt = t[i + 1] if i + 1 < len(t) else " "
            if not prev.isalpha() and not nxt.isalpha():
                return ch
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--yumiao", default="")
    ap.add_argument("--name", default="")
    ap.add_argument("--data", default="/mnt/workspace/data")
    ap.add_argument("--out", default="/tmp/gen.json")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--maxnew", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    _stub()
    name = args.name or os.path.basename((args.model or args.yumiao).rstrip("/"))

    rows = load_ceval(os.path.join(args.data, "ceval")) + \
        load_cmmlu(os.path.join(args.data, "cmmlu"))
    if args.limit:
        rows = rows[:args.limit]
    print("[%s] items=%d" % (name, len(rows)), flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.yumiao:
        sys.path.insert(0, "/mnt/workspace/yumiao")
        from model import YumiaoLM, load_config
        from tokenizers import Tokenizer
        cfg = load_config("/mnt/workspace/yumiao/configs/model_0.25b_amd.json")
        tk = Tokenizer.from_file("/mnt/workspace/yumiao/tokenizer/tokenizer.json")
        eos = tk.token_to_id("<|eos|>")
        m = YumiaoLM(cfg).to(dev).float()
        ck = torch.load(args.yumiao, map_location="cpu", weights_only=False)
        m.load_state_dict({k.replace("_orig_mod.", ""): v
                           for k, v in ck["model"].items()}, strict=False)
        m.eval()
        args.bs = 1

        def gen(prompt):
            ids = tk.encode(prompt, add_special_tokens=False).ids
            x = torch.tensor([ids], device=dev)
            with torch.no_grad():
                for _ in range(args.maxnew):
                    lg, _ = m(x)
                    t = lg[:, -1].argmax(-1, keepdim=True)
                    x = torch.cat([x, t], 1)
                    if t.item() == eos:
                        break
            return tk.decode(x[0, len(ids):].tolist(), skip_special_tokens=True)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token or tok.unk_token
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(
            args.model, trust_remote_code=True, torch_dtype="auto",
            low_cpu_mem_usage=True).eval().to(dev)
        # 老 remote code 不认 DynamicCache，关掉 KV cache 最省事
        model.config.use_cache = False
        try:
            model.generation_config.use_cache = False
        except Exception:
            pass

        def wrap(user):
            if getattr(tok, "chat_template", None):
                try:
                    return tok.apply_chat_template(
                        [{"role": "user", "content": user}],
                        tokenize=False, add_generation_prompt=True)
                except Exception:
                    pass
            # Qwen-1.8B / InternLM 这批 2023 模型没有 chat_template 字段，
            # 但词表里有 <|im_start|>，手动拼同样的格式
            try:
                ims = tok.convert_tokens_to_ids("<|im_start|>")
                if ims is not None and ims != getattr(tok, "unk_token_id", None):
                    return "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n" % user
            except Exception:
                pass
            return user

        def gen(prompt):
            user = wrap(prompt + "\n请只回答一个字母，不要解释。\n答案：")
            enc = tok(user, return_tensors="pt",
                      add_special_tokens=False).to(dev)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=args.maxnew,
                                     do_sample=False, use_cache=False,
                                     pad_token_id=tok.pad_token_id)
            return tok.decode(out[0, enc["input_ids"].shape[1]:],
                              skip_special_tokens=True)

    out, nok = [], 0
    t0 = time.time()
    for i, r in enumerate(rows):
        txt = gen(body_of(r))
        p = parse_letter(txt)
        ok = (p == r["a"])
        nok += int(ok)
        out.append({"src": r["src"], "gold": r["a"], "pred": p,
                    "txt": txt[:40], "ok": ok})
        if (i + 1) % 50 == 0:
            print("[%s] %d/%d acc=%.1f%% %.0fs" %
                  (name, i + 1, len(rows), 100.0 * nok / (i + 1),
                   time.time() - t0), flush=True)

    stat, cat = {}, {}
    for r, o in zip(rows, out):
        s = stat.setdefault(r["src"], [0, 0])
        s[0] += int(o["ok"])
        s[1] += 1
    for k in ("ceval", "cmmlu"):
        v = [x for kk, x in stat.items() if kk.startswith(k)]
        if v:
            cat[k] = [sum(x[0] for x in v), sum(x[1] for x in v)]
    res = {"name": name, "gen": True, "acc": round(100.0 * nok / len(rows), 2),
           "total": [nok, len(rows)], "stat": stat, "cat": cat,
           "elapsed": round(time.time() - t0, 1), "detail": out[:300]}
    json.dump(res, open(args.out, "w"), ensure_ascii=False, indent=1)
    print("\n==== %s gen-acc=%.2f%% (%d/%d) %.0fs" %
          (name, res["acc"], nok, len(rows), res["elapsed"]))
    for k, v in cat.items():
        print("  %s %.2f%% (%d/%d)" % (k, 100.0 * v[0] / v[1], v[0], v[1]))


if __name__ == "__main__":
    main()
