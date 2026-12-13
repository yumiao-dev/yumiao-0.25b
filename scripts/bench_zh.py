"""中文基准统一评测：C-Eval + CMMLU，0-shot，选项 logit 打分。

与 bench_hf.py / bench_multi.py 同协议，只换题库为中文。

  python bench_zh.py --yumiao out/sft4/best.pt --name "yumiao-SFT" --out res/zh_sft4.json
  python bench_zh.py --model /mnt/workspace/models/Qwen-1_8B-Chat --name Qwen-1.8B --out res/zh_qwen.json

数据目录结构（--data /mnt/workspace/data）：
  ceval/**/val/*_val.csv    列：id,question,A,B,C,D,answer
  cmmlu/**/test/*.csv       列：Question,A,B,C,D,Answer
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

STEM = set("""advanced_mathematics college_mathematics college_physics college_chemistry
college_biology college_programming college_computer_network college_operating_system
college_compiler_principles college_algorithm computer_network operating_system
computer_architecture high_school_mathematics high_school_physics high_school_chemistry
high_school_biology middle_school_mathematics middle_school_physics middle_school_chemistry
middle_school_biology discrete_mathematics probability_and_statistics linear_algebra
electrical_engineer metrology_engineer""".split())
HUM = set("""chinese_language_and_literature art_studies professional_psychology
legal_professional modern_chinese contemporary_chinese_literature world_literature
logic chinese_history world_history philosophy""".split())
SOC = set("""civil_servant law marxism mao_zedong_thought deng_xiaoping_theory
business_administration marketing management education_science sociology
sports_science public_relations""".split())


def cat_of(subj):
    s = subj.replace("cmmlu/", "")
    if s in STEM:
        return "理工"
    if s in HUM:
        return "人文"
    if s in SOC:
        return "社科"
    return "其他"


def load_ceval(root):
    rows = []
    for p in sorted(glob.glob(os.path.join(root, "**", "val", "*_val.csv"),
                              recursive=True)):
        subj = os.path.basename(p).replace("_val.csv", "")
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                ch = [r.get(k, "") for k in "ABCD"]
                if not r.get("answer"):
                    continue
                rows.append({"src": "ceval/" + subj, "q": r["question"],
                             "ch": ch, "a": r["answer"].strip().upper()[:1]})
    return rows


def load_cmmlu(root):
    rows = []
    for p in sorted(glob.glob(os.path.join(root, "**", "test", "*.csv"),
                              recursive=True)):
        subj = os.path.basename(p)[:-4]
        if subj == "Agronomy":
            with open(p, encoding="utf-8") as f:
                rd = list(csv.reader(f))
            head = 1 if rd and not rd[0][0].strip().lower().startswith("question") else 0
            for line in rd[head:]:
                if len(line) < 6:
                    continue
                rows.append({"src": "cmmlu/" + subj, "q": line[0],
                             "ch": line[1:5], "a": line[5].strip().upper()[:1]})
            continue
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                q = r.get("Question") or r.get("question")
                a = r.get("Answer") or r.get("answer")
                ch = [r.get(k, "") for k in "ABCD"]
                if not q or not a:
                    continue
                rows.append({"src": "cmmlu/" + subj, "q": q, "ch": ch,
                             "a": str(a).strip().upper()[:1]})
    return rows


def build_body(r):
    opts = "".join("%s. %s\n" % (LETTERS[i], str(c).strip())
                   for i, c in enumerate(r["ch"]))
    return "%s\n%s" % (r["q"].strip(), opts)


def wrap_yumiao(body):
    return "%suser\n%s\n请只回答一个字母。%s\n%sassistant\n" % (
        IM_OPEN, body, IM_END, IM_OPEN)


def wrap_hf(tok, body, zh=True):
    user = body + "\n请只回答一个字母，不要解释。\n答案："
    if getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return user


def letter_ids(tok):
    bare, sp = {}, {}
    for L in LETTERS:
        e = tok.encode(L, add_special_tokens=False)
        if len(e) == 1:
            bare[L] = e[0]
        e2 = tok.encode(" " + L, add_special_tokens=False)
        if len(e2) == 1:
            sp[L] = e2[0]
    if len(bare) == 4:
        return bare
    if len(sp) == 4:
        return sp
    return {L: None for L in LETTERS}



def _shim():
    """给 2023-2024 的老 remote code 打兼容补丁（新版 transformers 删了这些 API）。"""
    import transformers
    if not hasattr(transformers, "DisjunctiveConstraint"):
        class _DC:
            def __init__(self, *a, **k):
                pass

            def __call__(self, *a, **k):
                return self
        transformers.DisjunctiveConstraint = _DC
    try:
        from transformers.cache_utils import DynamicCache
        if not hasattr(DynamicCache, "from_legacy_cache"):
            DynamicCache.from_legacy_cache = classmethod(
                lambda cls, pkv=None: cls())
        if not hasattr(DynamicCache, "from_batch_splits"):
            DynamicCache.from_batch_splits = classmethod(
                lambda cls, *a, **k: cls())
        if not hasattr(DynamicCache, "to_legacy_cache"):
            DynamicCache.to_legacy_cache = lambda self: None
    except Exception as e:
        print("shim warn", e)
    try:
        import transformers.utils.import_utils as iu
        if not hasattr(iu, "is_torch_fx_available"):
            iu.is_torch_fx_available = lambda: False
    except Exception:
        pass

def main():
    _shim()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--yumiao", default="")
    ap.add_argument("--name", default="")
    ap.add_argument("--data", default="/mnt/workspace/data")
    ap.add_argument("--bench", default="ceval,cmmlu")
    ap.add_argument("--out", default="/tmp/zh.json")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dtype", default="auto")
    args = ap.parse_args()
    name = args.name or os.path.basename((args.model or args.yumiao).rstrip("/"))

    rows = []
    if "ceval" in args.bench:
        rows += load_ceval(os.path.join(args.data, "ceval"))
    if "cmmlu" in args.bench:
        rows += load_cmmlu(os.path.join(args.data, "cmmlu"))
    if args.limit:
        rows = rows[:args.limit]
    print("[%s] items=%d %s" % (name, len(rows),
                                {k: sum(1 for r in rows if r["src"].startswith(k))
                                 for k in ("ceval", "cmmlu")}), flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.yumiao:
        sys.path.insert(0, "/mnt/workspace/yumiao")
        from model import YumiaoLM, load_config
        from tokenizers import Tokenizer
        cfg = load_config("/mnt/workspace/yumiao/configs/model_0.25b_amd.json")
        tk = Tokenizer.from_file("/mnt/workspace/yumiao/tokenizer/tokenizer.json")
        model = YumiaoLM(cfg).to(dev)
        ck = torch.load(args.yumiao, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck)
        model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd.items()},
                              strict=False)
        model.eval().to(torch.float32)
        eos = tk.token_to_id("<|eos|>")

        class _Out:
            __slots__ = ("logits",)

            def __init__(self, lg):
                self.logits = lg

        class _Wrap(torch.nn.Module):
            """把 (logits, loss) 适配成 HF 的 .logits；yumiao 不吃 attention_mask。"""

            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, input_ids, attention_mask=None):
                lg, _ = self.m(input_ids)
                return _Out(lg)

        model = _Wrap(model)
        args.bs = 1

        class TK:  # 适配 HF 接口
            pass
        hf_tok = None
        encode = lambda s: tk.encode(s, add_special_tokens=False).ids
        decode = lambda ids: tk.decode(ids, skip_special_tokens=True)
        lid = {}
        for L in LETTERS:
            for cand in (L, " " + L):
                e = encode(cand)
                if len(e) == 1:
                    lid[L] = e[0]
                    break
            else:
                lid[L] = None
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        kw = {}
        if args.dtype != "auto":
            kw["torch_dtype"] = getattr(torch, args.dtype)
        else:
            kw["torch_dtype"] = "auto"
        hf_tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        if hf_tok.pad_token is None:
            hf_tok.pad_token = hf_tok.eos_token or hf_tok.unk_token
        hf_tok.padding_side = "right"
        model = AutoModelForCausalLM.from_pretrained(
            args.model, trust_remote_code=True, low_cpu_mem_usage=True, **kw)
        model.eval().to(dev)
        encode = lambda s: hf_tok(s, add_special_tokens=False)["input_ids"]
        decode = lambda ids: hf_tok.decode(ids, skip_special_tokens=True)
        lid = letter_ids(hf_tok)
        print("[%s] dtype=%s letters=%s" % (name, model.dtype, lid), flush=True)

    items = []
    for i, r in enumerate(rows):
        body = build_body(r)
        txt = wrap_yumiao(body) if args.yumiao else wrap_hf(hf_tok, body)
        ids = encode(txt)
        if len(ids) > 1800:
            ids = ids[-1800:]
        items.append((len(ids), i, ids))
    items.sort()

    preds = [None] * len(rows)
    t0 = time.time()
    pad = (hf_tok.pad_token_id if hf_tok is not None else eos)

    def flush(batch):
        if not batch:
            return
        ml = max(len(x[2]) for x in batch)
        inp = torch.full((len(batch), ml), pad, dtype=torch.long, device=dev)
        am = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
        for j, (_, _, ids) in enumerate(batch):
            inp[j, :len(ids)] = torch.tensor(ids, device=dev)
            am[j, :len(ids)] = 1
        with torch.no_grad():
            lg = model(input_ids=inp, attention_mask=am).logits
        for j, (_, idx, ids) in enumerate(batch):
            v = lg[j, len(ids) - 1] if lg.shape[1] > 1 else lg[j, 0]
            sc = {}
            for L in LETTERS:
                t = lid[L]
                if t is None:
                    e = encode(L) or encode(" " + L)
                    sc[L] = float(sum(v[k].item() for k in e) / max(len(e), 1))
                else:
                    sc[L] = float(v[t].item())
            preds[idx] = max(sc, key=sc.get)
        batch.clear()

    batch = []
    for it in items:
        batch.append(it)
        if len(batch) >= args.bs:
            flush(batch)
            done = sum(1 for p in preds if p)
            if done % (args.bs * 10) < args.bs:
                print("[%s] %d/%d %.0fs" % (name, done, len(rows),
                                            time.time() - t0), flush=True)
    flush(batch)

    stat, agg = {}, {}
    for r, p in zip(rows, preds):
        ok = (p == r["a"])
        st = stat.setdefault(r["src"], [0, 0])
        st[0] += int(ok)
        st[1] += 1
        k = cat_of(r["src"])
        a = agg.setdefault(k, [0, 0])
        a[0] += int(ok)
        a[1] += 1
    tot = [sum(v[0] for v in stat.values()), sum(v[1] for v in stat.values())]
    res = {"name": name, "stat": stat, "cat": agg, "total": tot,
           "acc": round(100.0 * tot[0] / max(tot[1], 1), 2),
           "elapsed": round(time.time() - t0, 1)}
    json.dump(res, open(args.out, "w"), ensure_ascii=False, indent=1)
    print("\n==== %s  acc=%.2f%% (%d/%d)  %.0fs" %
          (name, res["acc"], tot[0], tot[1], res["elapsed"]))
    for k in sorted(agg):
        a = agg[k]
        print("  %s  %.1f%% (%d/%d)" % (k, 100.0 * a[0] / a[1], a[0], a[1]))
    for src in ("ceval", "cmmlu"):
        s = [v for k, v in stat.items() if k.startswith(src)]
        if s:
            print("  %s  %.2f%% (%d/%d)" % (src, 100.0 * sum(x[0] for x in s) /
                                            sum(x[1] for x in s),
                                            sum(x[0] for x in s), sum(x[1] for x in s)))


if __name__ == "__main__":
    main()
