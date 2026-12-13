"""最小推理示例：加载权重 -> 拼 chat 模板 -> 生成。不依赖 transformers。

用法：
  python chat.py --ckpt out/sft/best.pt --tokenizer tokenizer/tokenizer.json \
      --prompt "你是谁"
  python chat.py --ckpt ... --prompt "你能联网吗" --system "你是一个简洁的助手" --temp 0.7
"""
from __future__ import annotations

import argparse

import torch
from tokenizers import Tokenizer

from model import YumiaoLM, ModelConfig, load_config

IM_START, IM_END = "<|im_start|>", "<|im_end|>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--system", default=None)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["cfg"]) if isinstance(ck.get("cfg"), dict) else load_config("configs/model_0.25b.json")
    model = YumiaoLM(cfg).to(device)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
    model.load_state_dict(sd, strict=False)
    model.eval()
    model = model.to(torch.bfloat16 if device == "cuda" else torch.float32)

    tok = Tokenizer.from_file(args.tokenizer)
    parts = []
    if args.system:
        parts.append(f"{IM_START}system\n{args.system}{IM_END}\n")
    parts.append(f"{IM_START}user\n{args.prompt}{IM_END}\n{IM_START}assistant\n")
    ids = tok.encode("".join(parts), add_special_tokens=False).ids
    x = torch.tensor([ids], device=device)

    with torch.no_grad():
        out = model.generate(x, max_new_tokens=args.max_new, temperature=args.temp,
                             top_k=args.top_k, eos_id=tok.token_to_id("<|eos|>"))
    text = tok.decode(out[0, len(ids):].tolist(), skip_special_tokens=True)
    print(text.strip())


if __name__ == "__main__":
    main()
