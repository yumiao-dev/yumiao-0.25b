import sys

import torch
from tokenizers import Tokenizer

from model import YumiaoLM, load_config

T = Tokenizer.from_file("tokenizer/tokenizer.json")
EOS = T.token_to_id("<|eos|>")
CFG = load_config("configs/model_0.25b_amd.json")

Q = [
    "介绍西瓜",
    "介绍美国",
    "1+1=几",
    "自行车有几个轮子？",
    "小汽车有几个轮子？",
    "空调是什么？",
    "屋里热怎么办？",
    "风扇是什么？",
    "一公里是多少米？",
    "有刷电机是什么？",
    "无刷电机是什么？",
]


def gen(m, q, n=90):
    s = "<|im_start|>user\n" + q
    s += "<|im_end|>\n<|im_start|>assistant\n"
    ids = T.encode(s, add_special_tokens=False).ids
    x = torch.tensor([ids], device="cuda")
    for _ in range(n):
        lg, _ = m(x[:, -CFG.max_seq_len:])
        t = lg[:, -1].argmax(-1, keepdim=True)
        x = torch.cat([x, t], 1)
        if t.item() == EOS:
            break
    o = T.decode(x[0, len(ids):].tolist(), skip_special_tokens=True)
    return o.strip()


if __name__ == "__main__":
    ck = sys.argv[1]
    c = torch.load(ck, map_location="cpu", weights_only=False)
    m = YumiaoLM(CFG).cuda()
    sd = {}
    for k, v in c["model"].items():
        sd[k.replace("_orig_mod.", "")] = v
    m.load_state_dict(sd, strict=False)
    m.eval()
    m = m.to(torch.float32)
    for q in Q:
        a = gen(m, q).replace("\n", " | ")[:200]
        print("Q " + q)
        print("A " + a)
        sys.stdout.flush()
