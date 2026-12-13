import torch
from tokenizers import Tokenizer
from model import YumiaoLM, load_config

T = Tokenizer.from_file("tokenizer/tokenizer.json")
EOS = T.token_to_id("<|eos|>")
CFG = load_config("configs/model_0.25b_amd.json")

Q = [
    "把「苹果」翻译成英文。",
    "abandon 是什么意思？",
    "用英语说「我喜欢读书」。",
    "cheap 的反义词是什么？",
    "13 乘 17 等于多少？",
    "长方形长8厘米宽5厘米，面积多少？",
    "47 加 58 等于多少？",
    "100 减 37 等于多少？",
    "中国的首都是哪里？",
    "水的化学式是什么？",
    "太阳从哪个方向升起？",
    "一年有几个月？",
    "你是谁？",
    "用三点介绍你自己。",
]


def run(ck, n=100):
    c = torch.load(ck, map_location="cpu",
                    weights_only=False)
    m = YumiaoLM(CFG).cuda()
    sd = {}
    for k, v in c["model"].items():
        sd[k.replace("_orig_mod.", "")] = v
    m.load_state_dict(sd, strict=False)
    m.eval()
    m = m.to(torch.float32)
    res = []
    for q in Q:
        s = "<|im_start|>user\n" + q
        s += "<|im_end|>\n<|im_start|>assistant\n"
        e = T.encode(s, add_special_tokens=False)
        ids = e.ids
        x = torch.tensor([ids], device="cuda")
        for _ in range(n):
            lg, _ = m(x[:, -CFG.max_seq_len:])
            t = lg[:, -1].argmax(-1, keepdim=True)
            x = torch.cat([x, t], 1)
            if t.item() == EOS:
                break
        o = x[0, len(ids):].tolist()
        o = T.decode(o, skip_special_tokens=True)
        res.append(o.strip())
    del m
    torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    import sys
    a = run(sys.argv[1])
    b = run(sys.argv[2]) if len(sys.argv) > 2 else a
    for i, q in enumerate(Q):
        print("=" * 50)
        print("Q%d %s" % (i + 1, q))
        print("[BASE]", a[i].replace("\n", " | "))
        print("[SFT ]", b[i].replace("\n", " | "))
