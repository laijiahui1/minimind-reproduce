import sys, torch
sys.path.insert(0, '/root/autodl-tmp/minimind')
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('/root/autodl-tmp/minimind/model')
cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)

def load(path):
    m = MiniMindForCausalLM(cfg)
    sd = torch.load(path, map_location='cpu')
    miss, unexp = m.load_state_dict(sd, strict=False)
    print(f'  {path.split("/")[-2]}/{path.split("/")[-1]}  missing={len(miss)} unexpected={len(unexp)}')
    return m.half().cuda().eval()

print('加载权重:')
mine = load('/root/autodl-tmp/minimind/out/full_sft_768.pth')
ref  = load('/root/autodl-tmp/minimind/ref/full_sft_768.pth')

def clean(t):
    if '</think>' in t:
        t = t.split('</think>')[-1]
    return t.strip().replace('\n\n', '\n')

def gen(m, q, max_new=100):
    p = tok.apply_chat_template([{"role":"user","content":q}], tokenize=False,
                                add_generation_prompt=True, open_thinking=False)
    ids = tok(p, return_tensors='pt').to('cuda')
    with torch.no_grad():
        out = m.generate(**ids, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return clean(tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True))

qs = ["你好，请介绍一下你自己", "1+1等于几？", "中国的首都是哪里？",
      "用一句话解释什么是机器学习", "帮我写一句关于秋天的短诗",
      "水的沸点是多少度", "你会做什么", "3的平方是多少"]

for q in qs:
    print('\n' + '='*72)
    print(f'👤 {q}')
    a = gen(mine, q); b = gen(ref, q)
    print(f'[我的]  {a[:220]}')
    print(f'[作者]  {b[:220]}')
