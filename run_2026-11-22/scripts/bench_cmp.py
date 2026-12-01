import sys, re, torch
sys.path.insert(0, '/root/autodl-tmp/minimind')
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('/root/autodl-tmp/minimind/model')
cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)

def load(p):
    m = MiniMindForCausalLM(cfg)
    m.load_state_dict(torch.load(p, map_location='cpu'), strict=False)
    return m.half().cuda().eval()

mine = load('/root/autodl-tmp/minimind/out/full_sft_768.pth')
ref  = load('/root/autodl-tmp/minimind/ref/full_sft_768.pth')

# 有唯一标准答案的问题（答案用正则判定，只看首次出现）
QA = [
    ("1+1等于几？", r"2"), ("2+3等于几？", r"5"), ("10-4等于几？", r"6"),
    ("3乘4等于几？", r"12"), ("中国的首都是哪里？", r"北京"),
    ("日本的首都是哪里？", r"东京"), ("法国的首都是哪里？", r"巴黎"),
    ("英国的首都是哪里？", r"伦敦"), ("一年有几个月？", r"12|十二"),
    ("一天有几个小时？", r"24|二十四"), ("一周有几天？", r"7|七"),
    ("水的沸点是多少度？", r"100|一百"), ("三角形的内角和是多少度？", r"180|一百八"),
    ("光速大约每秒多少公里？", r"30万|300000|3×10|3\*10|299792"),
    ("地球有几个卫星？", r"1|一"), ("太阳从哪边升起？", r"东"),
    ("5的平方是多少？", r"25"), ("7乘8等于几？", r"56"),
    ("100除以4等于几？", r"25"), ("半小时是多少分钟？", r"30|三十"),
]

def rep_ratio(t, n=4):
    w = re.findall(r"\w+|[^\w\s]", t.lower())
    g = [tuple(w[i:i+n]) for i in range(len(w)-n+1)]
    return (len(g)-len(set(g)))/len(g) if g else 0.0

def gen(m, q, max_new=100):
    p = tok.apply_chat_template([{"role":"user","content":q}], tokenize=False,
                                add_generation_prompt=True, open_thinking=False)
    ids = tok(p, return_tensors='pt').to('cuda')
    with torch.no_grad():
        out = m.generate(**ids, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)

res = {}
for name, m in [('我的', mine), ('作者', ref)]:
    hit, leak, reps, lens, outs = 0, 0, [], [], []
    for q, pat in QA:
        r = gen(m, q)
        body = r.split('</think>')[-1] if '</think>' in r else r
        if '</think>' in r: leak += 1
        if re.search(pat, body[:120]): hit += 1
        reps.append(rep_ratio(body)); lens.append(len(body))
        outs.append((q, body.strip()[:70]))
    res[name] = dict(hit=hit, leak=leak, rep=sum(reps)/len(reps), ln=sum(lens)/len(lens), outs=outs)

n = len(QA)
print(f'{"指标":<22}{"我的":>12}{"作者":>12}')
print('-'*48)
print(f'{"事实准确率":<20}{res["我的"]["hit"]}/{n} = {res["我的"]["hit"]/n*100:>4.0f}%{res["作者"]["hit"]}/{n} = {res["作者"]["hit"]/n*100:>4.0f}%')
print(f'{"</think> 泄漏率":<19}{res["我的"]["leak"]}/{n} = {res["我的"]["leak"]/n*100:>4.0f}%{res["作者"]["leak"]}/{n} = {res["作者"]["leak"]/n*100:>4.0f}%')
print(f'{"4-gram 重复率":<19}{res["我的"]["rep"]*100:>10.1f}%{res["作者"]["rep"]*100:>10.1f}%')
print(f'{"平均回答字数":<20}{res["我的"]["ln"]:>10.0f}{res["作者"]["ln"]:>10.0f}')

print('\n逐题对比（前 60 字）:')
for i, (q, _) in enumerate(QA):
    print(f'\n{q}')
    print(f'  我的: {res["我的"]["outs"][i][1]}')
    print(f'  作者: {res["作者"]["outs"][i][1]}')
