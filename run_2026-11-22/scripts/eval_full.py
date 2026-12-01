#!/usr/bin/env python3
"""MiniMind 全维度评测（7 大类 20+ 指标）"""
import sys, re, json, random, time, torch, torch.nn.functional as F
sys.path.insert(0, '/root/autodl-tmp/minimind')
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('/root/autodl-tmp/minimind/model')
cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)
BOS = tok(f'{tok.bos_token}assistant\n', add_special_tokens=False).input_ids
EOS = tok(f'{tok.eos_token}\n', add_special_tokens=False).input_ids
PAD, EOSID = tok.pad_token_id, tok.eos_token_id
DEV = 'cuda'

MODELS = [
    ('mine_final', 'out/full_sft_768.pth'),
    ('mine_45000', 'snapshot/full_sft_step45000.pth'),
    ('mine_pre',   'out/pretrain_768_seq768.pth'),
    ('author',     'ref/full_sft_768.pth'),
]
ROOT = '/root/autodl-tmp/minimind/'

def load(rel):
    m = MiniMindForCausalLM(cfg)
    sd = torch.load(ROOT + rel, map_location='cpu')
    miss, unexp = m.load_state_dict(sd, strict=False)
    assert not miss and not unexp, (rel, len(miss), len(unexp))
    return m.half().to(DEV).eval()

# ============ A. 留出集 loss ============
rows = [json.loads(l) for l in open(ROOT + 'dataset/dpo.jsonl')]
random.seed(7); rows = random.sample(rows, 400)
MAXL = 512
HELD = []
for r in rows:
    msgs = [{'role': x['role'], 'content': x['content']} for x in r['chosen']
            if x['role'] in ('user', 'assistant')]
    try: p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    except Exception: continue
    ids = tok(p).input_ids[:MAXL]; ids += [PAD] * (MAXL - len(ids))
    lab = [-100] * MAXL; i = 0
    while i < MAXL:
        if ids[i:i+len(BOS)] == BOS:
            s = i + len(BOS); e = s
            while e < MAXL and ids[e:e+len(EOS)] != EOS: e += 1
            for j in range(s, min(e+len(EOS), MAXL)): lab[j] = ids[j]
            i = e + len(EOS) if e < MAXL else MAXL
        else: i += 1
    HELD.append((torch.tensor(ids), torch.tensor(lab)))

@torch.no_grad()
def heldout(m):
    tot = n = 0
    for i in range(0, len(HELD), 8):
        b = HELD[i:i+8]
        ids = torch.stack([x[0] for x in b]).to(DEV)
        lab = torch.stack([x[1] for x in b]).to(DEV)
        lg = m(ids).logits[:, :-1, :]; t = lab[:, 1:]
        tot += F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), t.reshape(-1),
                               ignore_index=-100, reduction='sum').item()
        n += (t != -100).sum().item()
    return tot / n

# ============ B. 事实 + 算术 ============
FACT = [("中国的首都是哪里？", r"北京"), ("日本的首都是哪里？", r"东京"),
        ("法国的首都是哪里？", r"巴黎"), ("英国的首都是哪里？", r"伦敦"),
        ("美国的首都是哪里？", r"华盛顿"), ("意大利的首都是哪里？", r"罗马"),
        ("俄罗斯的首都是哪里？", r"莫斯科"), ("澳大利亚的首都是哪里？", r"堪培拉"),
        ("一年有几个月？", r"12|十二"), ("一天有几个小时？", r"24|二十四"),
        ("一周有几天？", r"7|七"), ("水的沸点是多少度？", r"100"),
        ("太阳从哪边升起？", r"东"), ("地球有几个卫星？", r"月球|1个|一颗"),
        ("彩虹有几种颜色？", r"7|七"), ("人体最大的器官是什么？", r"皮肤"),
        ("中国的国宝动物是什么？", r"熊猫|大熊猫"), ("奥运五环有几种颜色？", r"5|五"),
        ("圣诞节是几月几号？", r"12月25|12\.25"), ("地球公转一圈多久？", r"365|一年")]
MATH = [("1+1等于几？", "2"), ("2+3等于几？", "5"), ("10-4等于几？", "6"),
        ("3乘4等于几？", "12"), ("7乘8等于几？", "56"), ("100除以4等于几？", "25"),
        ("5的平方是多少？", "25"), ("9-3等于几？", "6"), ("15+27等于几？", "42"),
        ("6乘7等于几？", "42"), ("144除以12等于几？", "12"), ("8的平方是多少？", "64"),
        ("一半的50是多少？", "25"), ("100-37等于几？", "63"), ("12乘以12等于几？", "144"),
        ("36除以6等于几？", "6"), ("7+8+9等于几？", "24"), ("20的3倍是多少？", "60"),
        ("99-9等于几？", "90"), ("2的10次方是多少？", "1024")]

# ============ C. 生成统计 ============
OPEN = ["请介绍一下你自己", "用一句话解释什么是机器学习", "写一句关于秋天的短诗",
        "你会做什么", "推荐一本值得读的书", "解释一下什么是光合作用",
        "如何开始学习编程", "什么是人工智能", "讲一个简短的笑话",
        "谈谈你对未来科技的设想", "什么是区块链", "为什么要锻炼身体",
        "怎么提高睡眠质量", "什么是碳中和", "解释一下通货膨胀",
        "如何写好一篇作文", "什么是量子计算", "介绍一下长城",
        "为什么要读书", "怎么管理自己的时间", "什么是基因编辑",
        "解释一下深度学习", "如何培养阅读习惯", "什么是边际效应",
        "给初学者一些建议"]

# ============ D. 指令跟随 ============
INSTR = [
    ("用一句话说明什么是人工智能", 'one_sentence'),
    ("用一句话介绍你自己", 'one_sentence'),
    ("请用不超过10个字回答：中国的首都是哪里？", 'short'),
    ("请用不超过10个字回答：1+1等于几？", 'short'),
    ("分三点说明为什么要锻炼身体", 'enumerate'),
    ("分三点列出学习编程的好处", 'enumerate'),
    ("请只输出一个数字：3乘3等于几", 'digits_only'),
    ("请只输出一个词：水的化学式是什么", 'one_word'),
]

# ============ E. 多轮记忆 ============
MEM = [
    ("我叫王小明，今年28岁，住在杭州。", "我叫什么名字？", r"王小明"),
    ("我最喜欢的颜色是蓝色。", "我最喜欢什么颜色？", r"蓝"),
    ("我的职业是一名教师。", "我的职业是什么？", r"教师|老师"),
    ("我有一个妹妹叫小红。", "我妹妹叫什么？", r"小红"),
]

def rep_n(t, n):
    w = re.findall(r"\w+|[^\w\s]", t.lower())
    g = [tuple(w[i:i+n]) for i in range(len(w)-n+1)]
    return (len(g)-len(set(g)))/len(g) if g else 0.0

def distinct_n(texts, n):
    allg, uniq = 0, set()
    for t in texts:
        w = re.findall(r"\w+|[^\w\s]", t.lower())
        g = [tuple(w[i:i+n]) for i in range(len(w)-n+1)]
        allg += len(g); uniq.update(g)
    return len(uniq)/allg if allg else 0.0

def cn_en_mix(t):
    zh = len(re.findall(r'[\u4e00-\u9fff]', t))
    en = len(re.findall(r'[A-Za-z]{2,}', t))
    return en / (zh + en) if (zh + en) else 0.0

@torch.no_grad()
def gen(m, msgs, mx=110, temp=0.85, top_p=0.9):
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
    ids = tok(p, return_tensors='pt').to(DEV)
    t0 = time.time()
    o = m.generate(**ids, max_new_tokens=mx, do_sample=temp > 0, temperature=max(temp, 1e-5),
                   top_p=top_p, pad_token_id=PAD, eos_token_id=EOSID)
    dt = time.time() - t0
    raw = o[0][ids.input_ids.shape[1]:].tolist()
    txt = tok.decode(raw, skip_special_tokens=True)
    body = txt.split('</think>')[-1] if '</think>' in txt else txt
    ntok = len(raw)
    return dict(text=body.strip(), ntok=ntok, eos=EOSID in raw, truncated=(not EOSID in raw and ntok >= mx),
                tps=ntok/dt if dt > 0 else 0)

# ==================== 跑 ====================
RES = {}
for name, rel in MODELS:
    m = load(rel)
    r = {}
    print(f'\n{"="*70}\n{name}', flush=True)

    r['heldout'] = heldout(m)
    print(f'  A 留出loss {r["heldout"]:.4f}', flush=True)

    hit_f = sum(1 for q, p in FACT if re.search(p, gen(m, [{"role":"user","content":q}], 90, 0.3)['text']))
    hit_m = sum(1 for q, p in MATH if re.search(rf'(?<![\d.]){re.escape(p)}(?![\d.])',
                                                gen(m, [{"role":"user","content":q}], 90, 0.3)['text']))
    r['fact'], r['math'] = hit_f/len(FACT), hit_m/len(MATH)
    print(f'  B 事实 {hit_f}/{len(FACT)}  算术 {hit_m}/{len(MATH)}', flush=True)

    C = [gen(m, [{"role":"user","content":q}], 110, 0.85) for q in OPEN]  # 每 prompt 1 条
    r['eos'] = sum(x['eos'] for x in C)/len(C)
    r['trunc'] = sum(x['truncated'] for x in C)/len(C)
    r['empty'] = sum(1 for x in C if len(x['text']) < 2)/len(C)
    r['rep4'] = sum(rep_n(x['text'], 4) for x in C)/len(C)
    r['d1'] = distinct_n([x['text'] for x in C], 1)
    r['d2'] = distinct_n([x['text'] for x in C], 2)
    r['mix'] = sum(cn_en_mix(x['text']) for x in C)/len(C)
    r['len'] = sum(len(x['text']) for x in C)/len(C)
    r['open_div'] = len({x['text'][:8] for x in C})/len(C)
    r['tps'] = sum(x['tps'] for x in C)/len(C)
    print(f'  C EOS {r["eos"]:.0%} 截断 {r["trunc"]:.0%} 空 {r["empty"]:.0%} '
          f'rep4 {r["rep4"]:.1%} dist1 {r["d1"]:.2f} dist2 {r["d2"]:.2f} 混杂 {r["mix"]:.1%} '
          f'字数 {r["len"]:.0f} 开口 {r["open_div"]:.0%}', flush=True)

    ok = {}
    for q, kind in INSTR:
        t = gen(m, [{"role":"user","content":q}], 110, 0.3)['text']
        if kind == 'one_sentence': good = ('\n' not in t.strip()) and t.count('。') <= 1 and len(t) <= 80
        elif kind == 'short':      good = len(re.sub(r'[\s，。！？、]', '', t)) <= 12
        elif kind == 'enumerate':  good = bool(re.search(r'[1１一][\.\、\s)]|第一|首先', t))
        elif kind == 'digits_only':good = bool(re.fullmatch(r'\s*\d+\s*[。.]?\s*', t))
        else:                      good = len(t.strip()) <= 8
        ok[kind] = ok.get(kind, [0, 0]); ok[kind][0] += good; ok[kind][1] += 1
    r['instr'] = sum(v[0] for v in ok.values())/sum(v[1] for v in ok.values())
    print(f'  D 指令跟随 {sum(v[0] for v in ok.values())}/{sum(v[1] for v in ok.values())}  {ok}', flush=True)

    mh = 0
    for fact, q, pat in MEM:
        h = [{"role":"user","content":fact}]
        a1 = gen(m, h, 60, 0.3)['text']
        h += [{"role":"assistant","content":a1}, {"role":"user","content":q}]
        if re.search(pat, gen(m, h, 60, 0.3)['text']): mh += 1
    r['mem'] = mh/len(MEM)
    print(f'  E 多轮记忆 {mh}/{len(MEM)}', flush=True)

    st = {}
    for T in (0.3, 1.1):
        sub = [gen(m, [{"role":"user","content":q}], 110, T) for q in OPEN[:8]]
        st[T] = (sum(rep_n(x['text'], 4) for x in sub)/len(sub),
                 sum(len(x['text']) for x in sub)/len(sub))
    r['stab'] = st
    print(f'  F 温度稳定: t=0.3 rep {st[0.3][0]:.1%}/{st[0.3][1]:.0f}字  '
          f't=1.1 rep {st[1.1][0]:.1%}/{st[1.1][1]:.0f}字', flush=True)
    print(f'  G 生成速度 {r["tps"]:.0f} tok/s', flush=True)

    RES[name] = r
    del m; torch.cuda.empty_cache()

json.dump(RES, open('/root/eval_full.json', 'w'), indent=2, ensure_ascii=False)
print('\n\n' + '='*100)
print(f'{"指标":<22}{"mine_final":>14}{"mine_45000":>14}{"mine_pre":>13}{"author":>13}')
print('-'*100)
def row(label, key, fmt, sub=None):
    vals = []
    for n in RES:
        v = RES[n][key]
        vals.append(fmt(v))
    print(f'{label:<22}' + ''.join(f'{v:>14}' for v in vals))
for lbl, k, f in [('A 留出 loss','heldout','{:.4f}'), ('A ppl','heldout','{:.2f}')]:
    if k == 'heldout' and f == '{:.2f}':
        print(f'{lbl:<22}' + ''.join(f'{__import__("math").exp(RES[n][k]):>14.2f}' for n in RES))
    else: row(lbl, k, f)
row('B 事实正确','fact','{:.0%}')
row('B 算术正确','math','{:.0%}')
row('C EOS停止','eos','{:.0%}')
row('C 截断率','trunc','{:.0%}')
row('C 空输出','empty','{:.0%}')
row('C 4gram重复','rep4','{:.1%}')
row('C distinct-1','d1','{:.2f}')
row('C distinct-2','d2','{:.2f}')
row('C 中英混杂','mix','{:.1%}')
row('C 平均字数','len','{:.0f}')
row('C 开头多样性','open_div','{:.0%}')
row('D 指令跟随','instr','{:.0%}')
row('E 多轮记忆','mem','{:.0%}')
row('G 速度 tok/s','tps','{:.0f}')
print(f'{"F rep@t=0.3":<22}' + ''.join(f'{RES[n]["stab"]["0.3"][0]:>14.1%}' for n in RES))
print(f'{"F rep@t=1.1":<22}' + ''.join(f'{RES[n]["stab"]["1.1"][0]:>14.1%}' for n in RES))
print(f'{"F 字数@t=0.3":<22}' + ''.join(f'{RES[n]["stab"]["0.3"][1]:>14.0f}' for n in RES))
print(f'{"F 字数@t=1.1":<22}' + ''.join(f'{RES[n]["stab"]["1.1"][1]:>14.0f}' for n in RES))
