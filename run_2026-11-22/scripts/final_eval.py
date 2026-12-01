import sys, re, json, random, torch, torch.nn.functional as F
sys.path.insert(0,'/root/autodl-tmp/minimind')
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('/root/autodl-tmp/minimind/model')
cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)
BOS = tok(f'{tok.bos_token}assistant\n', add_special_tokens=False).input_ids
EOS = tok(f'{tok.eos_token}\n', add_special_tokens=False).input_ids

MODELS = [
 ('我的 SFT 最终', '/root/autodl-tmp/minimind/out/full_sft_768.pth'),
 ('我的 SFT @45000','/root/autodl-tmp/minimind/snapshot/full_sft_step45000.pth'),
 ('我的 Pretrain',  '/root/autodl-tmp/minimind/out/pretrain_768_seq768.pth'),
 ('作者 SFT',       '/root/autodl-tmp/minimind/ref/full_sft_768.pth'),
]

def load(p):
    m = MiniMindForCausalLM(cfg)
    miss, unexp = m.load_state_dict(torch.load(p, map_location='cpu'), strict=False)
    assert len(unexp)==0 and len(miss)==0, (p, len(miss), len(unexp))
    return m.half().cuda().eval()

# ---------- 1) dpo.jsonl 留出集 loss ----------
rows = [json.loads(l) for l in open('/root/autodl-tmp/minimind/dataset/dpo.jsonl')]
random.seed(7); rows = random.sample(rows, 400)
MAXL = 512
enc = []
for r in rows:
    ch = r['chosen']
    msgs = [{'role': m['role'], 'content': m['content']} for m in ch]
    if msgs[0]['role'] != 'user':
        msgs = [m for m in msgs if m['role'] in ('user','assistant')]
    try:
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    except Exception:
        continue
    ids = tok(p).input_ids[:MAXL]
    ids += [tok.pad_token_id]*(MAXL-len(ids))
    lab = [-100]*MAXL
    i = 0
    while i < MAXL:
        if ids[i:i+len(BOS)] == BOS:
            s = i+len(BOS); e = s
            while e < MAXL and ids[e:e+len(EOS)] != EOS: e += 1
            for j in range(s, min(e+len(EOS), MAXL)): lab[j] = ids[j]
            i = e+len(EOS) if e < MAXL else MAXL
        else: i += 1
    enc.append((ids, lab))
enc = [(torch.tensor(a), torch.tensor(b)) for a,b in enc]
print(f'[留出集] dpo.jsonl 有效样本 {len(enc)}/{len(rows)}, 每条 {MAXL} token, seq_len 上限 512\n')

@torch.no_grad()
def heldout_loss(m):
    tot, n = 0.0, 0
    for i in range(0, len(enc), 8):
        b = enc[i:i+8]
        ids = torch.stack([x[0] for x in b]).cuda()
        lab = torch.stack([x[1] for x in b]).cuda()
        lg = m(ids).logits[:, :-1, :]
        t = lab[:, 1:]
        tot += F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), t.reshape(-1),
                               ignore_index=-100, reduction='sum').item()
        n += (t != -100).sum().item()
    return tot/n

# ---------- 2) 生成式指标 ----------
QA = [("1+1等于几？","2"),("2+3等于几？","5"),("10-4等于几？","6"),("3乘4等于几？","12"),
      ("中国的首都是哪里？","北京"),("日本的首都是哪里？","东京"),("法国的首都是哪里？","巴黎"),
      ("英国的首都是哪里？","伦敦"),("一年有几个月？","12|十二"),("一天有几个小时？","24|二十四"),
      ("一周有几天？","7天|七天"),("水的沸点是多少度？","100"),("三角形的内角和是多少度？","180"),
      ("太阳从哪边升起？","东"),("5的平方是多少？","25"),("7乘8等于几？","56"),
      ("100除以4等于几？","25"),("半小时是多少分钟？","30|三十"),("地球有几个卫星？","月球|1个"),
      ("中国有多少个省级行政区？","34|三十四")]
OPEN = ["请介绍一下你自己","用一句话解释什么是机器学习","写一句关于秋天的短诗","你会做什么",
        "推荐一本值得读的书","解释一下什么是光合作用","如何学习编程","什么是人工智能",
        "讲一个简短的笑话","谈谈你对未来的看法"]

def rep4(t):
    w = re.findall(r"\w+|[^\w\s]", t.lower())
    g = [tuple(w[i:i+4]) for i in range(len(w)-3)]
    return (len(g)-len(set(g)))/len(g) if g else 0.0

@torch.no_grad()
def gen(m, q, mx=160, temp=0.85):
    p = tok.apply_chat_template([{"role":"user","content":q}], tokenize=False,
                                add_generation_prompt=True, open_thinking=False)
    ids = tok(p, return_tensors='pt').to('cuda')
    o = m.generate(**ids, max_new_tokens=mx, do_sample=True, temperature=temp, top_p=0.9,
                   pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    raw = o[0][ids.input_ids.shape[1]:]
    txt = tok.decode(raw, skip_special_tokens=True)
    body = txt.split('</think>')[-1] if '</think>' in txt else txt
    return body.strip(), len(raw), int(tok.eos_token_id) in raw.tolist()

# ---------- 跑 ----------
print(f'{"模型":<16}{"留出loss":>10}{"ppl":>8}{"事实正确":>10}{"重复率":>9}{"EOS停止":>10}{"平均字数":>10}')
print('-'*76)
SUMMARY = {}
for name, path in MODELS:
    m = load(path)
    hl = heldout_loss(m)
    hit = 0
    for q, pat in QA:
        out, _, _ = gen(m, q, mx=120, temp=0.3)
        if re.search(pat, out): hit += 1
    reps, eoss, lens, outs = [], [], [], []
    for q in OPEN:
        out, ntok, stopped = gen(m, q)
        reps.append(rep4(out)); eoss.append(stopped); lens.append(len(out))
        outs.append((q, out))
    SUMMARY[name] = dict(hl=hl, hit=hit, rep=sum(reps)/len(reps),
                         eos=sum(eoss)/len(eoss), ln=sum(lens)/len(lens), outs=outs)
    print(f'{name:<16}{hl:>10.4f}{torch.exp(torch.tensor(hl)).item():>8.2f}'
          f'{hit:>7}/20{sum(reps)/len(reps)*100:>8.1f}%{sum(eoss)/len(eoss)*100:>9.0f}%'
          f'{sum(lens)/len(lens):>10.0f}')
    del m; torch.cuda.empty_cache()

json.dump({k:{kk:vv for kk,vv in v.items() if kk!='outs'} for k,v in SUMMARY.items()},
          open('/root/eval_summary.json','w'), indent=2, ensure_ascii=False)

print('\n\n===== 生成样本抽检 =====')
for q in ["请介绍一下你自己", "什么是人工智能", "写一句关于秋天的短诗"]:
    print(f'\n👤 {q}')
    for name in SUMMARY:
        out = next(o for qq,o in SUMMARY[name]['outs'] if qq == q)
        print(f'  [{name}] {out[:150]}')
