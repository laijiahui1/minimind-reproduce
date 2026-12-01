import sys, re, torch
sys.path.insert(0, '/root/autodl-tmp/minimind')
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/root/autodl-tmp/minimind/model')
cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)
def load(p):
    m = MiniMindForCausalLM(cfg); m.load_state_dict(torch.load(p, map_location='cpu'), strict=False)
    return m.half().cuda().eval()
mine = load('/root/autodl-tmp/minimind/out/full_sft_768.pth')
ref  = load('/root/autodl-tmp/minimind/ref/full_sft_768.pth')

QA = [("1+1等于几？",r"\b2\b"),("2+3等于几？",r"\b5\b"),("10-4等于几？",r"\b6\b"),
 ("3乘4等于几？",r"\b12\b"),("中国的首都是哪里？",r"北京"),("日本的首都是哪里？",r"东京"),
 ("法国的首都是哪里？",r"巴黎"),("英国的首都是哪里？",r"伦敦"),("一年有几个月？",r"\b12\b|十二"),
 ("一天有几个小时？",r"\b24\b|二十四"),("一周有几天？",r"\b7\b|七天"),("水的沸点是多少度？",r"\b100\b"),
 ("三角形的内角和是多少度？",r"\b180\b"),("光速大约每秒多少公里？",r"30万|300000|3\s*[×x*]\s*10"),
 ("地球有几个卫星？",r"\b1\b|月球"),("太阳从哪边升起？",r"东"),("5的平方是多少？",r"\b25\b"),
 ("7乘8等于几？",r"\b56\b"),("100除以4等于几？",r"\b25\b"),("半小时是多少分钟？",r"\b30\b|三十")]

def rep(t,n=4):
    w=re.findall(r"\w+|[^\w\s]",t.lower()); g=[tuple(w[i:i+n]) for i in range(len(w)-n+1)]
    return (len(g)-len(set(g)))/len(g) if g else 0.0
def gen(m,q,mx=120):
    p=tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True,open_thinking=False)
    ids=tok(p,return_tensors='pt').to('cuda')
    with torch.no_grad():
        o=m.generate(**ids,max_new_tokens=mx,do_sample=False,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids.input_ids.shape[1]:],skip_special_tokens=True)

rows={}
for name,m in [('我的',mine),('作者',ref)]:
    hitF=hit120=leak=0; reps=[];lns=[]
    for q,pat in QA:
        r=gen(m,q); body=r.split('</think>')[-1] if '</think>' in r else r
        if '</think>' in r: leak+=1
        if re.search(pat,body): hitF+=1
        if re.search(pat,body[:120]): hit120+=1
        reps.append(rep(body)); lns.append(len(body))
    rows[name]=(hitF,hit120,leak,sum(reps)/len(reps),sum(lns)/len(lns))
n=len(QA)
print(f'{"指标":<24}{"我的":>12}{"作者":>12}')
print('-'*50)
print(f'{"事实准确率(全文搜索)":<20}{rows["我的"][0]:>4}/{n}={rows["我的"][0]/n*100:>3.0f}%{rows["作者"][0]:>6}/{n}={rows["作者"][0]/n*100:>3.0f}%')
print(f'{"事实准确率(仅前120字)":<18}{rows["我的"][1]:>4}/{n}={rows["我的"][1]/n*100:>3.0f}%{rows["作者"][1]:>6}/{n}={rows["作者"][1]/n*100:>3.0f}%')
print(f'{"</think> 泄漏率":<20}{rows["我的"][2]:>4}/{n}={rows["我的"][2]/n*100:>3.0f}%{rows["作者"][2]:>6}/{n}={rows["作者"][2]/n*100:>3.0f}%')
print(f'{"4-gram 重复率":<20}{rows["我的"][3]*100:>10.1f}%{rows["作者"][3]*100:>11.1f}%')
print(f'{"平均回答字数":<21}{rows["我的"][4]:>10.0f}{rows["作者"][4]:>11.0f}')
