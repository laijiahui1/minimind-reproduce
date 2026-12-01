import sys, torch, re
sys.path.insert(0, '/root/autodl-tmp/minimind')
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/root/autodl-tmp/minimind/model')

msgs = [{"role":"user","content":"你好"}]
for flag in (False, True):
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=flag)
    print(f'--- open_thinking={flag} 的 prompt 尾部 ---')
    print(repr(p[-70:]))

m = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False))
m.load_state_dict(torch.load('/root/autodl-tmp/minimind/out/full_sft_768.pth', map_location='cpu'))
m = m.half().cuda().eval()

def gen(open_think, max_new=100):
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=open_think)
    ids = tok(p, return_tensors='pt').to('cuda')
    with torch.no_grad():
        out = m.generate(**ids, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)

print('\n=== 贪心解码（do_sample=False）===')
for flag in (False, True):
    r = gen(flag)
    print(f'\n[open_thinking={flag}] 原始输出:')
    print(repr(r[:200]))
    cleaned = r.split('</think>')[-1].strip() if '</think>' in r else r.strip()
    print(f'  → 剥掉 </think> 及之前: {cleaned[:120]!r}')

print('\n=== 统计: 20个不同问题下 </think> 泄漏率 ===')
qs = ["你好","你是谁","1+1","今天天气怎么样","推荐一本书","什么是AI",
      "写一句话","法国首都是哪","2的3次方","谢谢","再见","你会什么",
      "吃了吗","讲个笑话","太阳从哪升起","水沸点多少","一年几个月",
      "怎么学编程","Python是什么","你多大了"]
leak = 0
for q in qs:
    p = tok.apply_chat_template([{"role":"user","content":q}], tokenize=False, add_generation_prompt=True, open_thinking=False)
    ids = tok(p, return_tensors='pt').to('cuda')
    with torch.no_grad():
        out = m.generate(**ids, max_new_tokens=80, do_sample=False,
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    r = tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)
    if '</think>' in r:
        leak += 1
print(f'泄漏 {leak}/20 = {leak/20*100:.0f}%')
