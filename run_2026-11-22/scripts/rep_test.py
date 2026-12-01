import sys, torch
sys.path.insert(0, '/root/autodl-tmp/minimind')
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/root/autodl-tmp/minimind/model')
m = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False))
m.load_state_dict(torch.load('/root/autodl-tmp/minimind/out/full_sft_768.pth', map_location='cpu'))
m = m.half().cuda().eval()

def clean(t):
    if '</think>' in t:
        t = t.split('</think>')[-1]
    return t.strip()

qs = ["你好，请介绍一下你自己", "1+1等于几？", "中国的首都是哪里？"]
for rp in (1.0, 1.15, 1.3):
    print(f'{"="*66}\nrepetition_penalty = {rp}')
    for q in qs:
        p = tok.apply_chat_template([{"role":"user","content":q}], tokenize=False,
                                    add_generation_prompt=True, open_thinking=False)
        ids = tok(p, return_tensors='pt').to('cuda')
        with torch.no_grad():
            out = m.generate(**ids, max_new_tokens=90, do_sample=True, temperature=0.85,
                             top_p=0.9, repetition_penalty=rp,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        r = tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)
        print(f'  👤 {q}\n  🤖 {clean(r)[:180]}\n')
