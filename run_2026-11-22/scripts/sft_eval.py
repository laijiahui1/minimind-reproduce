import sys, torch
sys.path.insert(0, '/root/autodl-tmp/minimind')
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('/root/autodl-tmp/minimind/model')
cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)
m = MiniMindForCausalLM(cfg)
sd = torch.load('/root/autodl-tmp/minimind/out/full_sft_768.pth', map_location='cpu')
missing, unexpected = m.load_state_dict(sd, strict=False)
print(f'[权重加载] missing={len(missing)} unexpected={len(unexpected)}')
m = m.eval()
if torch.cuda.is_available():
    m = m.half().cuda()
print('=' * 70)

def chat(messages, max_new=120, temp=0.85, open_think=False):
    prompt = tok.apply_chat_template(messages, tokenize=False,
                                     add_generation_prompt=True, open_thinking=open_think)
    ids = tok(prompt, return_tensors='pt').to(next(m.parameters()).device)
    with torch.no_grad():
        out = m.generate(**ids, max_new_tokens=max_new, do_sample=True,
                         temperature=temp, top_p=0.9, repetition_penalty=1.05,
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()

cases = [
    [{"role": "user", "content": "你好，请介绍一下你自己"}],
    [{"role": "user", "content": "1+1等于几？"}],
    [{"role": "user", "content": "中国的首都是哪里？"}],
    [{"role": "user", "content": "用一句话解释什么是机器学习"}],
    [{"role": "user", "content": "帮我写一句关于秋天的短诗"}],
]
for msgs in cases:
    print(f'👤 {msgs[0]["content"]}')
    print(f'🤖 {chat(msgs)}')
    print('-' * 70)

# 多轮记忆测试
print('\n【多轮上下文测试】')
h = [{"role": "user", "content": "我叫小明，今年20岁。记住我的名字。"}]
r1 = chat(h, 60)
print(f'👤 {h[0]["content"]}\n🤖 {r1}')
h.append({"role": "assistant", "content": r1})
h.append({"role": "user", "content": "我叫什么名字？多大了？"})
print(f'👤 我叫什么名字？多大了？\n🤖 {chat(h, 60)}')

# thinking 模式
print('\n【open_thinking=True 测试】')
print(f'👤 3的平方是多少\n🤖 {chat([{"role":"user","content":"3的平方是多少"}], 100, open_think=True)}')
