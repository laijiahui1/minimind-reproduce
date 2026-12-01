import sys, json, random
sys.path.insert(0, '/root/autodl-tmp/minimind')
from transformers import AutoTokenizer
from datasets import load_dataset

tok = AutoTokenizer.from_pretrained('/root/autodl-tmp/minimind/model')
MAX = 768
ds = load_dataset('json', data_files='/root/autodl-tmp/minimind/dataset/sft_t2t_mini.jsonl',
                  split='train', streaming=True)

BOS = tok(f'{tok.bos_token}assistant\n', add_special_tokens=False).input_ids
EOS = tok(f'{tok.eos_token}\n', add_special_tokens=False).input_ids
print('bos_id tokens =', BOS, '  eos_id tokens =', EOS)

sys.path.insert(0, '/root/autodl-tmp/minimind')
from dataset.lm_dataset import pre_processing_chat, post_processing_chat

random.seed(0)
N = 3000
lens, cover, trunc = [], [], 0
n_multi = 0
for i, s in enumerate(ds):
    if i >= N: break
    conv = pre_processing_chat(s['conversations'])
    msgs = []
    tools = None
    for m in conv:
        m = dict(m)
        if m.get('role') == 'system' and m.get('tools'):
            tools = json.loads(m['tools']) if isinstance(m['tools'], str) else m['tools']
        if m.get('tool_calls') and isinstance(m['tool_calls'], str):
            m['tool_calls'] = json.loads(m['tool_calls'])
        msgs.append(m)
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, tools=tools)
    prompt = post_processing_chat(prompt, remove_empty_think=True)
    ids = tok(prompt).input_ids
    lens.append(len(ids))
    if len(ids) > MAX: trunc += 1

    # 复刻 generate_labels 逻辑
    padded = ids[:MAX] + [tok.pad_token_id] * max(0, MAX - len(ids))
    labels = [-100] * MAX
    j = 0
    n_asst = 0
    while j < MAX:
        if padded[j:j+len(BOS)] == BOS:
            st = j + len(BOS); en = st
            while en < MAX:
                if padded[en:en+len(EOS)] == EOS: break
                en += 1
            for k in range(st, min(en + len(EOS), MAX)):
                labels[k] = padded[k]
            n_asst += 1
            j = en + len(EOS) if en < MAX else MAX
        else:
            j += 1
    if n_asst > 1: n_multi += 1
    cover.append(sum(1 for x in labels if x != -100) / MAX)

import statistics as st
lens.sort()
print(f'\n样本数 = {len(lens)}')
print(f'prompt token 长度: min={lens[0]}  p50={lens[len(lens)//2]}  p90={lens[int(len(lens)*0.9)]}  '
      f'p99={lens[int(len(lens)*0.99)]}  max={lens[-1]}')
print(f'超过 max_seq_len({MAX}) 被截断: {trunc}/{len(lens)} = {trunc/len(lens)*100:.1f}%')
print(f'label 覆盖率（带 loss 的 token 占比）: 均值 {st.mean(cover)*100:.1f}%  '
      f'min {min(cover)*100:.1f}%  max {max(cover)*100:.1f}%')
print(f'多轮 assistant 样本（>1 个 assistant 段）: {n_multi}/{len(lens)} = {n_multi/len(lens)*100:.1f}%')
