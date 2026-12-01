import sys
sys.path.insert(0, '/root/autodl-tmp/minimind')
from transformers import AutoTokenizer
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained('/root/autodl-tmp/minimind/model')
ds = load_dataset('json', data_files='/root/autodl-tmp/minimind/dataset/pretrain_t2t_mini.jsonl',
                  split='train', streaming=True)
lens = []
for i, s in enumerate(ds):
    if i >= 20000: break
    lens.append(len(tok(str(s['text']), add_special_tokens=False)['input_ids']))
lens.sort()
n = len(lens)
p = lambda q: lens[int(n*q)]
print(f'pretrain_t2t_mini 长度分布（抽样 {n:,} 条）')
print(f'  min={lens[0]}  p25={p(.25)}  p50={p(.5)}  p75={p(.75)}  p90={p(.9)}  p99={p(.99)}  max={lens[-1]}')
for L in (340, 380, 768, 1024):
    trunc = sum(1 for x in lens if x > L)
    kept = sum(min(x, L) for x in lens) / sum(x for x in lens)
    print(f'  max_seq_len={L:>4}: 被截断 {trunc/n*100:>5.1f}%   有效 token 保留率 {kept*100:>5.1f}%')
