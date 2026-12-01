import sys, torch, torch.nn.functional as F
sys.path.insert(0, '/root/autodl-tmp/minimind')
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from transformers import AutoTokenizer
from dataset.lm_dataset import SFTDataset

tok = AutoTokenizer.from_pretrained('/root/autodl-tmp/minimind/model')
cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)

ds = SFTDataset('/root/autodl-tmp/minimind/dataset/sft_t2t_mini.jsonl', tok, max_length=768)
import random
random.seed(42)
idxs = random.sample(range(len(ds)), 800)

def load(p):
    m = MiniMindForCausalLM(cfg); m.load_state_dict(torch.load(p, map_location='cpu'), strict=False)
    return m.half().cuda().eval()

print(f'在 SFT 数据集上随机 800 条样本计算 loss（越低越好）\n')
print(f'{"模型":<26}{"loss(均值)":>12}{"ppl":>10}{"有效token":>12}')
print('-'*62)
with torch.no_grad():
    for name, path in [('我的 full_sft', '/root/autodl-tmp/minimind/out/full_sft_768.pth'),
                       ('作者 full_sft', '/root/autodl-tmp/minimind/ref/full_sft_768.pth'),
                       ('我的 pretrain', '/root/autodl-tmp/minimind/out/pretrain_768.pth')]:
        m = load(path)
        tot, ntok = 0.0, 0
        for i in range(0, len(idxs), 8):
            ids = []; labs = []
            for j in idxs[i:i+8]:
                a, b = ds[j]; ids.append(a); labs.append(b)
            ids = torch.stack(ids).cuda(); labs = torch.stack(labs).cuda()
            logits = m(ids).logits[:, :-1, :]
            tgt = labs[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                                   tgt.reshape(-1), ignore_index=-100, reduction='sum')
            n = (tgt != -100).sum().item()
            tot += loss.item(); ntok += n
        avg = tot/ntok
        print(f'{name:<24}{avg:>12.4f}{torch.exp(torch.tensor(avg)).item():>10.2f}{ntok:>12,}')
        del m; torch.cuda.empty_cache()
