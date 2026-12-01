import sys, random, torch, torch.nn.functional as F
sys.path.insert(0, '/root/autodl-tmp/minimind')
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from transformers import AutoTokenizer
from dataset.lm_dataset import PretrainDataset

tok = AutoTokenizer.from_pretrained('/root/autodl-tmp/minimind/model')
cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)
PATH = '/root/autodl-tmp/minimind/dataset/pretrain_t2t_mini.jsonl'
MODELS = [('旧 seq=340', '/root/autodl-tmp/minimind/backup_seq340/pretrain_768.pth'),
          ('新 seq=768', '/root/autodl-tmp/minimind/out/pretrain_768_seq768.pth')]
N = 400

def load(p):
    m = MiniMindForCausalLM(cfg); m.load_state_dict(torch.load(p, map_location='cpu'), strict=False)
    return m.half().cuda().eval()

@torch.no_grad()
def eval_loss(m, ds, idxs):
    tot, ntok = 0.0, 0
    for i in range(0, len(idxs), 8):
        ids, labs = [], []
        for j in idxs[i:i+8]:
            a, b = ds[j]; ids.append(a); labs.append(b)
        ids = torch.stack(ids).cuda(); labs = torch.stack(labs).cuda()
        logits = m(ids).logits[:, :-1, :]
        tgt = labs[:, 1:]
        tot += F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1),
                               ignore_index=-100, reduction='sum').item()
        ntok += (tgt != -100).sum().item()
    return tot / ntok

RES = {}
for L in (340, 768, 1024):
    ds = PretrainDataset(PATH, tok, max_length=L)
    random.seed(42); idxs = random.sample(range(len(ds)), N)
    print(f'\n=== 评测 max_seq_len = {L}  （{N} 条样本）===')
    for name, p in MODELS:
        m = load(p); v = eval_loss(m, ds, idxs)
        RES[(L, name)] = v
        print(f'  {name}:  loss = {v:.4f}   ppl = {torch.exp(torch.tensor(v)).item():.2f}')
        del m; torch.cuda.empty_cache()

print(f'\n{"评测长度":<10}{"旧 seq=340":>14}{"新 seq=768":>14}{"差值":>12}{"相对":>10}')
print('-'*62)
for L in (340, 768, 1024):
    a, b = RES[(L,'旧 seq=340')], RES[(L,'新 seq=768')]
    print(f'{L:<10}{a:>14.4f}{b:>14.4f}{b-a:>+12.4f}{(b-a)/a*100:>+9.2f}%')
