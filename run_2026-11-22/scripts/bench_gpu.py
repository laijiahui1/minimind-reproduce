"""MiniMind 预训练吞吐 benchmark：只测 GPU，排除 dataloader 干扰"""
import os, sys, time, json, argparse
import torch
import torch.nn.functional as F

sys.path.insert(0, '/root/autodl-tmp/minimind')
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

p = argparse.ArgumentParser()
p.add_argument('--seq_len', type=int, default=340)
p.add_argument('--iters', type=int, default=30)
p.add_argument('--warmup', type=int, default=10)
p.add_argument('--batch_sizes', type=str, default='32,64,128,256')
a = p.parse_args()

torch.manual_seed(0)
dev = 'cuda'
cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)
model = MiniMindForCausalLM(cfg).to(dev).train()
opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
N = sum(x.numel() for x in model.parameters())

PEAK_TFLOPS = 165.2          # RTX 4090 bf16 稠密峰值
print(f'params = {N/1e6:.2f}M   seq_len = {a.seq_len}   peak = {PEAK_TFLOPS} TFLOPS')
print(f'{"bs":>5} {"tokens":>8} {"ms/step":>9} {"tok/s":>10} {"TFLOPS":>8} {"MFU":>7} {"mem_GB":>7}')
print('-' * 62)

results = []
for bs in [int(x) for x in a.batch_sizes.split(',')]:
    try:
        ids = torch.randint(0, 6400, (bs, a.seq_len), device=dev)
        # warmup
        for _ in range(a.warmup):
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out = model(ids, labels=ids)
                loss = out.loss + out.aux_loss
            loss.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        for _ in range(a.iters):
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out = model(ids, labels=ids)
                loss = out.loss + out.aux_loss
            loss.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / a.iters

        tokens = bs * a.seq_len
        tps = tokens / dt
        tflops = tps * 6 * N / 1e12
        mem = torch.cuda.max_memory_allocated() / 1024**3
        print(f'{bs:>5} {tokens:>8} {dt*1000:>9.1f} {tps:>10.0f} {tflops:>8.1f} '
              f'{tflops/PEAK_TFLOPS*100:>6.1f}% {mem:>7.2f}')
        results.append(dict(bs=bs, tokens=tokens, ms=dt*1000, tps=tps,
                            tflops=tflops, mfu=tflops/PEAK_TFLOPS, mem_gb=mem))
        del ids
        torch.cuda.empty_cache()
    except torch.cuda.OutOfMemoryError:
        print(f'{bs:>5}  OOM (显存不足)')
        torch.cuda.empty_cache()

if results:
    base = results[0]
    print('\n相对加速比（以第一个 batch size 为 1.00）：')
    for r in results:
        print(f"  bs={r['bs']:>3}: {r['tps']/base['tps']:.2f}x   MFU {r['mfu']*100:.1f}%")
    with open('/root/bench_result.json', 'w') as f:
        json.dump(results, f, indent=2)
