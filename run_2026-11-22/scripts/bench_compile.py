import sys, time, torch
sys.path.insert(0, '/root/autodl-tmp/minimind')
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

torch.manual_seed(0)
cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)
N = None
PEAK = 165.2
SEQ, ITERS, WARM = 340, 30, 15

def run(tag, compile_it):
    global N
    model = MiniMindForCausalLM(cfg).to('cuda').train()
    N = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    fwd = model
    if compile_it:
        torch._dynamo.config.suppress_errors = True
        fwd = torch.compile(model)
    ids = torch.randint(0, 6400, (32, SEQ), device='cuda')
    for _ in range(WARM):
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            out = fwd(ids, labels=ids); loss = out.loss + out.aux_loss
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(ITERS):
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            out = fwd(ids, labels=ids); loss = out.loss + out.aux_loss
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / ITERS
    tps = 32 * SEQ / dt
    print(f'{tag:22} {dt*1000:7.1f} ms/step  {tps:9.0f} tok/s  {tps*6*N/1e12:5.1f} TFLOPS  MFU {tps*6*N/1e12/PEAK*100:4.1f}%')
    del model, opt, ids
    torch.cuda.empty_cache()
    return tps

a = run('eager (baseline)', False)
b = run('torch.compile', True)
print(f'\ncompile 相对提升: {b/a:.3f}x')
