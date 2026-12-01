import torch, time, os
p = '/root/autodl-tmp/minimind/checkpoints/pretrain_768_resume.pth'
t0 = time.time()
ck = torch.load(p, map_location='cpu', weights_only=False)
t_load = time.time() - t0
sd = ck['model']
ws = [v for k, v in sd.items() if k.endswith('weight') and v.dtype == torch.float32]
W = torch.cat([v.flatten() for v in ws])
nbytes_fp32 = W.numel() * 4
print(f'权重张量 {len(ws)} 个, {W.numel():,} 元素, fp32 = {nbytes_fp32/1024**2:.0f} MiB\n')

# --- 精度损失（修正版，用采样避免 quantile 报错）---
print(f'{"格式":<8}{"字节":>6}{"max|err|":>13}{"mean rel err":>15}{"非零→零":>10}')
print('-'*54)
for name, dt in [('fp16', torch.float16), ('bf16', torch.bfloat16)]:
    c = W.to(dt); back = c.float()
    err = (back - W).abs()
    mask = W.abs() > 1e-6
    rel = (err[mask] / W[mask].abs()).mean()
    zeros = ((W != 0) & (back == 0)).sum().item()
    print(f'{name:<8}{torch.tensor([], dtype=dt).element_size():>6}{err.max().item():>13.3e}{rel.item():>15.3e}{zeros:>10}')
del W

# --- 一次性转换耗时 ---
print('\n--- 一次性转换（训练时只发生一次）---')
for name, dt in [('fp16', torch.float16), ('bf16', torch.bfloat16)]:
    t0 = time.time()
    conv = {k: v.to(dt) for k, v in sd.items()}
    t_conv = time.time() - t0
    out = f'/tmp/test_{name}.pth'
    t0 = time.time(); torch.save(conv, out); t_save = time.time() - t0
    sz = os.path.getsize(out) / 1024**2
    print(f'  {name}: 转换 {t_conv*1000:6.1f} ms   写盘 {t_save*1000:6.1f} ms   文件 {sz:.0f} MiB')
    os.remove(out)
    del conv
print(f'  (加载 fp32 权重本身 {t_load*1000:.0f} ms)')
