import torch, glob, os
p = '/root/autodl-tmp/minimind/checkpoints/pretrain_768_resume.pth'
ck = torch.load(p, map_location='cpu', weights_only=False)
sd = ck['model']
W = torch.cat([v.flatten() for k, v in sd.items() if 'weight' in k and v.dtype == torch.float32][:40])
print(f'分析样本: {W.numel():,} 个权重元素（取前 40 个权重张量）\n')

print(f'{"格式":<10}{"字节":>6}{"最大绝对误差":>16}{"平均相对误差":>16}{"非零变零":>12}')
print('-'*62)
w32 = W
for name, dt in [('fp16', torch.float16), ('bf16', torch.bfloat16)]:
    c = W.to(dt)
    back = c.float()
    err = (back - w32).abs()
    rel = (err / (w32.abs() + 1e-12))
    # 相对误差只在权重非零处有意义
    mask = w32.abs() > 1e-6
    zeros = ((w32 != 0) & (back == 0)).sum().item()
    print(f'{name:<10}{torch.tensor([], dtype=dt).element_size():>6}'
          f'{err.max().item():>16.3e}{rel[mask].mean().item():>16.3e}{zeros:>12}')

print('\n--- 权重数值范围 ---')
print(f'  |w| 最大 = {w32.abs().max().item():.4f}')
print(f'  |w| 均值 = {w32.abs().mean().item():.4e}')
print(f'  分位数: p50={w32.abs().median().item():.2e}  '
      f'p10={w32.abs().quantile(0.1).item():.2e}  p99={w32.abs().quantile(0.99).item():.2e}')

print('\n--- 极端值检查（fp16 的上下限）---')
print(f'  fp16 能表示的最大值 = 65504，最小值(正常) = 6.1e-5')
print(f'  本模型 |w| 超过 65504 的元素数 = {(w32.abs() > 65504).sum().item()}')
print(f'  本模型 |w| 小于 6.1e-5 的元素数 = {((w32.abs() < 6.1e-5) & (w32 != 0)).sum().item():,}'
      f'  ({((w32.abs() < 6.1e-5) & (w32 != 0)).sum().item()/w32.numel()*100:.2f}%)  ← fp16 下会变成次正规数')
