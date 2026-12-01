#!/usr/bin/env python3
"""MiniMind 训练进度卡片生成器（通用版，支持 pretrain / sft / 任意 train_*.py 日志）

用法:
  python reports/make_card.py --log /tmp/sft_log.txt \
      --title "MiniMind SFT 进度" \
      --config "RTX 4090 · bs=16 × accum=1 · seq 768 · torch.compile" \
      --out reports/sft_progress.png [--badge "torch.compile 1.66x"]
"""
import argparse, os, re
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument('--log', required=True)
ap.add_argument('--title', default='MiniMind 训练进度')
ap.add_argument('--config', default='')
ap.add_argument('--out', default='reports/progress.png')
ap.add_argument('--badge', default='')
ap.add_argument('--footer', default='')
ap.add_argument('--iters', type=int, default=0, help='每个 epoch 的总 micro-batch 数（必填，日志推不出）')
ap.add_argument('--epochs', type=int, default=0, help='总 epoch 数（必填）')
a = ap.parse_args()

PAT = re.compile(
    r'Epoch:\[(\d+)/(\d+)\]\((\d+)/(\d+)\), loss: ([\d.]+), '
    r'logits_loss: ([\d.]+), aux_loss: ([\d.]+), lr: ([\d.e+-]+), '
    r'epoch_time: ([\d.]+)min'
)

eps, steps, losses, lrs, etas = [], [], [], [], []
with open(a.log) as f:
    for line in f:
        m = PAT.search(line)
        if not m:
            continue
        ep, _te, st, _ts, loss, _ll, _aux, lr, eta = m.groups()
        eps.append(int(ep)); steps.append(int(st)); losses.append(float(loss))
        lrs.append(float(lr)); etas.append(float(eta))

if not losses:
    raise SystemExit(f'日志里没有可解析的进度行: {a.log}')

iters = a.iters or max(steps)
total_ep = a.epochs or max(eps)
gstep = np.array([(e - 1) * iters + s for e, s in zip(eps, steps)], dtype=float)
loss = np.array(losses)
lr = np.array(lrs)


def movavg(x, w):
    if w < 2 or len(x) < w:
        return x.copy()
    pl, pr = w // 2, w - 1 - w // 2
    return np.convolve(np.pad(x, (pl, pr), mode='edge'), np.ones(w) / w, mode='valid')


W = max(5, len(loss) // 80)
smooth = movavg(loss, W)

cur_step, cur_ep = steps[-1], eps[-1]
cur_loss, cur_lr, cur_eta = losses[-1], lrs[-1], etas[-1]
prog_all = (cur_ep - 1 + cur_step / iters) / total_ep
prog_ep = cur_step / iters

WM, HM = 1400, 920
BG, CARD = (18, 20, 26), (30, 34, 44)
FG, MUT = (232, 236, 244), (140, 150, 168)
ACC, ACC2, WARN = (94, 234, 212), (129, 161, 255), (251, 191, 36)
PINK = (248, 113, 113)

img = Image.new('RGB', (WM, HM), BG)
d = ImageDraw.Draw(img)


def font(sz, bold=False):
    p = '/System/Library/Fonts/STHeiti Medium.ttc' if bold else '/System/Library/Fonts/STHeiti Light.ttc'
    try:
        return ImageFont.truetype(p, sz)
    except Exception:
        return ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc', sz)


F_TITLE, F_BIG, F_LAB, F_SM, F_TINY = font(34, True), font(50, True), font(19), font(16), font(13)

d.text((44, 34), a.title, font=F_TITLE, fill=FG)
if a.config:
    d.text((44, 80), a.config, font=F_SM, fill=MUT)
tag = 'DONE' if prog_all >= 0.9999 else 'LIVE'
d.text((WM - 44 - d.textlength(tag, font=font(16, True)), 52), tag,
       font=font(16, True), fill=ACC if tag == 'DONE' else PINK)
if a.badge:
    bw_ = d.textlength(a.badge, font=font(14, True))
    d.rounded_rectangle([WM - 60 - bw_, 84, WM - 44, 108], 6, fill=(46, 82, 76))
    d.text((WM - 44 - bw_ - 8, 89), a.badge, font=font(14, True), fill=ACC)

stats = [
    ('总体进度', f'{prog_all*100:.1f}%', ACC),
    ('本 epoch', f'{prog_ep*100:.1f}%', ACC2),
    ('当前 loss', f'{cur_loss:.4f}', WARN),
    ('剩余时间', f'~{cur_eta:.0f} min' if cur_eta > 0.5 else '完成', FG),
]
bx, by, bw, bh, gap = 44, 122, 316, 108, 16
for i, (label, val, color) in enumerate(stats):
    x = bx + i * (bw + gap)
    d.rounded_rectangle([x, by, x + bw, by + bh], 14, fill=CARD)
    d.text((x + 20, by + 16), label, font=F_LAB, fill=MUT)
    d.text((x + 20, by + 44), val, font=F_BIG, fill=color)

pby = by + bh + 22
d.rounded_rectangle([44, pby, WM - 44, pby + 12], 6, fill=(44, 48, 60))
fillw = int((WM - 88) * prog_all)
if fillw > 0:
    d.rounded_rectangle([44, pby, 44 + fillw, pby + 12], 6, fill=ACC)
for e in range(1, total_ep):
    tx = 44 + int((WM - 88) * e / total_ep)
    d.line([tx, pby - 4, tx, pby + 16], fill=(90, 98, 116), width=2)
d.text((44, pby + 24), f'Epoch {cur_ep}/{total_ep}  ·  step {cur_step:,} / {iters:,}  '
                       f'·  已更新 {int(gstep[-1])//8:,.0f} 次  ·  lr {cur_lr:.4e}',
       font=F_SM, fill=MUT)

x0, x1 = 100, WM - 60
y_l, h_l = 330, 250
ymin, ymax = 0.0, float(np.percentile(loss, 99.5)) * 1.05
d.text((44, y_l - 26), 'loss（细线=原始，粗线=滑动平均）', font=F_LAB, fill=FG)
for g in range(5):
    gy = y_l + h_l * g / 4
    d.line([x0, gy, x1, gy], fill=(40, 44, 56), width=1)
    tx = f'{ymax - (ymax - ymin) * g / 4:.1f}'
    d.text((x0 - 12 - d.textlength(tx, font=F_TINY), gy - 8), tx, font=F_TINY, fill=MUT)
px = x0 + (gstep - 1) / max(gstep.max() - 1, 1) * (x1 - x0)
py = y_l + h_l - (loss - ymin) / (ymax - ymin) * h_l
d.line(list(zip(px.tolist(), py.tolist())), fill=(70, 80, 100), width=1)
pys = y_l + h_l - (smooth - ymin) / (ymax - ymin) * h_l
d.line(list(zip(px.tolist(), pys.tolist())), fill=WARN, width=3)
d.text((px[-1] - 44, pys[-1] - 24), f'{smooth[-1]:.3f}', font=F_TINY, fill=WARN)
for e in range(1, total_ep):
    sx = x1 - (gstep.max() - e * iters) / max(gstep.max() - 1, 1) * (x1 - x0)
    d.line([sx, y_l, sx, y_l + h_l], fill=(90, 98, 116), width=1)
    d.text((sx + 6, y_l + 6), f'epoch{e+1}', font=F_TINY, fill=MUT)

y_r, h_r = 660, 170
lmax = lr.max() * 1.05
d.text((44, y_r - 26), 'learning rate（cosine 退火）', font=F_LAB, fill=FG)
for g in range(4):
    gy = y_r + h_r * g / 3
    d.line([x0, gy, x1, gy], fill=(40, 44, 56), width=1)
    tx = f'{lmax * (1 - g / 3):.1e}'
    d.text((x0 - 12 - d.textlength(tx, font=F_TINY), gy - 8), tx, font=F_TINY, fill=MUT)
pyr = y_r + h_r - lr / lmax * h_r
d.line(list(zip(px.tolist(), pyr.tolist())), fill=ACC2, width=3)
d.text((px[-1] - 60, pyr[-1] - 24), f'{lr[-1]:.3e}', font=F_TINY, fill=ACC2)

d.text((44, HM - 34), a.footer or f'日志 {len(losses):,} 条采样',
       font=F_TINY, fill=(100, 110, 128))

os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
img.save(a.out, 'PNG')
print(f'saved: {a.out}')
print(f'progress={prog_all*100:.2f}%  epoch={cur_ep}/{total_ep}  step={cur_step:,}/{iters:,}  '
      f'loss={cur_loss}  smooth={smooth[-1]:.3f}  lr={cur_lr}  eta={cur_eta}min')
