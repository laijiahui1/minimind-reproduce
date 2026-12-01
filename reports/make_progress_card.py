#!/usr/bin/env python3
"""从预训练日志生成进度卡片（Pillow 直接绘制，无需 matplotlib）"""
import re, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LOG = '/tmp/pretrain_log.txt'
OUT = '/Users/apple/Obsidian_Vault/LLM_Projects/MiniMind/reports/pretrain_progress.png'

PAT = re.compile(
    r'Epoch:\[(\d+)/(\d+)\]\((\d+)/(\d+)\), loss: ([\d.]+), '
    r'logits_loss: ([\d.]+), aux_loss: ([\d.]+), lr: ([\d.e+-]+), '
    r'epoch_time: ([\d.]+)min'
)

eps, steps, losses, lrs, etas = [], [], [], [], []
with open(LOG) as f:
    for line in f:
        m = PAT.search(line)
        if not m:
            continue
        ep, tot_ep, st, tot_st, loss, _ll, _aux, lr, eta = m.groups()
        eps.append(int(ep)); steps.append(int(st)); losses.append(float(loss))
        lrs.append(float(lr)); etas.append(float(eta))

iters = max(steps)
total_ep = max(eps)
gstep = np.array([(e - 1) * iters + s for e, s in zip(eps, steps)], dtype=float)
loss = np.array(losses)
lr = np.array(lrs)

# 平滑（滑动平均，边缘复制填充，避免尾部被零稀释）
def movavg(x, w):
    if w < 2 or len(x) < w:
        return x.copy()
    pad_l, pad_r = w // 2, w - 1 - w // 2
    padded = np.pad(x, (pad_l, pad_r), mode='edge')
    return np.convolve(padded, np.ones(w) / w, mode='valid')

W = max(5, len(loss) // 80)
smooth = movavg(loss, W)

cur_step, cur_ep = steps[-1], eps[-1]
cur_loss, cur_lr, cur_eta = losses[-1], lrs[-1], etas[-1]
prog_all = (cur_ep - 1 + cur_step / iters) / total_ep
prog_ep = cur_step / iters

# ---------- 画布 ----------
WM, HM = 1400, 920
BG = (18, 20, 26)
CARD = (30, 34, 44)
FG = (232, 236, 244)
MUT = (140, 150, 168)
ACC = (94, 234, 212)
ACC2 = (129, 161, 255)
WARN = (251, 191, 36)

img = Image.new('RGB', (WM, HM), BG)
d = ImageDraw.Draw(img)

def font(sz, bold=False):
    p = '/System/Library/Fonts/STHeiti Medium.ttc' if bold else '/System/Library/Fonts/STHeiti Light.ttc'
    try:
        return ImageFont.truetype(p, sz)
    except Exception:
        return ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc', sz)

F_TITLE, F_BIG, F_LAB, F_SM, F_TINY = font(34, True), font(50, True), font(19), font(16), font(13)

# 标题
d.text((44, 34), 'MiniMind 预训练进度', font=F_TITLE, fill=FG)
d.text((44, 80), f'RTX 4090 · bs=32 × accum=8 · 63.9M params · bf16 · epochs={total_ep}',
       font=F_SM, fill=MUT)
d.text((WM - 44 - d.textlength('LIVE', font=F_SM), 52), 'LIVE', font=font(16, True), fill=(248, 113, 113))

# ---------- 四个统计卡 ----------
stats = [
    ('总体进度', f'{prog_all*100:.1f}%', ACC),
    ('本 epoch',  f'{prog_ep*100:.1f}%', ACC2),
    ('当前 loss', f'{cur_loss:.4f}', WARN),
    ('剩余时间',  f'~{cur_eta:.0f} min', FG),
]
bx, by, bw, bh, gap = 44, 122, 316, 108, 16
for i, (label, val, color) in enumerate(stats):
    x = bx + i * (bw + gap)
    d.rounded_rectangle([x, by, x + bw, by + bh], 14, fill=CARD)
    d.text((x + 20, by + 16), label, font=F_LAB, fill=MUT)
    d.text((x + 20, by + 44), val, font=F_BIG, fill=color)

# 全局进度条
pby = by + bh + 22
d.rounded_rectangle([44, pby, WM - 44, pby + 12], 6, fill=(44, 48, 60))
fillw = int((WM - 88) * prog_all)
if fillw > 0:
    d.rounded_rectangle([44, pby, 44 + fillw, pby + 12], 6, fill=ACC)
# epoch 分隔刻度
for e in range(1, total_ep):
    tx = 44 + int((WM - 88) * e / total_ep)
    d.line([tx, pby - 4, tx, pby + 16], fill=(90, 98, 116), width=2)

d.text((44, pby + 24), f'Epoch {cur_ep}/{total_ep}  ·  step {cur_step:,} / {iters:,}  '
                       f'·  已更新 {gstep[-1]//8:,.0f} 次  ·  lr {cur_lr:.4e}',
       font=F_SM, fill=MUT)


def draw_chart(y0, h, xs, ys, color, title, fmt):
    x0, x1 = 100, WM - 60
    yy1 = y0 + h
    d.text((44, y0 - 26), title, font=F_LAB, fill=FG)
    # 网格
    for g in range(5):
        gy = y0 + h * g / 4
        d.line([x0, gy, x1, gy], fill=(40, 44, 56), width=1)
        v = ymax - (ymax - ymin) * g / 4
        d.text((x0 - 12 - d.textlength(fmt.format(v), font=F_TINY), gy - 8),
               fmt.format(v), font=F_TINY, fill=MUT)
    ymin_, ymax_ = ys.min(), ys.max()
    if ymax_ - ymin_ < 1e-9:
        ymax_ = ymin_ + 1
    px = x0 + (xs - xs.min()) / (xs.max() - xs.min() + 1e-9) * (x1 - x0)
    py = yy1 - (ys - ymin_) / (ymax_ - ymin_) * h
    pts = list(zip(px.tolist(), py.tolist()))
    d.line(pts, fill=color, width=2)
    # 末端标记
    d.ellipse([pts[-1][0] - 4, pts[-1][1] - 4, pts[-1][0] + 4, pts[-1][1] + 4],
              fill=color, outline=BG)
    d.text((pts[-1][0] - 46, pts[-1][1] - 22), fmt.format(ys[-1]), font=F_TINY, fill=color)


y_l, h_l = 330, 250
ymin, ymax = 0.0, float(np.percentile(loss, 99.5)) * 1.05
x0, x1 = 100, WM - 60
for g in range(5):
    gy = y_l + h_l * g / 4
    d.line([x0, gy, x1, gy], fill=(40, 44, 56), width=1)
    v = ymax - (ymax - ymin) * g / 4
    tx = f'{v:.1f}'
    d.text((x0 - 12 - d.textlength(tx, font=F_TINY), gy - 8), tx, font=F_TINY, fill=MUT)
d.text((44, y_l - 26), 'loss（细线=原始，粗线=滑动平均）', font=F_LAB, fill=FG)
px = x0 + (gstep - 1) / max(gstep.max() - 1, 1) * (x1 - x0)
py = y_l + h_l - (loss - ymin) / (ymax - ymin) * h_l
d.line(list(zip(px.tolist(), py.tolist())), fill=(70, 80, 100), width=1)
pys = y_l + h_l - (smooth - ymin) / (ymax - ymin) * h_l
d.line(list(zip(px.tolist(), pys.tolist())), fill=WARN, width=3)
d.text((px[-1] - 44, pys[-1] - 24), f'{smooth[-1]:.3f}', font=F_TINY, fill=WARN)
# epoch 分隔
for e in range(1, total_ep):
    sx = x1 - (gstep.max() - e * iters) / max(gstep.max() - 1, 1) * (x1 - x0)
    d.line([sx, y_l, sx, y_l + h_l], fill=(90, 98, 116), width=1)
    d.text((sx + 6, y_l + 6), f'epoch{e+1}', font=F_TINY, fill=MUT)

y_r, h_r = 660, 170
lmin, lmax = 0.0, lr.max() * 1.05
for g in range(4):
    gy = y_r + h_r * g / 3
    d.line([x0, gy, x1, gy], fill=(40, 44, 56), width=1)
    tx = f'{lmax - (lmax - lmin) * g / 3:.1e}'
    d.text((x0 - 12 - d.textlength(tx, font=F_TINY), gy - 8), tx, font=F_TINY, fill=MUT)
d.text((44, y_r - 26), 'learning rate（cosine 退火）', font=F_LAB, fill=FG)
pyr = y_r + h_r - (lr - lmin) / (lmax - lmin) * h_r
d.line(list(zip(px.tolist(), pyr.tolist())), fill=ACC2, width=3)
d.text((px[-1] - 60, pyr[-1] - 24), f'{lr[-1]:.3e}', font=F_TINY, fill=ACC2)

d.text((44, HM - 34),
       f'日志 {len(losses):,} 条采样 · 峰值吞吐 12.67 步/秒 · MFU ≈ 32%',
       font=F_TINY, fill=(100, 110, 128))

import os
os.makedirs(os.path.dirname(OUT), exist_ok=True)
img.save(OUT, 'PNG')
print('saved:', OUT, img.size)
print(f'progress={prog_all*100:.2f}%  epoch={cur_ep} step={cur_step} loss={cur_loss} lr={cur_lr} eta={cur_eta}min')
