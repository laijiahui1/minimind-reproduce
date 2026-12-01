#!/usr/bin/env python3
"""DPO 1-epoch 训练曲线（loss / margin / reward accuracy 三联图）"""
import re, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LOG = '/tmp/dpo_1ep.log'
OUT = '/Users/apple/Obsidian_Vault/LLM_Projects/MiniMind/reports/dpo_1ep_curve.png'
VAL = [(240,0.6925,0.548),(500,0.6909,0.626),(1000,0.6872,0.690),
       (1620,0.6845,0.702),(2084,0.6842,0.688)]

PAT = re.compile(r'Epoch:\[\d+/\d+\]\((\d+)/(\d+)\), loss: ([\d.]+), dpo_loss: ([\d.]+), '
                 r'margin: ([-\d.]+), racc: ([\d.]+)')
st, loss, marg, racc = [], [], [], []
for line in open(LOG):
    m = PAT.search(line)
    if m:
        st.append(int(m.group(1))); loss.append(float(m.group(3)))
        marg.append(float(m.group(5))); racc.append(float(m.group(6)))
st, loss, marg, racc = map(np.array, (st, loss, marg, racc))
st, loss, marg, racc = st[:-1], loss[:-1], marg[:-1], racc[:-1]  # 剔除最后 2 样本的残缺 batch
n = len(st)
print(f'{n} 个日志点, step {st[0]}~{st[-1]}')


def ma(x, w):
    w = max(3, min(w, len(x) // 3 * 2 + 1))
    return np.convolve(np.pad(x, (w//2, w-1-w//2), mode='edge'), np.ones(w)/w, mode='valid')


SM = ma(loss, 25); SG = ma(marg, 25); SA = ma(racc, 25)

WM, HM = 1500, 1120
BG, CARD = (18, 20, 26), (30, 34, 44)
FG, MUT = (232, 236, 244), (140, 150, 168)
BLUE, WARN, GOOD, PINK = (129, 161, 255), (251, 191, 36), (94, 234, 212), (248, 113, 113)
img = Image.new('RGB', (WM, HM), BG); d = ImageDraw.Draw(img)


def font(sz, bold=False):
    p = '/System/Library/Fonts/STHeiti Medium.ttc' if bold else '/System/Library/Fonts/STHeiti Light.ttc'
    try: return ImageFont.truetype(p, sz)
    except Exception: return ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc', sz)


F_T, F_B, F_L, F_S, F_TN = font(32, True), font(40, True), font(18), font(14), font(13)
d.text((40, 26), 'DPO 训练曲线 · 1 epoch（2,084 步）', font=F_T, fill=FG)
d.text((40, 68), 'base = SFT@45000 · bs=8 · seq=1024 · lr=4e-8 · β=0.15 · torch.compile · 训练集 16,666 对',
       font=F_S, fill=MUT)

# 三个概要卡
cards = [('dpo loss 最低', f'{loss.min():.4f}', BLUE, 'step %d 处' % st[loss.argmin()]),
         ('margin 峰值（滑动）', f'{ma(marg,25).max():+.3f}', WARN, 'step %d' % st[ma(marg,25).argmax()]),
         ('racc 前段 vs 末段', f'{racc[:len(racc)//3].mean():.3f}→{racc[-len(racc)//3:].mean():.3f}', GOOD, '略降 = 轻微过拟合')]
for i, (lab, val, col, sub) in enumerate(cards):
    x = 40 + i * 355
    d.rounded_rectangle([x, 104, x + 335, 190], 12, fill=CARD)
    d.text((x + 18, 116), lab, font=F_L, fill=MUT)
    d.text((x + 18, 140), val, font=F_B, fill=col)
    d.text((x + 200, 156), sub, font=F_TN, fill=MUT)

X0, X1 = 105, WM - 55


def panel(y0, h, ys, ysmooth, color, title, note, ymin=None, ymax=None, hlines=()):
    d.text((40, y0 - 24), title, font=F_L, fill=FG)
    if note: d.text((40 + d.textlength(title, font=F_L) + 14, y0 - 21), note, font=F_TN, fill=MUT)
    lo = ys.min() if ymin is None else ymin
    hi = ys.max() if ymax is None else ymax
    pad = (hi - lo) * 0.1 or 1
    lo, hi = lo - pad, hi + pad
    for g in range(5):
        gy = y0 + h * g / 4
        d.line([X0, gy, X1, gy], fill=(40, 44, 56), width=1)
        tx = f'{hi - (hi-lo)*g/4:.3f}' if hi - lo < 10 else f'{hi - (hi-lo)*g/4:.1f}'
        d.text((X0 - 10 - d.textlength(tx, font=F_TN), gy - 8), tx, font=F_TN, fill=MUT)
    px = X0 + (st - st[0]) / (st[-1] - st[0]) * (X1 - X0)
    py = y0 + h - (ys - lo) / (hi - lo) * h
    d.line(list(zip(px.tolist(), py.tolist())), fill=(*[c//3 for c in color],), width=1)
    ps = y0 + h - (ysmooth - lo) / (hi - lo) * h
    d.line(list(zip(px.tolist(), ps.tolist())), fill=color, width=3)
    xm = X0 + (1000 - st[0]) / (st[-1] - st[0]) * (X1 - X0)
    for yy in range(int(y0), int(y0 + h), 10):
        d.line([xm, yy, xm, min(yy + 5, y0 + h)], fill=(251, 191, 36), width=1)
    d.text((xm + 6, y0 + 4), 'step 1000 最佳停止点', font=F_TN, fill=WARN)
    for yv, lab in hlines:
        yy = y0 + h - (yv - lo) / (hi - lo) * h
        if y0 <= yy <= y0 + h:
            for xx in range(X0, X1, 12):
                d.line([xx, yy, xx + 6, yy], fill=(90, 98, 116), width=1)
            d.text((X1 - 90, yy - 16), lab, font=F_TN, fill=MUT)


panel(240, 220, loss, SM, BLUE, 'dpo loss（细线原始 / 粗线滑动平均）',
      'step 1000 触底后轻微回升', ymin=0.3)
panel(520, 220, marg, SG, WARN, 'implicit margin（chosen − rejected 的对数比差）',
      '持续上升 = 模型越来越自信', hlines=((0, 'margin=0'),))
panel(800, 220, racc, SA, GOOD, 'reward accuracy（正确排序比例，滑动平均）',
      'step 400 后基本走平，末段略降')

# 验证集标注
vy = 1030
d.rounded_rectangle([40, vy - 12, WM - 40, HM - 20], 10, fill=(44, 36, 28))
d.text((56, vy), '留出集（500 对）验证：', font=F_L, fill=WARN)
txt = '   '.join(f'step{s}: racc {r:.3f}' for s, l, r in VAL)
d.text((56, vy + 26), txt, font=F_TN, fill=FG)
d.text((56, vy + 48), 'val_loss 0.6925→0.6842 单调下降；val_racc 0.548→0.690(step1000)→0.688(step2084)。'
                      '训练集上 loss 在 step 980 触底(0.4675)后回升到 0.62，racc 0.738→0.693 = 轻微训练集过拟合，泛化持平', font=F_TN, fill=MUT)

img.save(OUT, 'PNG')
print('saved', OUT)
print(f'loss {loss[0]:.4f}→{loss[-1]:.4f}  margin {marg[0]:+.3f}→{marg[-1]:+.3f}  racc 均值 {racc.mean():.3f}')
