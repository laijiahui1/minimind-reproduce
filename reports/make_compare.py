#!/usr/bin/env python3
"""四模型评测对比卡片"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DATA = [
    # name,                loss,   ppl,   fact(0-1), rep,  eos,  len
    ('我的 SFT 最终版',      2.3079, 10.05, 11/20,     0.088, 0.20, 202),
    ('我的 SFT @45000',    2.3088, 10.06, 11/20,     0.050, 0.40, 179),
    ('我的 Pretrain',       2.6178, 13.70, 0/20,      0.183, 0.30, 273),
    ('作者 SFT',            1.9574,  7.08, 8/20,      0.043, 0.60, 147),
]

WM, HM = 1400, 1020
BG, CARD = (18, 20, 26), (30, 34, 44)
FG, MUT = (232, 236, 244), (140, 150, 168)
GOOD, BAD, WARN, BLUE = (94, 234, 212), (248, 113, 113), (251, 191, 36), (129, 161, 255)
COLORS = [BLUE, GOOD, MUT, WARN]

img = Image.new('RGB', (WM, HM), BG)
d = ImageDraw.Draw(img)


def font(sz, bold=False):
    p = '/System/Library/Fonts/STHeiti Medium.ttc' if bold else '/System/Library/Fonts/STHeiti Light.ttc'
    try:
        return ImageFont.truetype(p, sz)
    except Exception:
        return ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc', sz)


F_T, F_BIG, F_L, F_S, F_TN = font(34, True), font(22, True), font(18), font(15), font(13)

d.text((44, 32), 'MiniMind 四模型评测对比', font=F_T, fill=FG)
d.text((44, 78), '留出集 = dpo.jsonl（400 条，未参与 SFT 训练）· 生成 = 30 prompt · 贪心/采样混合',
       font=F_S, fill=MUT)

# ---- 表格 ----
COLS = [('模型', 300, 'l'), ('留出 loss', 150, 'r'), ('ppl', 110, 'r'),
        ('事实正确', 130, 'r'), ('重复率', 120, 'r'), ('EOS停止', 120, 'r'), ('字数', 90, 'r')]
ty = 130
x = 44
xs = []
for name, w, _ in COLS:
    xs.append((x, w))
    x += w

d.rounded_rectangle([44, ty - 10, WM - 44, ty + 40], 8, fill=(38, 42, 54))
for (name, w, al), (xx, _) in zip(COLS, xs):
    tw = d.textlength(name, font=F_L)
    d.text((xx + (w - tw if al == 'r' else 0) - 12, ty), name, font=F_L, fill=MUT)

IDX = {'loss':1,'ppl':2,'fact':3,'rep':4,'eos':5,'len':6}
def best(col, better='low'):
    vals = [r[IDX[col]] for r in DATA]
    return min(vals) if better == 'low' else max(vals)

for i, (name, loss, ppl, fact, rep, eos, ln) in enumerate(DATA):
    ry = ty + 50 + i * 52
    if i % 2 == 1:
        d.rounded_rectangle([44, ry - 6, WM - 44, ry + 40], 6, fill=(24, 27, 35))
    cells = [name, f'{loss:.4f}', f'{ppl:.2f}', f'{int(fact*20)}/20',
             f'{rep*100:.1f}%', f'{eos*100:.0f}%', f'{ln}']
    for j, ((cname, w, al), (xx, _)) in enumerate(zip(COLS, xs)):
        v = cells[j]
        tw = d.textlength(v, font=F_BIG if j else F_L)
        col = FG
        if j == 0:
            d.ellipse([xx + 6, ry + 12, xx + 18, ry + 24], fill=COLORS[i])
            d.text((xx + 26, ry + 6), v, font=F_L, fill=FG)
            continue
        # 高亮最优
        if (j == 1 and loss == best('loss')) or (j == 2 and ppl == best('ppl')) \
           or (j == 3 and fact == best('fact', 'high')) or (j == 4 and rep == best('rep')) \
           or (j == 5 and eos == best('eos', 'high')):
            col = GOOD
        d.text((xx + w - tw - 12, ry + 4), v, font=F_BIG, fill=col)

# ---- 四个横向条形图 ----
def bar_block(y0, title, key, vals, best_mode, fmt, note=''):
    d.text((44, y0), title, font=F_L, fill=FG)
    if note:
        d.text((44 + d.textlength(title, font=F_L) + 12, y0 + 3), note, font=F_TN, fill=MUT)
    x0, x1 = 300, WM - 90
    vmax = max(vals) * 1.12
    for i, (v, (name, *_)) in enumerate(zip(vals, DATA)):
        yy = y0 + 30 + i * 30
        bw = (v / vmax) * (x1 - x0)
        d.text((44, yy - 2), name, font=F_TN, fill=MUT)
        d.rounded_rectangle([x0, yy, x1, yy + 16], 4, fill=(40, 44, 56))
        c = GOOD if ((v == min(vals)) if best_mode == 'low' else (v == max(vals))) else COLORS[i]
        d.rounded_rectangle([x0, yy, x0 + max(bw, 2), yy + 16], 4, fill=c)
        lab = fmt.format(v)
        d.text((x0 + bw + 8, yy - 2), lab, font=F_TN, fill=FG)


bar_block(400, '留出集 loss（越低越好）', 'loss', [r[1] for r in DATA], 'low', '{:.4f}',
          '← 真·留出数据，最可信的泛化指标')
bar_block(570, 'EOS 停止率（越高越好）', 'eos', [r[5] for r in DATA], 'high', '{:.0%}',
          '← 越低代表模型"不会停"，会一直说下去')
bar_block(740, '4-gram 重复率（越低越好）', 'rep', [r[4] for r in DATA], 'low', '{:.1%}')

# ---- 关键结论 ----
d.rounded_rectangle([44, 890, WM - 44, 985], 10, fill=(46, 38, 30))
concl = [
    '① 留出集上作者领先 15%（1.9574 vs 2.3079）—— 这次是真·留出数据，差距是真实的泛化能力差距',
    '② 但事实正确率我更高（11/20 vs 8/20）—— 再次证明 loss 低 ≠ 答得对',
    '③ @45000 快照在生成指标上全面优于最终版：EOS 停止 40% vs 20%，重复率 5.0% vs 8.8%',
]
for i, t in enumerate(concl):
    d.text((58, 900 + i * 27), t, font=F_TN, fill=(255, 220, 180))

img.save('/Users/apple/Obsidian_Vault/LLM_Projects/MiniMind/reports/model_compare.png', 'PNG')
print('saved reports/model_compare.png', img.size)
