#!/usr/bin/env python3
"""全维度评测对比卡片"""
import json, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

R = json.load(open('/tmp/eval_full.json'))
M = [('mine_final', '我的最终'), ('mine_45000', '我的@45k'),
     ('mine_pre', '我的预训练'), ('author', '作者SFT')]

WM, HM = 1500, 1180
BG, CARD = (18, 20, 26), (30, 34, 44)
FG, MUT = (232, 236, 244), (140, 150, 168)
GOOD, BAD, WARN, BLUE = (94, 234, 212), (248, 113, 113), (251, 191, 36), (129, 161, 255)
COLS = [BLUE, GOOD, MUT, WARN]

img = Image.new('RGB', (WM, HM), BG)
d = ImageDraw.Draw(img)


def font(sz, bold=False):
    p = '/System/Library/Fonts/STHeiti Medium.ttc' if bold else '/System/Library/Fonts/STHeiti Light.ttc'
    try: return ImageFont.truetype(p, sz)
    except Exception: return ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc', sz)


F_T, F_H, F_L, F_S, F_TN = font(32, True), font(19, True), font(17), font(14), font(13)

d.text((40, 28), 'MiniMind 全维度评测对比', font=F_T, fill=FG)
d.text((40, 70), '7 大类 18 指标 · 留出集 dpo.jsonl(400) · 25 开放题 + 20 事实 + 20 算术 + 8 指令 + 4 多轮',
       font=F_S, fill=MUT)

ROWS = [
    ('A 留出集 loss',   'heldout', '{:.4f}', 'low',  0),
    ('A ppl',           'heldout', 'ppl',    'low',  1),
    ('B 事实正确率',     'fact',    'pct',    'high', 2),
    ('B 算术正确率',     'math',    'pct',    'high', 2),
    ('C EOS 停止率',    'eos',     'pct',    'high', 2),
    ('C 4-gram 重复率', 'rep4',    'pct1',   'low',  2),
    ('C distinct-1',    'd1',      '{:.2f}', 'high', 2),
    ('C distinct-2',    'd2',      '{:.2f}', 'high', 2),
    ('C 中英混杂率',    'mix',     'pct1',   'low',  2),
    ('C 平均字数',      'len',     '{:.0f}', None,   2),
    ('C 开头多样性',    'open_div','pct',    'high', 2),
    ('D 指令跟随率',    'instr',   'pct',    'high', 2),
    ('E 多轮记忆率',    'mem',     'pct',    'high', 2),
    ('F rep@温度0.3',   'stab',    'pct1',   'low',  3),
    ('F rep@温度1.1',   'stab',    'pct1',   'low',  3),
    ('G 生成速度',      'tps',     '{:.0f}', 'high', 2),
]

ty = 112
x0 = 40
c_model, c_val = 210, 128
header_y = ty
d.rounded_rectangle([x0, header_y, x0 + c_model + c_val*4, header_y + 38], 8, fill=(38, 42, 54))
d.text((x0 + 12, header_y + 9), '指标', font=F_H, fill=MUT)
for i, (_, lbl) in enumerate(M):
    xx = x0 + c_model + i*c_val
    tw = d.textlength(lbl, font=F_H)
    d.text((xx + c_val - tw - 8, header_y + 9), lbl, font=F_H, fill=COLS[i])


def cell(key, fmt, sub):
    out = []
    vals = []
    for n, _ in M:
        if key == 'stab':
            v = R[n]['stab']['0.3' if sub == 3 and False else ('0.3' if True else '0.3')][0]
        else:
            v = R[n][key]
        vals.append(v)
    for n, _ in M:
        if key == 'stab':
            v = R[n]['stab']['0.3'][0]
        else:
            v = R[n][key]
        if fmt == 'pct': s = f'{v*100:.0f}%'
        elif fmt == 'pct1': s = f'{v*100:.1f}%'
        elif fmt == 'ppl': s = f'{math.exp(v):.2f}'
        elif fmt == '{:.0f}': s = f'{v:.0f}'
        else: s = fmt.format(v)
        out.append(s)
    return out, vals


for ri, (label, key, fmt, mode, group) in enumerate(ROWS):
    ry = ty + 46 + ri * 30
    if ri % 2 == 1:
        d.rounded_rectangle([x0, ry - 3, x0 + c_model + c_val*4, ry + 25], 4, fill=(24, 27, 35))
    d.text((x0 + 12, ry + 1), label, font=F_L, fill=FG if group < 3 else MUT)
    if key == 'stab':
        cells = []
        for n, _ in M:
            t = '0.3' if '0.3' in label else '1.1'
            cells.append(f'{R[n]["stab"][t][0]*100:.1f}%')
        vals = [R[n]['stab']['0.3' if '0.3' in label else '1.1'][0] for n, _ in M]
    else:
        cells, vals = cell(key, fmt, group)
    tgt = None
    if mode:
        tgt = min(vals) if mode == 'low' else max(vals)
    for i, s in enumerate(cells):
        xx = x0 + c_model + i*c_val
        tw = d.textlength(s, font=F_H)
        col = GOOD if (tgt is not None and abs(vals[i]-tgt) < 1e-9) else FG
        d.text((xx + c_val - tw - 8, ry - 1), s, font=F_H, fill=col)

# ---- 三条矛盾解读 ----
by = ty + 46 + len(ROWS)*30 + 26
d.rounded_rectangle([x0, by, WM - 40, HM - 26], 10, fill=(44, 36, 28))
lines = [
    ('① loss 与正确率彻底背离', WARN),
    ('    作者留出 loss 低 15%（1.9574 vs 2.3079），但事实正确率只有 20%，我的 @45k 是 80%。', FG),
    ('    推测：我的模型在 sft_t2t_mini 上把常见事实问答拟合得更狠；作者若用更全的 sft_t2t，事实被稀释。', MUT),
    ('② 作者唯一明显强的地方是指令跟随', WARN),
    ('    作者 6/8（"用一句话回答"2/2、"10字以内"2/2）；我的都是 3/8，"一句话"约束 0/2 全失败。', FG),
    ('    约束类指令需要更多样的指令数据，不是靠 SFT 常见问答能学到的。', MUT),
    ('③ 我的 @45k 是唯一温度稳定的模型', WARN),
    ('    rep@t=1.1 ÷ rep@t=0.3：我的最终 9.9x（温度一高就重复），@45k 仅 1.3x，作者 0.2x。', FG),
    ('    且 @45k 在多轮记忆 4/4、事实 80%、算术 35% 上全面优于最终版 —— 再次印证后期退化。', MUT),
]
for i, (t, c) in enumerate(lines):
    d.text((x0 + 16, by + 14 + i*26), t, font=F_TN if i % 3 else F_L, fill=c)

img.save('/Users/apple/Obsidian_Vault/LLM_Projects/MiniMind/reports/full_eval.png', 'PNG')
print('saved reports/full_eval.png', img.size)
