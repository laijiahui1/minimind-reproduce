# MiniMind 学习路线图（逐步 + 定位到行）

> 配合 `STUDY_GUIDE.md` 使用：那份是"五天概览 + 上云"，这份是**逐文件、逐行**的学习路线。
> 全部行号基于当前仓库版本（`minimind-3` 主线，2026-11 拉取）。若日后更新导致行号偏移，按函数名搜。

---

## 全景图：数据怎么变成一个能聊天的模型

```
原始 jsonl
   │
   ├─ pretrain_t2t_mini.jsonl ──► PretrainDataset ──┐  只学"接龙"，label = 下一个 token
   │                                                │
   ├─ sft_t2t_mini.jsonl ─────► SFTDataset ─────────┤  学对话格式，label 只算 assistant
   │                            (+chat_template)     │
   │                                                ▼
   │                                        MiniMindForCausalLM
   │                                     (8 层 Transformer Decoder)
   │                                                │
   │            ┌───────────────────────────────────┤
   │            ▼                                   ▼
   │      pretrain_768.pth ──► full_sft_768.pth ──► dpo_768.pth
   │                                    │               │
   │                                    ├──► lora_*.pth │
   │                                    └──► grpo_768.pth / ppo_actor_768.pth
   │                                                    │
   └─ dpo.jsonl / rlaif.jsonl ──────────────────────────┘
                                                       │
                                                       ▼
                                            eval_llm.py（命令行）
                                            serve_openai_api.py（HTTP）
```

一句话记住每一阶段在改什么：

| 阶段 | 输入 | 学到的东西 | loss 长什么样 |
|---|---|---|---|
| Pretrain | 纯文本 | 词与词的统计规律、常识 | 全体 token 的交叉熵 |
| SFT | 多轮对话 | 按角色回话、跟随指令 | 只有 assistant 段的交叉熵 |
| DPO | 偏好对 | "哪种回答更好" | `-logσ(β·(Δpolicy − Δref))` |
| PPO/GRPO | prompt + 奖励 | 往高分方向试错 | `策略梯度 × 优势` |
| LoRA | 领域数据 | 小成本适配垂直场景 | 同 SFT，但只更新 0.3% 参数 |

---

## 阶段 0：环境与第一次跑通（1 小时）

**目标**：确认能用，建立"这东西有多大"的直觉。

```bash
cd ~/Desktop/MiniMind && source .venv/bin/activate

# 看模型规模
python -c "
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
m = MiniMindForCausalLM(MiniMindConfig())
print('总参数 %.1fM' % (sum(p.numel() for p in m.parameters())/1e6))
for n,p in m.named_parameters(): print(f'{n:50s} {tuple(p.shape)}')
" | head -20

# 跑推理
printf '1\n解释一下什么是梯度下降\n' | python eval_llm.py --load_from ./minimind-3
```

**要记住的数字**：
- 总参数 63.9M，其中 embedding/输出层占大头（词表 6400 × 768 × 2，且两者权重共享）
- 8 层，每层约 7M
- 权重存 fp16，一份 `.pth` 约 130 MB

---

## 阶段 1：分词器与对话模板（2 小时）

**为什么先读这个**：不理解 `<|im_start|>assistant\n` 这个字符串，后面 SFT 的 label 掩码就全是天书。

### 1.1 读 `minimind-3/chat_template.jinja`（40 行）

| 行 | 内容 | 要点 |
|---|---|---|
| 1–14 | `tools` 分支 | 有工具时，先拼一个 system 消息，把工具签名塞进 `<tools>...</tools>`，再要求用 `<tool_call>{"name":..., "arguments":...}</tool_call>` 回应 |
| 16–22 | 反向遍历找最后一条 user | 用来判断"多轮工具调用"里哪条是真正的用户提问 |
| 29–40 | assistant 分支 | 从 `reasoning_content` 或正文里切出 `<think>...</think>` 的内容，把它和最终答案分开拼 |

关键认知：**模型没有"思考模式开关"这个参数**。`open_thinking=1` 只是模板里预先写了 `<think>` 起始标签，模型顺着往下写而已。

### 1.2 读 `model/tokenizer_config.json`

搜三个东西：
- `"vocab_size"` 附近 → 6400
- `added_tokens` → 特殊 token 列表（`<|im_start|>` `<|im_end|>` `<think>` `</think>` `<tool_call>` `<tool_response>` `<pad>`）
- `chat_template` → 就是上面那个 jinja 文件的副本

### 1.3 动手

```bash
python - <<'PY'
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('./model')
msgs = [{"role":"user","content":"1+1等于几"},
        {"role":"assistant","content":"<think>\n简单加法\n</think>\n等于 2"}]
s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
print(repr(s))
print(tok(s, add_special_tokens=False).input_ids)
PY
```

**自测**：
1. 为什么词表只有 6400？（提示：算一下 6400×768×2 占 64M 的比例）
2. `add_generation_prompt=True` 和 `False` 差在哪里，为什么训练时用 False？

---

## 阶段 2：数据集——三种 label 构造方式（3 小时）

`dataset/lm_dataset.py`，260 行，是整个项目里**最值得逐行读**的文件。

### 2.1 `PretrainDataset`（40–59 行）

```python
tokens = [bos] + tok(text, max_length=max_length-2, truncation=True).input_ids + [eos]
input_ids = tokens + [pad]*(max_length-len(tokens))
labels = input_ids.clone()
labels[input_ids == pad_token_id] = -100        # ← 关键
```

要点：
- `max_length-2` 是给 BOS/EOS 留位
- `-100` 是 PyTorch `cross_entropy(ignore_index=-100)` 的约定值，pad 位置不算 loss
- labels 和 input_ids 完全相同 → **shift 发生在模型里**（见阶段 3.5）

### 2.2 `SFTDataset`（61–123 行）——最重要的 60 行

三段逻辑，按顺序：

**① `create_chat_prompt`（74–87）**：把 list[dict] 交给 `apply_chat_template`，`tokenize=False` 拿到字符串。工具调用字段 `tools` / `tool_calls` 从 JSON 字符串反序列化。

**② `generate_labels`（88–105）**：核心思路是**模式匹配**——

```python
self.bos_id = tok(f'{tok.bos_token}assistant\n')   # 即 <|im_start|>assistant\n
self.eos_id = tok(f'{tok.eos_token}\n')            # 即 <|im_end|>\n
```

然后在整条 `input_ids` 里滑动查找：遇到 `bos_id` 就打开"算 loss"开关，遇到 `eos_id` 就关上。开关之外的区域全部 `-100`。

> 这一招很朴素但极其有效：不需要显式记录每条消息的字符位置，直接靠特殊 token 定位。

**③ `__getitem__`（106–123）**：先 `pre_processing_chat`，再 `create_chat_prompt`，再 `post_processing_chat`，然后 tokenize、截断、pad，最后 `generate_labels`。

### 2.3 两个"数据增强"函数（9–38 行）

| 函数 | 行为 | 为什么 |
|---|---|---|
| `pre_processing_chat`（9–30） | 以 20% 概率在对话前插一条随机 system prompt | 防止模型只学会"无 system 时的说话方式"，推理时给了 system 就崩 |
| `post_processing_chat`（31–38） | 以 80% 概率删掉空的 `<think>\n\n</think>` | 让模型见过"想"和"不想"两种形态，配合 `open_thinking` 才能切换 |

### 2.4 DPO / RLAIF / AgentRL（125–260）

| 类 | 关键差别 |
|---|---|
| `DPODataset`（125） | 返回 `(x_chosen, y_chosen, x_rejected, y_rejected)` 四元组；两段共享同一个 prompt 前缀 |
| `RLAIFDataset`（199） | 只留 user 消息，assistant 内容为空——生成权交给 rollout |
| `AgentRLDataset`（230） | 多了 `gt`（标准答案），供规则奖励校验 |

### 2.5 动手（20 分钟，非常值得）

```bash
python - <<'PY'
import torch
from transformers import AutoTokenizer
from dataset.lm_dataset import SFTDataset
tok = AutoTokenizer.from_pretrained('./model')
ds = SFTDataset('./dataset/sft_t2t_mini.jsonl', tok, max_length=512)
x, y = ds[0]
# 只打印 label 不是 -100 的部分
mask = y != -100
print('总长', len(x), '算 loss 的 token 数', mask.sum().item())
print('----- 参与训练的部分 -----')
print(repr(tok.decode(x[mask])))
print('----- 被 mask 掉的前半段（user 提问）-----')
print(repr(tok.decode(x[~mask])[:200]))
PY
```

看到"被 mask 掉的是用户提问、参与训练的是 assistant 回答"，这一节就通了。

**自测**：
1. 如果把 user 段也纳入 loss，模型会学到什么坏习惯？
2. `max_length=512` 时，一条长对话被截断后，`generate_labels` 会不会漏掉未闭合的段落？

---

## 阶段 3：模型结构（6 小时，分五小节）

文件：`model/model_minimind.py`，292 行。**建议顺序：RMSNorm → RoPE → GQA → SwiGLU → MoE → Block → CausalLM**。

### 3.1 `RMSNorm`（50–60 行）

```python
return (self.weight * self.norm(x.float())).type_as(x)
```

两个细节：
- 先 `.float()` 再算：bf16 下 `x.pow(2).mean()` 容易丢精度
- 只有缩放没有平移（不像 LayerNorm），所以没有 bias

### 3.2 RoPE（62–90 行）

- `precompute_freqs_cis`（62–79）：一次性算好所有位置的 `cos/sin`，存成 buffer（`MiniMindModel.__init__` 里注册，`persistent=False` 表示不写进权重文件）
- 支持 YaRN：`rope_scaling` 非空时按 `f'(i)=f(i)((1-γ)+γ/s)` 插值，用来在**推理时**把上下文从 2048 外推到 32k，不用重训
- `apply_rotary_pos_emb`（80–85）：`q_embed = q*cos + rotate_half(q)*sin`

> 想不通 RoPE 的几何意义时，记住一句话就够用：**它把"第 i 个 token 和第 j 个 token 相差多少位"编码成向量旋转的角度**，所以注意力只依赖相对距离。

### 3.3 GQA Attention（91–135 行）——本文件的重点

| 行 | 做什么 |
|---|---|
| 93–104 | 8 个 Q 头、**4 个 K/V 头**、`head_dim = 768/8 = 96`；`q_norm`/`k_norm` 是逐头 RMSNorm（Qwen3 风格） |
| 106–109 | 投影后 reshape 成 `(B, T, heads, 96)` |
| 110 | **对 q、k 各做一次 head_dim 维度的 RMSNorm** ← 训练稳定性来自这里 |
| 111–112 | 施加 RoPE |
| 113–116 | 有 `past_key_value` 就拼接（KV cache，推理提速的关键） |
| 117 | `repeat_kv`（86–89）：4 个 KV 头复制成 8 个，**只复制索引不复制存储** |
| 118–120 | 走 SDPA 快路径的三个条件：有 flash、`seq_len>1`、KV cache 为空或无 mask |
| 121–124 | 否则手写：`scores = q@kᵀ/√d` + 上三角 `-inf` 掩码 + mask + softmax |

**要能回答**：
1. GQA 省的是显存还是算力？（答：省 KV cache 显存和显存带宽；FLOPs 几乎不变，因为 `repeat_kv` 后参与计算的还是 8 个头）
2. 为什么 `q_norm`/`k_norm` 在 RoPE 之前？
3. 快速路径的条件里为什么要求 `past_key_value is None`？

### 3.4 SwiGLU（136–147 行）

```python
return down_proj(act_fn(gate_proj(x)) * up_proj(x))
```

三个线性层而不是两个，中间维度 `hidden*π` 向上取 64 的倍数（768 → 2432）。这就是为什么配置里没有写死 `intermediate_size`。

### 3.5 MoE（148–182 行）

逐段看：

```python
scores = softmax(gate(x_flat))                       # 每个 token 对 4 个专家的打分
topk_weight, topk_idx = topk(scores, k=1)            # top-1 路由
if norm_topk_prob and k==1:
    topk_weight = top1 - top1.detach() + 1.0         # ← straight-through：前向恒为 1.0，梯度照样回传
for i, expert in enumerate(self.experts):
    mask = (topk_idx == i); y.index_add_(0, idx, expert(x[idx]) * weight)   # 按专家分桶
self.aux_loss = (load * scores.mean(0)).sum() * num_experts * coef          # 负载均衡
```

三个容易卡住的点：
1. **`top1 - top1.detach() + 1.0`** 是 trick：数值上前向等于 1.0，但反向有梯度，等于"权重固定，但仍然训练 gate"。如果不这么写，top-1 时 softmax 权重会让梯度消失。
2. **逐个专家 for 循环**，所以 MoE 训练比同参数 dense 慢（README 说慢约 50%）——不是理论算力问题，是 kernel 启停和 memcpy 开销。
3. **`aux_loss` 的 `elif self.training` 分支**：如果某个专家这一批一个 token 都没分到，`mask.any()` 为 False，为了让它的参数还留在计算图里（否则 DDP 会报"参数未参与前向"），加了 `y[0,0] += 0 * sum(p.sum() ...)`。

### 3.6 Block 与 CausalLM（183–260 行）

- `MiniMindBlock`（183–200）：Pre-Norm 残差，`x = x + attn(norm(x))`，`x = x + mlp(norm(x))`
- `MiniMindModel.forward`（212–236）：
  - `start_pos` 从 KV cache 长度推出来（推理时只前向新 token）
  - 循环结束后做最后一次 `norm`
  - 把各层 `aux_loss` 求和返回（只有 MoE 才有）
- `MiniMindForCausalLM.__init__`（243–250）：`if tie_word_embeddings: embed_tokens.weight = lm_head.weight` ← **参数共享，量化收益时必看**
- `forward`（251–261）：核心只有两行

```python
x, y = logits[..., :-1, :], labels[..., 1:]     # ← shift：用第 i 个位置预测第 i+1 个 token
loss = F.cross_entropy(x.view(-1, V), y.view(-1), ignore_index=-100)
```

- `generate`（262–292）：**手写的采样循环**，不要跳过。它把 top-k、top-p、repetition penalty、KV cache、EOS 提前退出全写在一屏里，比读 HF 的实现快得多。

### 3.7 动手

```bash
python - <<'PY'
import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
m = MiniMindForCausalLM(MiniMindConfig()).eval()
print('tie?', m.lm_head.weight is m.model.embed_tokens.weight)   # True

# 看 shift 后的 loss 对齐
x = torch.randint(0, 6400, (1, 8))
out = m(x, labels=x)
print('loss', round(out.loss.item(), 3), '≈ ln(6400) =', round(torch.log(torch.tensor(6400.)).item(), 3))

# 看 GQA 的 repeat 行为
from model.model_minimind import repeat_kv
k = torch.randn(1, 5, 4, 96)
print('repeat_kv', k.shape, '->', repeat_kv(k, 2).shape)    # (1,5,4,96) -> (1,5,8,96)
PY
```

**自测**：随机初始化时 loss ≈ ln(6400) = 8.76，实测 8.89，差值来自哪里？

---

## 阶段 4：预训练（3 小时）

`trainer/train_pretrain.py` 163 行，`trainer/trainer_utils.py` 208 行。

### 4.1 训练循环（23–70 行）

按执行顺序：

| 行 | 代码 | 作用 |
|---|---|---|
| 26–27 | `input_ids.to(args.device)` | 上卡 |
| 28–31 | `get_lr(...)` 后逐 param_group 赋值 | **每步手动设 lr**，不用 scheduler |
| 33–36 | `with autocast_ctx: loss = (res.loss + res.aux_loss)/accum` | MoE 的 aux loss 也要加进来 |
| 38 | `scaler.scale(loss).backward()` | fp16 时需要缩放防下溢；bf16 其实不必要，但代码统一写了 |
| 40–47 | 每 `accumulation_steps` 步才 `unscale → clip → step → update → zero_grad` | 梯度累积 |
| 49–57 | 日志：`loss` / `logits_loss` / `aux_loss` 分开打印 | 排障时先看哪个在涨 |
| 59–69 | 保存：`{k: v.half().cpu()}` + `lm_checkpoint(...)` | 权重存 fp16，checkpoint 存全量状态 |

### 4.2 学习率（`trainer_utils.py:42–43`）

```python
return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * current_step / total_steps)))
```

从 `0.55·lr` 开始、单调衰减到 `0.1·lr`，**没有 warmup**。这是刻意的小模型选择：64M 参数不需要漫长的预热。

### 4.3 断点续训（`trainer_utils.py:65–118`）

- 保存：模型 + 优化器 + scaler + epoch + step + wandb run id，文件名 `<weight>_<dim>_resume.pth`
- 恢复：`--from_resume 1`，会自动按**当前 GPU 数量**换算 step（跨卡数恢复）

### 4.4 初始化（`trainer_utils.py:120–133`）

```python
model = MiniMindForCausalLM(lm_config)
if from_weight != 'none':
    weights = torch.load(f'{save_dir}/{from_weight}_{hidden_size}{suffix}.pth')
    model.load_state_dict(weights, strict=False)     # ← strict=False
```

`strict=False` 的意义：从 pretrain 权重开始 SFT 时，权重名完全一致，用 False 只是容错（万一有新增 buffer 不会崩）。

### 4.5 默认超参与等效 batch

`batch_size=32 × accumulation_steps=8 = 256` 条序列/步，`max_seq_len=340`，即每步约 **87k token**。想提速度优先动 `batch_size`（受显存限制），想稳梯度动 `accumulation`。

**自测**：
1. 如果显存只够 batch 8，怎么保持等效 batch 256 而不改变收敛行为？
2. 为什么 `aux_loss` 要除以 `accumulation_steps`，而日志里又乘回来？

---

## 阶段 5：SFT（2 小时）

`trainer/train_full_sft.py` 164 行，与 pretrain **结构几乎一致**，只需关注四处差异：

| 差异点 | pretrain | SFT | 原因 |
|---|---|---|---|
| Dataset | `PretrainDataset` | `SFTDataset` | label 只算 assistant |
| `max_seq_len`（91 行） | 340 | 768 | 对话更长 |
| batch / lr | 32 / 5e-4 | 16 / 1e-5 | 微调要小步 |
| 起始权重 | `none` | `pretrain` | 见 `init_model` 的 `from_weight` |

**要理解的一句话**：SFT 在这个项目里不只对齐格式，1.6GB 的数据量让它同时在做 `mid-training`——继续灌知识和风格。

**动手**：只跑 50 步就停，看 loss 起点。

```bash
cd trainer
python train_full_sft.py --epochs 1 --batch_size 8 --save_interval 50 --log_interval 10
# Ctrl-C 后：ls ../out/  ← 已经有 full_sft_768.pth 了
```

**验证预训练到底学到了什么**（这个实验很值，2 分钟）：把 pretrain 权重拿去跑 SFT 数据，看 loss 有多低。

```bash
python - <<'PY'
import torch, sys
sys.path.insert(0,'.')
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import SFTDataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader

tok = AutoTokenizer.from_pretrained('./model')
ds = SFTDataset('./dataset/sft_t2t_mini.jsonl', tok, max_length=768)
ds.samples = ds.samples.select(range(200))
m = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8))
m.load_state_dict(torch.load('./minimind-3-pytorch/pretrain_768.pth', map_location='cpu'), strict=True)
m.eval()
with torch.no_grad():
    for i, (x, y) in enumerate(DataLoader(ds, batch_size=4)):
        print('batch', i, 'loss =', round(m(x, labels=y).loss.item(), 3))
        if i == 2: break
# 实测输出：7.909 / 7.476 / 6.630   （随机初始化是 8.76）
PY
```

**自测**：SFT 的 loss 起点应该是多少？（提示：不是 8.76。实测把 `pretrain_768.pth` 直接拿到 SFT 数据上算，loss 在 **6.6–7.9** 之间——说明预训练确实学到了语言规律，但还没学过对话格式）

---

## 阶段 6：推理与生成（3 小时）

`eval_llm.py` 98 行 + `MiniMindForCausalLM.generate`（262–292）。

### 6.1 模型加载的两条路（`eval_llm.py:14–34`）

```python
if os.path.basename(load_from) == 'model':     # 走原生 .pth
    model = MiniMindForCausalLM(MiniMindConfig(...))
    model.load_state_dict(torch.load(ckp, map_location=device), strict=True)
else:                                          # 走 transformers 目录
    model = AutoModelForCausalLM.from_pretrained(load_from, trust_remote_code=True)
```

`strict=True` 在这里是**故意**的：自己训的权重必须严丝合缝，加载失败说明维度或配置填错了。

### 6.2 手写 generate（262–292）阅读顺序

1. `input_ids` 重复 `num_return_sequences` 份（批量采样）
2. 循环 `max_new_tokens` 次，每次只喂 `input_ids[:, past_len:]`（靠 KV cache 复用历史）
3. `logits / temperature` → repetition penalty → top-k 截断 → top-p（nucleus）截断
4. `multinomial` 采样或 `argmax` 贪心
5. 已结束的序列强制写入 EOS，全部结束后 break

**这一段值得抄下来当模板**：不到 30 行，把采样策略讲完了。

### 6.3 动手

```bash
# 对比四个阶段的输出（同一问题）
for w in pretrain full_sft dpo grpo; do
  echo "=== $w ==="
  printf "1\n为什么天空是蓝色的\n" | python eval_llm.py --load_from ./model --weight $w --max_new_tokens 80
done

# 看思考模式
printf "1\n9.11 和 9.9 哪个大\n" | python eval_llm.py --load_from ./minimind-3 --open_thinking 1
```

**自测**：`past_key_value` 存在时，`seq_len` 每次是多少？如果忘了传 `position_embeddings` 的 `start_pos` 会怎样？

---

## 阶段 7：LoRA（2 小时）

`model/model_lora.py` 只有 65 行，是全项目最漂亮的文件。

| 行 | 内容 | 要点 |
|---|---|---|
| 6–19 | `LoRA` 类 | A：`(in → r)` 高斯初始化；B：`(r → out)` **全零初始化** → 训练开始时 LoRA 分支输出为 0，等于没改动原模型 |
| 21–34 | `apply_lora` | 只给 `in_features == out_features` 的方阵挂旁路（即 attn 的 q/k/v/o 和 mlp 的投影），用 `setattr` 把 `forward` 换成 `layer1(x) + layer2(x)` |
| 37–45 | `load_lora` | 剥掉 `module.` 前缀 |
| 47–54 | `save_lora` | 只存 `.lora.` 的键，尺寸从 130MB 降到约 1MB |
| 56–65 | `merge_lora` | `W += B @ A`，把旁路合并回主权重，推理零额外开销 |

`trainer/train_lora.py` 关键在 131–140 行：

```python
for name, param in model.named_parameters():
    if 'lora' in name:
        param.requires_grad = True; lora_params.append(param)
    else:
        param.requires_grad = False
optimizer = optim.AdamW(lora_params, lr=args.learning_rate)   # 注意只传 lora_params
```

**自测**：
1. 为什么 B 要初始化为零，A 不为零？
2. 为什么只给方阵挂 LoRA？给 `gate_proj`（768→2432）挂会怎样？
3. `merge_lora` 之后还能再训吗？

---

## 阶段 8：DPO（3 小时）

`trainer/train_dpo.py` 218 行。三个函数吃透就够。

### 8.1 `logits_to_log_probs`（25–32）

```python
log_probs = log_softmax(logits, dim=2)                       # 每个位置的 log 概率
log_probs = torch.gather(log_probs, 2, labels.unsqueeze(-1)).squeeze(-1)
return (log_probs * mask).sum(dim=1)                         # 只在 assistant 段求和
```

### 8.2 `dpo_loss`（34–51）—— 全项目的数学核心

```python
pi_logratios  = policy_log_probs[:, 0] - policy_log_probs[:, 1]   # chosen - rejected（当前策略）
ref_logratios = ref_log_probs[:, 0]    - ref_log_probs[:, 1]      # 同上（冻结参考模型）
logits = pi_logratios - ref_logratios
loss = -F.logsigmoid(beta * logits)
```

三个直觉：
- **只看差值**：chosen 和 rejected 的绝对概率不重要，重要的是"chosen 比 rejected 高多少"
- **减去 ref**：只奖励"比原始模型更偏向 chosen 的部分"，防止把语言能力训崩
- **`beta` 控制松紧**：默认 0.15，越大越贴近参考模型（越保守）

### 8.3 `train_epoch`（53–121）

- `ref_model` 全程 `eval()` + `no_grad`（74 行前），显存翻倍就翻在这里
- policy 前向带梯度，两个模型**共享同一个 batch**
- `loss = dpo_loss + outputs.aux_loss`

**自测**：
1. DPO 为什么不需要奖励模型？
2. 如果 `ref_model` 也用训练中的策略，会发生什么？（答案：就退化成"自己跟自己比"，loss 恒等于 0.69=ln2 附近）

---

## 阶段 9：RLAIF —— PPO 与 GRPO（4 小时，选一个精读）

### 9.1 GRPO（`trainer/train_grpo.py`，先读这个）

| 行 | 内容 |
|---|---|
| 37–68 | `calculate_rewards`：**混合奖励**。长度奖惩（±0.5）、`<think>` 格式奖惩（±0.25）、重复惩罚，最后叠加奖励模型的连续分数 |
| 96 | 一条 prompt 生成 `num_generations=6` 个回答 |
| 121–124 | **组内归一化**：`advantages = (r - mean_r) / (std_r + 1e-4)` ← GRPO 的全部秘密 |
| 129–137 | `loss_type=cispo` 时：`-(min(ratio, ε_high) * A * logp - β·KL)` |
| 138–143 | 传统 GRPO：`-min(ratio*A, clip(ratio)*A)` |

为什么组内归一化能去掉 Critic：同一问题采样 6 个回答，它们的均值就是 baseline，比训练一个价值网络便宜得多。

### 9.2 PPO（`trainer/train_ppo.py`，447 行）

结构是 `Actor + Critic + GAE`。读的时候对照 GRPO 看差异：

| | PPO | GRPO |
|---|---|---|
| 网络数 | 2（Actor + Critic） | 1 |
| 优势 | Critic 估计 + GAE | 组内均值/方差 |
| 显存 | 1.5–2× | 1× |
| 稳定性 | Critic 不收敛时 Actor 也跟着抖 | 更稳 |

### 9.3 两个必须知道的失效模式（README 明确写了，面试常问）

1. **奖励稀疏**：0.1B 模型做数学题，候选答案全错 → `r ≈ 0` → 优势 ≈ 0 → 梯度消失。解法：用奖励模型的连续分数，而不是二元对错。
2. **退化组**：GRPO 里 6 个回答得分一样 → `std ≈ 0` → 同样没梯度。解法：挑模型能力边界内的数据。

---

## 阶段 10：蒸馏与 Agentic RL（选读，3 小时）

| 文件 | 一句话 |
|---|---|
| `trainer/train_distillation.py`（238 行） | 白盒蒸馏：`α·CE + (1-α)·T²·KL(teacher‖student)`，需要同时加载教师和学生 |
| `trainer/rollout_engine.py`（224 行） | 训推分离：训练侧只更新参数，rollout 侧（torch 或 sglang）负责高速采样 |
| `trainer/train_agent.py`（488 行） | 多轮 tool use + 延迟奖励：`R = R_answer + R_tool + R_format + R_rm - R_unfinished` |

读 `train_agent.py` 前先把 `STUDY_GUIDE.md` 第 2 节 Day 5 的问题答一遍，否则容易迷路在 rollout 循环里。

---

## 阶段 11：部署（2 小时）

`scripts/serve_openai_api.py` 276 行，结构极清晰：

| 行 | 内容 |
|---|---|
| 50–69 | `ChatRequest(BaseModel)`：把 OpenAI 的请求体映射过来，含 `extra_body.chat_template_kwargs.open_thinking` |
| 71–81 | `CustomStreamer(TextStreamer)`：把 token 推进 `queue.Queue`，实现 SSE 流式 |
| 101–199 | 拼 messages → `apply_chat_template` → 起线程跑 `generate` → 从队列吐 SSE 帧 |
| 201– | `@app.post("/v1/chat/completions")`，标准 OpenAI 路径 |

```bash
python scripts/serve_openai_api.py --load_from ./minimind-3 &
curl -s http://localhost:8998/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"minimind","messages":[{"role":"user","content":"你好"}],"stream":false}' | head -c 400
```

**自测**：流式和非流式的差别只在哪里？（答案：只在于是否把 chunk 逐帧 flush，推理逻辑完全一样）

---

## 附录 A：文件 → 关键行 速查表

```
阶段 1  tokenizer
  minimind-3/chat_template.jinja          1-14   tools 分支
                                        29-40   assistant / <think> 切分
  model/tokenizer_config.json             added_tokens → 特殊符号表

阶段 2  数据
  dataset/lm_dataset.py:40                PretrainDataset（BOS+EOS，pad→-100）
  dataset/lm_dataset.py:61                SFTDataset
  dataset/lm_dataset.py:74                create_chat_prompt
  dataset/lm_dataset.py:88                generate_labels  ★核心
  dataset/lm_dataset.py:9,31              随机 system / 删空 think
  dataset/lm_dataset.py:125,199,230       DPO / RLAIF / AgentRL

阶段 3  模型
  model/model_minimind.py:10              Config（8层/768/8头/4KV/6400）
  model/model_minimind.py:50              RMSNorm（float 上采样）
  model/model_minimind.py:62              precompute_freqs_cis（含 YaRN）
  model/model_minimind.py:86              repeat_kv（GQA）
  model/model_minimind.py:91-135          Attention  ★核心
  model/model_minimind.py:136             SwiGLU
  model/model_minimind.py:148-182         MoE（straight-through / aux_loss）★
  model/model_minimind.py:183             Block（Pre-Norm 残差）
  model/model_minimind.py:201-236         MiniMindModel.forward（KV cache / start_pos）
  model/model_minimind.py:243-250         tie_word_embeddings
  model/model_minimind.py:251-261         shift + cross_entropy
  model/model_minimind.py:262-292         手写 generate

阶段 4  预训练
  trainer/train_pretrain.py:23-70         train_epoch ★
  trainer/trainer_utils.py:42             get_lr（无 warmup 的余弦）
  trainer/trainer_utils.py:65             lm_checkpoint（断点续训）
  trainer/trainer_utils.py:120            init_model（from_weight）

阶段 5  SFT
  trainer/train_full_sft.py:91            max_seq_len=768
  trainer/train_full_sft.py:128           SFTDataset 接入点

阶段 6  推理
  eval_llm.py:14-34                       .pth / transformers 两条加载路径
  eval_llm.py:61                          prompts 与自动测试

阶段 7  LoRA
  model/model_lora.py:6-19                A 高斯 / B 全零
  model/model_lora.py:21-34               apply_lora（只挂方阵）
  model/model_lora.py:56-65               merge_lora（W += B@A）
  trainer/train_lora.py:131-141           冻结策略 + 只把 lora_params 交给优化器

阶段 8  DPO
  trainer/train_dpo.py:25                 logits_to_log_probs
  trainer/train_dpo.py:34-51              dpo_loss  ★数学核心
  trainer/train_dpo.py:74                 ref_model no_grad

阶段 9  RLAIF
  trainer/train_grpo.py:37-68             calculate_rewards（混合奖励）
  trainer/train_grpo.py:121-124           组内归一化优势  ★
  trainer/train_grpo.py:129-143           cispo / grpo loss
  trainer/train_ppo.py:                     Actor+Critic+GAE（对照着看）

阶段 10 蒸馏 / Agent
  trainer/train_distillation.py            CE + KL 混合损失
  trainer/rollout_engine.py                训推分离
  trainer/train_agent.py                   多轮 rollout + 延迟奖励

阶段 11 服务
  scripts/serve_openai_api.py:50-69       请求体映射
  scripts/serve_openai_api.py:71-81       SSE 流式
  scripts/serve_openai_api.py:201         /v1/chat/completions
```

---

## 附录 B：自测清单（全部打勾再上云）

**数据层**
- [ ] 能解释 SFT 的 label 为什么只算 assistant 段
- [ ] 能说清 `-100` 和 `ignore_index` 的关系
- [ ] 知道 `pre_processing_chat` 和 `post_processing_chat` 各是多少概率、为什么

**模型层**
- [ ] 能默写 GQA 的头数关系（8 Q / 4 KV / head_dim 96）
- [ ] 能解释 `q_norm`、`k_norm` 的位置和作用
- [ ] 能解释 MoE 的 `top1 - top1.detach() + 1.0` 想解决什么
- [ ] 知道 `tie_word_embeddings` 省了多少参数
- [ ] 能手算随机初始化时的 loss（≈ln 6400 = 8.76）

**训练层**
- [ ] 能说出等效 batch 怎么算（32×8=256）
- [ ] 知道 `get_lr` 从 0.55lr 衰减到 0.1lr、没有 warmup
- [ ] 能解释 checkpoint 和 .pth 的区别（后者只有权重且是 fp16）
- [ ] 知道 `--use_compile 1` 在哪些脚本里可用

**对齐层**
- [ ] 能写出 DPO 的 loss，并解释为什么减去 ref
- [ ] 能解释 GRPO 的组内归一化替代了 Critic
- [ ] 知道奖励稀疏和退化组这两个失效模式

---

## 附录 C：读代码的四个技巧

1. **先跑断点，再读逻辑**。在 `train_pretrain.py` 第 30 行插一句 `print(input_ids.shape, labels[labels!=-100].shape)`，比看十遍代码有用。
2. **用小数据短路**。所有 trainer 都支持改 `--data_path`，自己造 200 条 jsonl 就能 30 秒跑完一轮，观察保存、续训、日志。
3. **形状优先**。看不懂的地方先把每一步的张量形状写在纸上：`(B,T) → (B,T,768) → (B,T,8,96) → (B,T,96×8) → (B,T,6400)`。
4. **对照组阅读**。这个仓库最大的优势是同一套代码有多种算法实现：`train_ppo` vs `train_grpo`、`PretrainDataset` vs `SFTDataset`、`FeedForward` vs `MOEFeedForward`。两两对比读，差异点就是知识点。

---

## 建议节奏

| 天 | 阶段 | 产出 |
|---|---|---|
| 1 | 0 + 1 | 能打印任意一条样本的完整 prompt，讲清特殊 token |
| 2 | 2 | 能画出 SFT label 掩码的示意图 |
| 3–4 | 3 | 白纸上默画 Attention + MoE 数据流 |
| 5 | 4 + 5 | 云端跑通 pretrain 50 步 + SFT 50 步，看到 loss 下降 |
| 6 | 6 | 跑四阶段权重对比，录一段输出差异 |
| 7 | 7 + 8 | 跑通 LoRA 和 DPO（各 100 步即可） |
| 8 | 9 | 跑通 GRPO 小规模，看 reward 曲线 |
| 9 | 10 + 11 | 起服务，用 curl 打通流式 |
| 10 | 复述 | 不看代码，把整条链路讲给别人听一遍 |
