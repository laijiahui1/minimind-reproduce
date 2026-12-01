# MiniMind 学习 + 上云指南

> 目的：先在本地把代码和流程读明白（不训练），之后整套搬到云端跑。
> 所有路径相对于 `~/Desktop/MiniMind`。数据与权重已下载完毕，见第 0 节。

---

## 0. 你现在手上有什么

### 代码（23 MB，4,687 行 Python）

| 目录 | 行数 | 作用 |
|---|---|---|
| `model/model_minimind.py` | 292 | 模型本体：RMSNorm / RoPE / GQA Attention / SwiGLU / MoE / CausalLM |
| `model/model_lora.py` | 65 | 手写 LoRA 层（不依赖 peft） |
| `model/tokenizer.json` | — | 6400 词表（BPE + ByteLevel） |
| `dataset/lm_dataset.py` | 260 | 5 种 Dataset：Pretrain / SFT / DPO / RLAIF / AgentRL |
| `trainer/trainer_utils.py` | 208 | 学习率、断点续训、模型初始化、奖励模型、数学评测 |
| `trainer/train_pretrain.py` | 163 | 预训练 |
| `trainer/train_full_sft.py` | 164 | 全参微调 |
| `trainer/train_lora.py` | 177 | LoRA 微调 |
| `trainer/train_dpo.py` | 218 | DPO 偏好对齐 |
| `trainer/train_ppo.py` | 447 | PPO（Actor + Critic + GAE） |
| `trainer/train_grpo.py` | 326 | GRPO / CISPO |
| `trainer/train_agent.py` | 488 | Agentic RL（多轮 tool use + 延迟奖励） |
| `trainer/train_distillation.py` | 238 | 白盒蒸馏（CE + KL） |
| `trainer/rollout_engine.py` | 224 | 训推分离的 rollout 引擎（torch / sglang） |
| `trainer/train_tokenizer.py` | 189 | 词表训练 |
| `eval_llm.py` | 98 | 命令行推理 |
| `scripts/serve_openai_api.py` | 276 | OpenAI 兼容服务端 |
| `scripts/web_demo.py` | 424 | Streamlit 聊天界面 |
| `scripts/eval_toolcall.py` | 240 | tool call 测试 |
| `scripts/convert_model.py` | 144 | PyTorch ⇄ transformers 权重互转、LoRA 合并 |
| `scripts/chat_api.py` | 46 | OpenAI SDK 调用示例 |

### 数据（`dataset/`，2.9 GB）

| 文件 | 大小 | 行数 | token 估算 | 用途 |
|---|---|---|---|---|
| `pretrain_t2t_mini.jsonl` | 1.2 GB | 1,270,238 | ≈335M | 快速复现用预训练语料，`{"text": ...}` |
| `sft_t2t_mini.jsonl` | 1.6 GB | 905,718 | ≈447M | 多轮对话 + tool call 混合，`{"conversations": [...]}` |
| `dpo.jsonl` | 52 MB | 17,166 | — | 偏好对，`{"chosen": [...], "rejected": [...]}` |
| `rlaif.jsonl` | 23 MB | 19,502 | — | PPO/GRPO 的 prompt（assistant 留空） |
| `agent_rl_math.jsonl` | 18 MB | 20,000 | — | Agentic RL / RLVR，带 `gt` 答案 |

（token 估算依据：实测该分词器平均 **3.58 bytes/token**，用真实数据抽样算的，不是拍的。）

### 权重

| 目录 | 大小 | 内容 |
|---|---|---|
| `minimind-3/` | 141 MB | transformers 格式，可直接 `from_pretrained` |
| `minimind-3-pytorch/` | 3.3 GB | 20 个 `.pth`：pretrain / full_sft / dpo / ppo / grpo / agent / lora_* / *_moe |

`minimind-3/` 的 `chat_template.jinja` 值得单独读——Tool Call 和 `<think>` 的逻辑全在这一个文件里。

---

## 1. 先跑通推理，建立直觉（30 分钟）

```bash
cd ~/Desktop/MiniMind
source .venv/bin/activate

# 1) 用 transformers 格式（推荐，最直观）
python eval_llm.py --load_from ./minimind-3

# 2) 用 PyTorch 权重
python eval_llm.py --load_from ./model --weight full_sft

# 3) 看同一份权重的不同阶段差多少
python eval_llm.py --load_from ./model --weight pretrain     # 只会接龙
python eval_llm.py --load_from ./model --weight full_sft     # 会对话
python eval_llm.py --load_from ./model --weight grpo         # RL 之后
```

问同一个问题，对比 `pretrain` / `full_sft` / `dpo` / `grpo` 四个权重，这是理解"每个阶段到底改变了什么"最快的方式。

再跑一下 `--open_thinking 1` 看思考标签，跑 `scripts/eval_toolcall.py` 看 tool call。

---

## 2. 五天阅读路线（按依赖顺序，不按文件顺序）

### Day 1 — tokenizer 与数据格式（3 小时）

| 读什么                                                   | 重点                                                                                                                                 |          |       |        |                                                                   |
| ----------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | -------- | ----- | ------ | ----------------------------------------------------------------- |
| `model/tokenizer_config.json` + `chat_template.jinja` | 特殊 token 有哪些：`<                                                                                                                    | im_start | >` `< | im_end | >` `<think>` `<tool_call>` `<tool_response>`；`open_thinking` 如何切换 |
| `dataset/lm_dataset.py:40` `PretrainDataset`          | BOS + 正文 + EOS，pad 位置 label 置 `-100`                                                                                               |          |       |        |                                                                   |
| `dataset/lm_dataset.py:61` `SFTDataset`               | ①`create_chat_prompt` 走 `apply_chat_template` ②`generate_labels` 只在 assistant 段回填 label，user/system/tool 全 `-100` ← **这是 SFT 的核心** |          |       |        |                                                                   |
| `dataset/lm_dataset.py:9,31`                          | `pre_processing_chat` 以 20% 概率注入随机 system prompt（防"只认一种开头"）；`post_processing_chat` 以 80% 概率删掉空 `<think></think>`                   |          |       |        |                                                                   |
| `dataset/lm_dataset.py:125` `DPODataset`              | chosen / rejected 两段拼接，label 构造和 SFT 一样                                                                                            |          |       |        |                                                                   |

**这一天要能回答**：为什么 SFT 的 loss 只在 assistant token 上算？如果把 user 段也算进去，模型会学到什么？

**动手**：写 10 行脚本，从 `sft_t2t_mini.jsonl` 取一条样本，打印 `input_ids` 解码结果和 `labels`，肉眼确认 `-100` 出现在哪。

---

### Day 2 — 模型结构（3 小时）

`model/model_minimind.py` 从头读到尾，292 行，一个下午够。

| 行号 | 内容 | 要点 |
|---|---|---|
| 10 | `MiniMindConfig` | 8 层 / d=768 / 8 头 + 4 个 KV 头 / 词表 6400 / `tie_word_embeddings=True` |
| 50 | `RMSNorm` | 注意 `x.float()` 再算，`type_as(x)` 转回 |
| 62 | `precompute_freqs_cis` | 预计算 RoPE 的 cos/sin，支持 YaRN 外推 |
| 86 | `repeat_kv` | GQA：4 个 KV 头复制成 8 个，省 KV cache |
| 91 | `Attention` | `q_norm` / `k_norm`（Qwen3 风格），`flash_attn` 开关决定走 SDPA 还是手写 mask |
| 136 | `FeedForward` | SwiGLU：`down(silu(gate(x)) * up(x))`，中间维度 `hidden*π` 向上取 64 的倍数 |
| 148 | `MOEFeedForward` | 4 专家 top-1；`norm_topk_prob` 在 top-1 时用 straight-through 把权重固定为 1.0；`aux_loss` 做负载均衡 |
| 183 | `MiniMindBlock` | Pre-Norm 残差结构 |
| 239 | `MiniMindForCausalLM` | `forward` 里算 logits 和 loss；继承 `GenerationMixin` 才能用 `generate` |

**要能回答**：
1. GQA 省的是显存还是算力？
2. top-1 MoE 为什么比同参数 dense 慢？（README 说约慢 50%，想清楚 kernel 调度开销在哪）
3. `tie_word_embeddings=True` 让 64M 参数省了多少？

---

### Day 3 — 预训练循环（2 小时）

`trainer/train_pretrain.py` 只有 163 行，重点是 23–70 行的 `train_epoch`：

- 每步按 `get_lr` 重设学习率（`trainer_utils.py:42`：`lr*(0.1+0.45*(1+cos))`，从 0.55lr 起步衰减到 0.1lr，**没有 warmup**）
- `autocast_ctx` 混合精度 → `loss/accumulation_steps` → `scaler.scale().backward()`
- 攒够 `accumulation_steps` 才 `clip_grad_norm_(1.0)` + `step()`
- 存盘时 `v.half().cpu()`（权重存 fp16，所以磁盘上每份约 130 MB），同时调 `lm_checkpoint` 存优化器状态用于续训

**要能回答**：等效 batch = `batch_size × accumulation_steps` = 32×8 = 256 条序列。想显存换速度时，动哪个参数？

---

### Day 4 — SFT 与对话（2 小时）

`trainer/train_full_sft.py` 和 pretrain 几乎一样，差别在：

| pretrain | SFT |
|---|---|
| `PretrainDataset`，max_seq_len=340 | `SFTDataset`，max_seq_len=768 |
| batch 32 × 累积 8 | batch 16 × 累积 1 |
| lr 5e-4，2 epochs | lr 1e-5，2 epochs |

**要能回答**：为什么 SFT 的学习率比预训练低 50 倍？为什么 SFT 数据 1.6GB 还能叫"微调"（README 说它更接近 mid-training）？

**动手**：用 `full_sft_768.pth` 跑 `eval_llm.py`，再和 `pretrain_768.pth` 比——同一个问题，一个是接龙，一个是对话。

---

### Day 5 — 对齐与部署（3 小时）

按难度递增读：

1. `trainer/train_lora.py` + `model/model_lora.py`：低秩旁路怎么写，为什么只训 0.3% 参数
2. `trainer/train_dpo.py`：`log σ(β·[log π(y_w)/π_ref(y_w) − log π(y_l)/π_ref(y_l)])`，注意 ref 模型是冻结的
3. `trainer/train_grpo.py`：组内归一化优势、`loss_type=cispo` 时改了什么
4. `scripts/serve_openai_api.py`：怎么把 `generate` 包成 OpenAI 协议
5. `trainer/train_agent.py`（选读）：多轮 rollout + 延迟奖励

**要能回答**：
1. DPO 为什么不需要 Reward Model，PPO 为什么需要？
2. GRPO 的"退化组"是什么，为什么小模型上特别容易发生？
3. 你的简历如果要写"复现了 RL 阶段"，最少要跑哪个脚本才算数？

---

## 3. 关键代码锚点（速查）

```
数据 → token
  dataset/lm_dataset.py:40,61,125,199,230

模型
  model/model_minimind.py:10   配置
  model/model_minimind.py:91   Attention（GQA + qk_norm）
  model/model_minimind.py:148  MoE（4 experts / top-1 / aux_loss）
  model/model_minimind.py:239  ForCausalLM（loss + generate）

训练
  trainer/trainer_utils.py:42   get_lr            (余弦衰减，无 warmup)
  trainer/trainer_utils.py:65   lm_checkpoint     (断点续训)
  trainer/trainer_utils.py:120  init_model        (加载指定阶段权重)
  trainer/trainer_utils.py:161  LMForRewardModel  (RLAIF 的奖励模型封装)
  trainer/train_pretrain.py:23  train_epoch       (累积梯度 + clip + scaler)

推理/服务
  eval_llm.py                   命令行
  scripts/serve_openai_api.py   OpenAI 兼容
  scripts/convert_model.py      .pth ⇄ safetensors、LoRA 合并
```

---

## 4. 训练命令与默认参数

所有脚本都要 `cd trainer` 再执行（脚本里的相对路径是 `../dataset`、`../out`）。

```bash
cd ~/Desktop/MiniMind/trainer

python train_pretrain.py            # → out/pretrain_768.pth
python train_full_sft.py            # → out/full_sft_768.pth
python train_lora.py                # → out/lora_<name>_768.pth
python train_dpo.py                 # → out/dpo_768.pth
python train_grpo.py                # → out/grpo_768.pth（需先下 reward model）
python train_distillation.py        # → 白盒蒸馏
torchrun --nproc_per_node N train_pretrain.py   # 多卡 DDP
```

| 脚本 | epochs | batch | 累积 | lr | seq_len | 数据 |
|---|---|---|---|---|---|---|
| pretrain | 2 | 32 | 8 | 5e-4 | 340 | pretrain_t2t_mini |
| full_sft | 2 | 16 | 1 | 1e-5 | 768 | sft_t2t_mini |
| lora | 10 | 32 | 1 | 1e-4 | 340 | lora_*.jsonl |
| dpo | 1 | 4 | 1 | 4e-8 | 1024 | dpo.jsonl |
| grpo | 1 | 2 | 1 | 3e-7 | — | rlaif.jsonl |

几个容易被忽略的参数：

- `--dtype bfloat16`（默认）：换成 `float32` 会慢一倍
- `--use_compile 1`：所有 trainer 都支持，实测 Mac 上 3.5 倍加速，CUDA 上也有收益
- `--from_resume 1`：自动从 `../checkpoints/` 恢复，跨卡数也能恢复
- `--device`：默认 `cuda:0`，云上没有 GPU 或想用 MPS 时手动指定

> `lora_medical.jsonl` / `lora_identity.jsonl` **不在**当前数据集里，仓库也没自带。要做 LoRA 实验得自己造（README 有格式示例），或者从 `sft_t2t_mini.jsonl` 切一个子集。

---

## 5. 上云之前先算清楚

### 显存

64M 模型 + seq 340/768 + batch 32 的规模，**8 GB 显存足够**，16 GB 很宽松。真正的显存压力来自：

| 场景 | 额外开销 |
|---|---|
| `train_dpo.py` | 同时跑 policy + ref 两个模型 → 约 2 倍 |
| `train_ppo.py` | Actor + Critic → README 说 1.5–2 倍 |
| `train_grpo.py` | 要加载 InternLM2-1.8B 奖励模型 → +3.6 GB |
| Agentic RL | 多轮 rollout，序列长度翻倍 |

### 时间（参考，单卡）

| GPU | pretrain 1 epoch | full_sft 1 epoch |
|---|---|---|
| RTX 3090（官方实测） | 1.21 h | 1.10 h |
| RTX 4090 | ≈1 h | ≈0.9 h |
| A100 40G | ≈40 min | ≈35 min |
| M5 Max（我实测，compile+bf16） | ≈3.7 h | ≈5.0 h |

### 上云策略

**建议只传代码，数据在云上下载。** 理由是数据 2.9 GB、模型权重 3.3 GB，而 ModelScope 在云上（尤其国内机器）几分钟就能拉完，比上传快得多。

具体操作见 `cloud/` 目录：

- `cloud/push_to_cloud.sh` —— 本地打包 + rsync 上传（自动排除 `.venv`、`out/`、`checkpoints/`）
- `cloud/setup_cloud.sh` —— 云上一键装环境 + 拉数据 + 20 步 smoke test
- `cloud/MANIFEST.md` —— 需要上传/下载的文件清单与校验命令

---

## 6. 已知坑

| 坑 | 表现 | 处理 |
|---|---|---|
| **numpy 版本冲突** | `import datasets` 报 `pyarrow requires NumPy 2.0 or newer, found 1.26.4` | `requirements.txt` 里 pin 的 `numpy==1.26.4` 和新版 pyarrow 不兼容，装完再 `pip install "numpy>=2,<3"`（本地已修好） |
| 代码只认 cuda/cpu | MPS 上 `torch.cuda.amp.autocast` / GradScaler 报错 | 自己加 `mps` 分支；云上纯 CUDA 不受影响 |
| `flash_attn` 默认 True | 没有 flash-attn 时走 SDPA，不报错但慢 | 可接受，别去装 flash-attn 编译 |
| 相对路径 | 不在 `trainer/` 下执行会找不到 `../dataset` | `cd trainer` 再跑 |
| `num_workers=8` | macOS 上 fork 太多次反而慢 | Mac 上改 2–4；云上保持 8 |
| DataLoader 首次加载 | 1.2 GB jsonl 用 `datasets.load_dataset` 建索引，第一次要等 1–2 分钟 | 正常，不是卡死 |
| `save_interval=1000` | 每 1000 步覆盖一次同名文件 | 想保留中间权重就改小或改名 |
| 权重存 fp16 | `.pth` 里是 half，加载后要 `.float()` 才能对比数值 | 正常 |
| GRPO 奖励模型路径 | 默认 `../../internlm2-1_8b-reward`，要放在项目同级目录 | 按 README 的目录结构摆 |
| `eval_llm.py` 是交互式的 | 管道直接传问题会报 `ValueError: invalid literal for int()` | 先输 `1` 再输问题：`printf '1\n你的问题\n' \| python eval_llm.py --load_from ./minimind-3` |

---

## 7. 推荐的自学节奏

| 时间 | 做什么 | 产出 |
|---|---|---|
| 第 1 天 | 第 1 节跑通推理 + Day 1 阅读 | 能解释 SFT label 怎么生成 |
| 第 2 天 | Day 2 模型结构 | 手画一遍 Attention 和 MoE 的数据流 |
| 第 3 天 | Day 3 + 云端开一台 4090，跑通 smoke test | 看到 loss 从 8.x 往下掉 |
| 第 4 天 | 云上完整跑 pretrain（1 小时） | 拿到自己的 `pretrain_768.pth` |
| 第 5 天 | 云上跑 full_sft + eval_llm 对比 | 拿到能对话的模型，录一段对比视频 |
| 第 6–7 天 | 挑一个消融（d_model / 层数 / seq_len / compile）+ 写实验记录 | 简历上那句"完成 N 组对照"就有据可依了 |

---

*本指南基于 2026-11 拉取的仓库版本（`minimind-3` 主线）编写。行号如与最新版不符，以函数名为准。*

## 文件导航

- `STUDY_GUIDE.md` —— 概览：手上有什么、五天路线、上云清单、已知坑（先读这个）
- `LEARNING_ROADMAP.md` —— **逐步路线图**：11 个阶段，每个阶段定位到具体行号 + 代码片段 + 动手任务 + 自测题
- `notes/mac_benchmark.md` —— 本地实测速度
- `cloud/` —— 上云脚本与迁移清单
