# MiniMind Reproduce

从零复现 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 的**全链路后训练**：

```
Pretrain → SFT → DPO → AgentRL（课程 + 全量）
```

在单张 **RTX 4090 24GB** 上，跑通并系统评测了 MiniMind-3（64M 参数）的完整训练管线，产出 6 个可复现的权重 + 8 条反直觉的实验结论。

> 这是对上游项目的**复现 + 深度评测**，不是官方仓库。上游代码、模型架构、数据均来自 jingyaogong/minimind。

---

## 训练链路与结果

| 阶段 | 关键指标 | 结果 | 耗时 |
|---|---|---|---|
| Pretrain（seq=768） | 最终 loss | 8.76 → **1.60** | 1h45m |
| SFT（@step45000） | val_racc | 0.566 → **0.710** | 2h26m |
| DPO | val_racc | **0.718** | ~1h |
| AgentRL 课程A | GTHit | 24% → **89%** | 33min |
| **AgentRL 全量** | **gt=2 全对率** | **0% → 55.0%** | 3.4h |
| AgentRL 全量 | gt=3 全对率 | 0% → 17.5% | |
| AgentRL 全量 | 无工具率 | 12.5% → **0%** | |

> seq=768 的 Pretrain 比 seq=340 版 loss 好 3.98%（受控对比）。

---

## 关键发现（8 条反直觉结论）

完整记录在 [`run_2026-11-22/README.md`](run_2026-11-22/README.md) 和 [`run_2026-11-22/HANDOFF.md`](run_2026-11-22/HANDOFF.md)。

1. **batch size 反直觉**：seq=340 时 bs=32 最优，加到 128 反而慢 15%（L2 缓存 72MB 被激活值冲垮）
2. **torch.compile = 1.66x**（MFU 30.4% → 50.4%），但变长输入会反复重编译
3. **DPO 选模型看 racc 不看 loss**：loss 只是 margin 的单调函数，会选到"过度自信"的版本
4. **DPO 验证集切分有坑**：`head/tail` 切 dpo.jsonl 会得到 92.8% 中文的偏斜验证集（文件有序），必须随机打乱
5. **AgentRL rollout 批量化 = 24x 加速**：逐条串行 163 tok/s → 批量 3900 tok/s，训练从 81h 降到 3.4h
6. **`completion_mask` 恒为全 1 是 bug**：模型早停后 generate 补的 pad 会被当有效 token 训练
7. **reward hacking 必须堵**："不调工具"能拿 +0.50，与"调对工具但答错"持平；加 `--no_tool_penalty 2.0` 后不调工具 −2.00
8. **MoE 的 aux_loss 会泄漏到主干**：`model_minimind.py:178` 没 detach 输入，加 detach 后梯度才只落在 router

---

## 目录结构

```
minimind-reproduce/
├── model/                  # 模型定义（权重加载需要）
│   ├── model_minimind.py
│   ├── model_lora.py
│   └── tokenizer*
├── trainer/                # 训练代码（复现所用，部分相对上游有修改）
│   ├── train_pretrain.py
│   ├── train_full_sft.py
│   ├── train_dpo.py
│   ├── train_agent.py      # ← 修改：reward_model 可选、批量 rollout、completion_mask 修复
│   ├── train_grpo.py / train_ppo.py
│   ├── rollout_engine.py   # ← 修改：temperature<=0 走贪心
│   └── ...
├── run_2026-11-22/         # 一次完整训练运行的产物与文档
│   ├── README.md           # 训练产物说明（权重/日志/结论）
│   ├── HANDOFF.md          # 会话交接文档（技术发现清单）
│   ├── scripts/            # 18 个评测/benchmark 脚本
│   ├── logs/               # 评测结果（eval_summary.json 等）
│   └── reports/            # 评测报告 + 训练曲线图
├── docs/                   # 学习笔记（路线图 / 学习指南）
└── requirements.txt
```

### 相对上游改过的代码

| 文件 | 改动 |
|---|---|
| `trainer/train_agent.py` | reward_model 可选（找不到路径跳过，省 3.6GB）；新增 `rollout_batch_batched()`（24x 加速）；新增 `_truncate_at_eos()`（修 completion_mask bug）；新增 `--no_tool_penalty` / `--batched_rollout`；日志新增 ToolOK / GTHit 诊断 |
| `trainer/rollout_engine.py` | 支持 `temperature<=0` 走贪心（用于等价性验证） |

---

## 快速复现

```bash
# 1. 环境
pip install -r requirements.txt

# 2. 下载数据（MiniMind 官方数据集）
modelscope download --dataset gongjy/minimind_dataset \
  pretrain_t2t_mini.jsonl sft_t2t_mini.jsonl --local_dir ./dataset

# 3. 预训练（seq=768，注意默认 340 是错的，见 run_2026-11-22/README.md）
python -u trainer/train_pretrain.py --max_seq_len 768 --use_compile 1

# 4. SFT
python -u trainer/train_full_sft.py --max_seq_len 1024 --use_compile 1

# 5. DPO
python -u trainer/train_dpo.py --use_compile 1

# 6. AgentRL
python -u trainer/train_agent.py --use_compile 1 --batched_rollout 1 --no_tool_penalty 2.0
```

详细参数、恢复训练方法、权重加载示例见 [`run_2026-11-22/README.md`](run_2026-11-22/README.md)。

---

## 权重下载

训练产出的权重（每个 ~131MB，共 6 个）在 HuggingFace：

> 📦 https://huggingface.co/laijiahui1/minimind-reproduce

| 权重 | 说明 |
|---|---|
| `agent_step9000.pth` | AgentRL gt=2 全对 55.0%（峰值）|
| `agent_step7000.pth` | AgentRL gt=3 全对 17.5%（峰值）|
| `agent_step10000.pth` | AgentRL 最终版 51.2% / 13.8% |
| `dpo3_ep2_step1200.pth` | DPO racc 0.718 |
| `full_sft_768_step45000.pth` | SFT 最佳（事实 80%、记忆 4/4）|
| `pretrain_768.pth` | 预训练 |

---

## 硬件与配置

```
硬件   RTX 4090 24GB / 1007GB RAM
模型   MiniMind-3 dense 63.91M params（768 hidden × 8 layers，vocab 6400）
精度   fp32 参数 + bf16 autocast
加速   torch.compile（1.66x）
```

---

## 致谢

- 上游项目 [jingyaogong/minimind](https://github.com/jingyaogong/minimind)（Apache-2.0）提供模型、代码与数据
- 本仓库是对其的独立复现与评测，遵循相同许可
