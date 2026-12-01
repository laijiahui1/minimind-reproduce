# MiniMind 训练产物（2026-11-22 ~ 11-23）

从 AutoDL 实例 `connect.bjb1.seetacloud.com:17847` 拉回的完整训练结果。

## 训练配置

```
硬件      RTX 4090 24GB / 1007GB RAM
模型      MiniMind-3 dense 63.91M params（768 hidden × 8 layers，vocab 6400）
精度      fp32 参数 + bf16 autocast
加速      torch.compile（实测 1.66x）
数据集    pretrain_t2t_mini.jsonl（1.27M 条）/ sft_t2t_mini.jsonl（905,718 条）
```

### 两阶段

| 阶段 | max_seq_len | bs×accum | epochs | 耗时 | 起止 |
|---|---|---|---|---|---|
| Pretrain | **768**（README 推荐值） | 32×8 | 2 | 2h 18m | 19:47 → 22:05 |
| Full SFT | **1024**（覆盖 p99=922） | 16×1 | 2 | 2h 26m | 22:05 → 00:31 |

> ⚠️ 注意：`train_pretrain.py` 的 `--max_seq_len` 默认值是 **340**，但它对应的
> `--data_path` 默认指向 `pretrain_t2t_mini.jsonl`，而 README:511 说该数据集
> 推荐 **768**。默认值配对是错的，第一次训练因此用了 340（旧结果在 seq340 目录）。

---

## 目录说明

### `weights/` — 推理权重（fp16，每个 131 MB）

| 文件 | 说明 | 推荐度 |
|---|---|---|
| `full_sft_768_step45000.pth` | **SFT 到 step 45,000 时的快照** | ⭐ **推荐使用** |
| `full_sft_768_final.pth` | SFT 最终版（step 56,608，2 epochs 跑满） | 次选 |
| `pretrain_768.pth` | 修正后的预训练权重（seq=768） | 基础模型 |

**为什么推荐 @45000 而不是最终版**（评测实测）：

| 指标 | 最终版 | @45000 | 说明 |
|---|---|---|---|
| 留出集 loss | 2.3079 | 2.3088 | 几乎一样 |
| 4-gram 重复率 | 8.8% | **5.0%** | 低 43% |
| EOS 停止率 | 20% | **40%** | 翻倍 |
| 平均字数 | 202 | **179** | 更简洁 |

最后 11,608 步训练让生成质量退化了 —— loss 没变但更爱重复、更不会停。

### `resume/` — 续训存档（fp32 + optimizer，每个 751 MB）

| 文件 | 说明 |
|---|---|
| `full_sft_resume_step45000.pth` | @45000 的完整状态（含 Adam m/v） |
| `full_sft_768_resume.pth` | SFT 最终状态的完整存档 |
| `pretrain_768_resume.pth` | 预训练完整存档 |

用 `--from_resume 1` 恢复。**只恢复权重不恢复 optimizer 会导致 Adam 动量丢失**，
lr 修正会重算，续训后前几十步会抖。

### `logs/` — 训练日志（原始文本）

| 文件 | 内容 |
|---|---|
| `pretrain768.log` | 预训练 seq=768 完整日志（3,970 条采样） |
| `sft1024.log` | SFT seq=1024 完整日志（5,345 条采样） |
| `chain.log` | 接力守护进程日志（证明零人工干预时间线） |
| `pretrain.log` | 第一次预训练（seq=340，已作废，留作对比） |
| `sft.log` | 第一次 SFT（seq=768，已作废） |
| `eval_summary.json` | 四模型评测原始数据 |

日志格式：
```
Epoch:[2/2](56608/56608), loss: 1.7131, logits_loss: 1.7131, aux_loss: 0.0000, lr: 0.00000100, epoch_time: 0.0min
        ↑ epoch   ↑ step/iters    ↑ 总loss     ↑ CE loss   ↑ MoE(此处为0)  ↑ 学习率      ↑ 剩余分钟
```

### `scripts/` — 本次会话写的所有脚本

| 脚本 | 用途 |
|---|---|
| `chain.sh` | 预训练→SFT 自动接力守护 |
| `bench_gpu.py` | batch size 扫描（发现 bs=32 最优，加大反而变慢） |
| `bench_compile.py` | torch.compile vs eager 对比（1.66x） |
| `final_eval.py` | **四模型完整评测**（留出 loss + 生成指标） |
| `pretrain_cmp.py` | 新旧预训练权重受控对比 |
| `sft_audit.py` | SFT 数据长度分布审计（发现 p99=922） |
| `pt_audit.py` | 预训练数据长度分布审计 |
| `loss_cmp.py` | 多模型留出 loss 对比 |
| `prec2.py` | fp16/bf16 精度损失实测 |
| `think_probe.py` | `</think>` 泄漏探测 |
| `rep_test.py` | repetition_penalty 扫描 |
| `compare.py` | 逐题生成对比 |
| `bench_cmp.py` / `bench_cmp2.py` | 事实准确率对比（两版，后版修正了搜索范围 bug） |
| `sft_eval.py` | SFT 对话质量抽检 |

### `eval/` — 评测结果

### `datasets/` — 数据集（如果已下载）

---

## 关键实验结论

### 1. batch size：bs=32 最优，加大反而变慢

| bs | tok/s | MFU | 相对 |
|---|---|---|---|
| 16 | 128,344 | 29.8% | 0.98x |
| **32** | **131,628** | **30.6%** | **1.00x** |
| 64 | 116,746 | 27.1% | 0.89x |
| 128 | 111,432 | 25.9% | 0.85x |
| 256 | OOM | — | — |

正序/倒序各测一遍结果一致，GPU 52℃ 满频，排除热降频。

### 2. torch.compile = 1.66x

```
eager      83.1 ms/step  130,906 tok/s  MFU 30.4%
compile    50.1 ms/step  217,118 tok/s  MFU 50.4%
```

这印证了「69% 开销在 kernel 调度和 elementwise」的推断。

### 3. 预训练 seq 340→768 有效

受控对比（同测试集 400 条，同 seq_len）：

| 评测长度 | 旧 seq=340 | 新 seq=768 | 差值 |
|---|---|---|---|
| 340 | **1.8225** | 1.8344 | +0.65%（旧略好） |
| **768** | 1.8474 | **1.7739** | **−3.98%** |
| 1024 | 1.8426 | **1.7723** | −3.81% |

每个模型都在自己训练过的长度上最好。下游用 768+，所以新模型更优。

### 4. SFT 只需 1 epoch

loss 曲线各阶段降幅：

| 阶段 | 平滑 loss | 降幅 | 占比 |
|---|---|---|---|
| 起点 | 1.921 | — | — |
| 0.2 epoch | 1.679 | +0.241 | **55.4%** |
| 1.0 epoch | 1.534 | +0.146 | 33.4% |
| 2.0 epoch | 1.485 | +0.049 | **11%** |

epoch 2 的边际收益只有 epoch 1 的 13%。

### 5. 四模型评测

| 模型 | 留出 loss | ppl | 事实正确 | 重复率 | EOS停止 | 字数 |
|---|---|---|---|---|---|---|
| 我的 SFT 最终 | 2.3079 | 10.05 | **11/20** | 8.8% | 20% | 202 |
| 我的 SFT @45000 | 2.3088 | 10.06 | **11/20** | **5.0%** | **40%** | 179 |
| 我的 Pretrain | 2.6178 | 13.70 | 0/20 | 18.3% | 30% | 273 |
| **作者 SFT** | **1.9574** | **7.08** | 8/20 | **4.3%** | **60%** | 147 |

留出集 = `dpo.jsonl` 400 条（未参与 SFT，干净留出）。

**三个反直觉的地方**：
1. 作者 loss 低 15%，但事实正确率反而更低（8/20 vs 11/20）
2. @45000 快照的生成质量优于最终版
3. 我的模型 80% 情况下不会主动停止（被 max_new_tokens 截断）

### 6. 已知问题（未修复）

| 问题 | 根因 | 修法 |
|---|---|---|
| `</think>` 泄漏（15%） | `post_processing_chat(empty_think_ratio=0.2)` 让 20% 训练样本保留空 think 块，而推理模板总是预填 | 改成 `empty_think_ratio=1.0` 对齐推理 |
| 不会停（EOS 停止率 20%） | SFT 数据偏长，EOS token 未加权 | 数据侧加短回答样本 / loss 里给 EOS 加权 |
| 重复率高 | SFT 数据里自我介绍类模板句高度同质 | 数据去重 |
| 事实准确性差 | 64M 参数 + 6400 词表的天花板 | 走 Agentic RL 用工具补 |

### 7. 复现第一版时的两个代码坑

**① 本地副本的 `model/model_minimind.py:123` 被改坏**

```python
past_kv = (xk, xv) if use_cache else zh      # 错误：zh 未定义
past_kv = (xk, xv) if use_cache else None    # 上游正确
```

`use_cache=False`（即所有训练路径）会 NameError。GitHub 上游是好的。

**② 日志是块缓冲的**

`trainer_utils.py:37-39` 的 `Logger` 用裸 `print()`，nohup 重定向后不实时刷盘。
必须 `python -u` 才能实时看进度。

---

## 恢复训练的方法

```bash
# 重新下载数据（关实例后需要）
modelscope download --dataset gongjy/minimind_dataset \
  pretrain_t2t_mini.jsonl sft_t2t_mini.jsonl --local_dir ./dataset

# 续训（从最终状态）
python -u train_full_sft.py --from_resume 1 --use_compile 1

# 或者从 @45000 续训
cp resume/full_sft_resume_step45000.pth  checkpoints/full_sft_768_resume.pth
python -u train_full_sft.py --from_resume 1 --use_compile 1
```

注意 `--from_resume 1` 会读取 `../checkpoints/{save_weight}_{hidden}_resume.pth`，
`save_weight` 默认 `full_sft`。

## 权重加载示例

```python
import sys, torch
sys.path.insert(0, '.')
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('./model')
m = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False))
m.load_state_dict(torch.load('weights/full_sft_768_step45000.pth', map_location='cpu'), strict=True)
m = m.half().cuda().eval()

prompt = tok.apply_chat_template([{"role":"user","content":"你好"}],
                                 tokenize=False, add_generation_prompt=True, open_thinking=False)
ids = tok(prompt, return_tensors='pt').to('cuda')
out = m.generate(**ids, max_new_tokens=120, do_sample=True, temperature=0.85, top_p=0.9,
                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
print(tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True))
```
