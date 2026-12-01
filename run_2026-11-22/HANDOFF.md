# 交接文档（新会话从这里开始）

> 这份文件是 2026-11-23 会话的收尾交接。新会话开始时读这个文件即可恢复上下文。

## 我是谁

- 姓名：Jiahui Lai（英文名 Tim）
- ECE 学生，2026 年毕业
- 在顺丰速运（SF Express）做计算机视觉实习，关注 ML 和目标检测
- 中英文都能交流
- **偏好简短直接的回答**

## 已完成的工作（MiniMind 全链路后训练）

所有产物在 `LLM_Projects/MiniMind/run_2026-11-22/`。

### 训练链路

```
Pretrain (seq=768)   →  SFT (@45000)  →  DPO  →  AgentRL 课程A  →  AgentRL 全量
  1h45m                 2h26m            ~1h      33min           3.4h
  loss 8.76→1.60        racc 0.566→0.710 racc 0.718  GTHit 24%→89%   gt=2全对 0%→55%
```

### 关键结果

| 阶段 | 指标 | 结果 |
|---|---|---|
| Pretrain | 最终 loss | 1.60（seq=340 版是 1.64，受控对比 seq=768 好 3.98%）|
| SFT | val_racc | 0.566 → 0.710（ep1 step1200 就到顶，1 epoch 够）|
| DPO | val_racc | 0.718（3 epoch 全程单调降 loss，无过拟合，但 1 epoch 就饱和）|
| **AgentRL 全量** | **gt=2 全对率** | **0% → 55.0%**（对比 SFT 基线）|
| AgentRL 全量 | gt=3 全对率 | 0% → 17.5% |
| AgentRL 全量 | 无工具率 | 12.5% → 0% |

### 重要权重位置

```
run_2026-11-22/
  agent_rl_weights/agent_step9000.pth      gt=2 全对 55.0%（峰值）
  agent_rl_weights/agent_step7000.pth      gt=3 全对 17.5%（峰值）
  agent_rl_weights/agent_step10000.pth     最终版 51.2% / 13.8%
  dpo_best/dpo3_ep2_step1200.pth           DPO racc 0.718
  weights/full_sft_768_step45000.pth       SFT 最佳（事实 80%、记忆 4/4）
  weights/pretrain_768.pth                 预训练
```

### 关键技术发现（值得记住）

1. **batch size 反直觉**：seq=340 时 bs=32 最优，加到 128 反而慢 15%（L2 缓存 72MB 被激活值冲垮）
2. **torch.compile = 1.66x**（MFU 30.4% → 50.4%），但变长输入会反复重编译
3. **DPO 选模型看 racc 不看 loss**：loss 只是 margin 的单调函数，会选到"过度自信"的版本
4. **DPO 验证集切分有坑**：`head/tail` 切 dpo.jsonl 会得到 92.8% 中文的偏斜验证集（文件是有序的），必须随机打乱
5. **AgentRL 的 rollout 原本是逐条串行**（163 tok/s），改批量后 3900 tok/s，**24 倍加速**，训练从 81 小时降到 3.4 小时
6. **`completion_mask` 恒为全 1 是个 bug**：模型早停后 generate 补的 pad 会被当有效 token 训练，需要 EOS-aware 截断
7. **reward hacking 必须堵**：`agent_rl_math` 原本"不调工具"能拿 +0.50，比"调对工具但答错"（+0.50）不吃亏；加 `--no_tool_penalty 2.0` 后不调工具 −2.00
8. **MoE 的 aux_loss 会泄漏到主干**：`model_minimind.py:178` 没 detach 输入，加 detach 后梯度才只落在 router

### 我改过的代码（相对上游）

```
trainer/train_agent.py
  ├── reward_model 改为可选（找不到路径就跳过，省 3.6 GB）
  ├── 新增 rollout_batch_batched()（批量多轮 rollout，24x 加速）
  ├── 新增 _truncate_at_eos()（修 completion_mask 的 bug）
  ├── 新增 --no_tool_penalty / --batched_rollout 参数
  └── 日志新增 ToolOK / GTHit 诊断
trainer/rollout_engine.py
  └── 支持 temperature<=0 走贪心（用于等价性验证）
```

## 通知系统（重要，有严格规则）

脚本：`pi-notify`（在 PATH），Bark key 在 `~/.config/pi-notify/bark_key`。

**铁律**（用户明确要求，见 `/Users/apple/AGENTS.md`）：
1. 手机推送只在用户说「手机通知我」时才用 `-p`；**长任务（>30min）完成后用 `-L`（自动推手机）**
2. 用户在 Ghostty 前台时**不弹窗**（脚本自动检测 frontmost App）
3. **不用语音**
4. 横幅已关闭（实测不可靠）

```bash
pi-notify -L "标题" "内容"   # 长任务 → 横幅+弹窗+手机
pi-notify "标题" "内容"      # 短任务 → 只在不在 Ghostty 时弹窗
```

## 环境

- **AutoDL 实例已关机**（`connect.cqa1.seetacloud.com:37358`，密码 `EO5wM6rpERwyFBYxJg5K/ZbLTdUU5Z8k`）
  - 连续关机 **15 天**会被释放，届时数据不可恢复
  - 要重新开机需该物理机有空闲 GPU；可用「无卡模式」开机（¥0.1/h）先备份数据
- 重要数据已全部下载到本地，实例上只剩可重建的东西 + 5 个中间快照（已评测，不如 @9000/@7000）

## 下一步的可能方向（用户还没定）

1. **停止** —— AgentRL 结果已远超预期
2. **重跑 DPO** —— 修好验证集切分后重跑，做干净的 DPO vs GRPO 对比
3. **VLM 后训练** —— 用 Qwen3-VL-4B（4×A800 全参，ZeRO-2/3）
4. **试 sglang** —— 如果还想继续跑更多轮 AgentRL

## 用户当前在考虑的事（2026-11-23 提出）

在调研 VLM 后训练项目，候选：
- **Qwen3-VL 家族**（2B/4B/8B/32B + 30B-A3B/235B），工具链最成熟
- **Molmo**（AI2，PixMo 数据全开，但工具链不支持）
- 结论倾向：**用 Qwen3-VL 做模型，借 PixMo 的数据**

硬件假设：4×A800（4×80GB）。已确认：
- 8B 全参可行（ZeRO-3，32 GB/卡）
- 30B-A3B 全参**不可行**（480 GB 需求 > 320 GB 总量，任何并行都救不了）
- TP/PP 对 8B 无必要（单层仅 386 MB）
