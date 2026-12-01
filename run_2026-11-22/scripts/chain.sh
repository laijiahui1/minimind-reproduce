#!/bin/bash
# 预训练 → SFT 自动接力
# 等 pretrain(seq=768) 退出，验证成功后再启动 SFT(seq=1024)
export PATH=/root/miniconda3/bin:$PATH
cd /root/autodl-tmp/minimind/trainer || exit 1

LOG=/root/chain.log
echo "[chain] $(date '+%F %T') 接力守护启动，等待预训练结束..." >> $LOG

# 等待预训练进程退出（最多等 8 小时）
for i in $(seq 1 480); do
    if ! pgrep -f "[t]rain_pretrain.py" > /dev/null; then
        echo "[chain] $(date '+%F %T') 预训练进程已退出（轮询 $i 次）" >> $LOG
        break
    fi
    sleep 60
done

if pgrep -f "[t]rain_pretrain.py" > /dev/null; then
    echo "[chain] $(date '+%F %T') 超时：预训练仍在运行，放弃接力" >> $LOG
    exit 1
fi

# 验证预训练成功：跑到最后一个 step 且没有 Traceback
OK_STEP=$(grep -ac "Epoch:\[2/2\](39695/39695)" /root/pretrain768.log)
ERR=$(grep -ac "Traceback" /root/pretrain768.log)
echo "[chain] 完成标记=$OK_STEP  异常=$ERR" >> $LOG

if [ "$OK_STEP" -lt 1 ] || [ "$ERR" -gt 0 ]; then
    echo "[chain] $(date '+%F %T') 预训练未正常完成，跳过 SFT" >> $LOG
    exit 1
fi

# 备份预训练权重
cp -f /root/autodl-tmp/minimind/out/pretrain_768.pth \
      /root/autodl-tmp/minimind/out/pretrain_768_seq768.pth
echo "[chain] 预训练权重已备份为 pretrain_768_seq768.pth" >> $LOG

echo "[chain] $(date '+%F %T') 启动 SFT (max_seq_len=1024)" >> $LOG
python -u train_full_sft.py \
    --max_seq_len 1024 \
    --use_compile 1 \
    --from_weight pretrain \
    --epochs 2 \
    --log_interval 20 --save_interval 5000 \
    > /root/sft1024.log 2>&1

RC=$?
echo "[chain] $(date '+%F %T') SFT 结束，返回码=$RC" >> $LOG
if [ "$RC" -eq 0 ]; then
    echo "[chain] DONE OK" >> $LOG
    cp -f /root/autodl-tmp/minimind/out/full_sft_768.pth \
          /root/autodl-tmp/minimind/out/full_sft_768_seq1024.pth
    echo "[chain] 权重已备份为 full_sft_768_seq1024.pth" >> $LOG
else
    echo "[chain] DONE FAILED" >> $LOG
fi
