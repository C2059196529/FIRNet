# FIRNet 2×2×2×2

本目录配置：LFP 编码器/解码器 2×2，FJTI 2 层，TJR 2 层。依赖、数据和权重说明见仓库根目录的 README.md 与 data/README.md。
数据统一放在仓库根目录的 `data/` 下。以下命令在本配置目录中执行。

## 评测

```bash
# 短期：50 帧观测 → 25 帧预测
python short/test.py --checkpoint short/train_model/firnet/2x2best.pt --dataset all --batch-size 10

# 长期：15 帧观测 → 15 帧预测，滚动 3 次
python long/test.py --checkpoint long/train_model/firnet_long/2x2longbest.pt --dataset all
```

## 训练

```bash
python short/train.py
python long/train.py
```

默认两阶段 80 + 20 轮，seed 2026。使用默认配置训练后，按任务选择相应命令续训。

```bash
# 短期
python short/train.py --resume short/train_model/firnet/last.pt

# 长期
python long/train.py --resume long/train_model/firnet_long/last.pt
```
