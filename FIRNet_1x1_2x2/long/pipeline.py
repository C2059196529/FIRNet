import random

import numpy as np
import torch

from Model.util import rotate_Y
from Utils.metrics import JPE, APE, FDE
from common.config import FRAME_IDX


def prepare_batch(batch, augmentation=False):
    b, n = batch.shape[:2]
    device = (
        torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    )
    original = (
        batch.permute(0, 2, 1, 3)
        .contiguous()
        .reshape(b, 60, n, 15, 6)
        .float()
        .to(device)
    )
    # [B,N*15,60,6]：长程不做轴交换、不做相机补偿
    total = original.permute(0, 2, 3, 1, 4).contiguous().reshape(b, n * 15, 60, 6)
    # 增强：绕 Y 轴随机旋转 + 0.8~1.2 随机缩放
    if augmentation:
        total = rotate_Y(total, random.random() * 360)
        total = total * (random.random() * 0.4 + 0.8)
    return original, total, None


def process_pred(value):
    return value[:, :, :15], value[:, :, 15:]


@torch.no_grad()
def rollout(model, observed):
    current = observed
    positions = []
    # 只在第一段读取真实历史；后两段输入完全来自上一段预测的位置和速度。
    for _ in range(3):
        output = model(current[..., :3].contiguous(), current[..., 3:].contiguous())
        velocity = output[:, :, 15:]
        # 从上一段末帧积分 → [B,N*15,15,3]
        position = velocity.cumsum(2) + current[:, :, -1:, :3]
        positions.append(position)
        current = torch.cat((position, velocity), dim=-1)
    b, nj = observed.shape[:2]
    return (
        torch.cat(positions, dim=2)
        .reshape(b, nj // 15, 15, 45, 3)
        .permute(0, 1, 3, 2, 4)
    )


@torch.no_grad()
def validate(model, loader, microbatch=None):
    model.eval()
    totals = {m: np.zeros(3, dtype=np.float64) for m in ('JPE', 'APE', 'FDE')}
    count = 0
    for raw in loader:
        original, total, _ = prepare_batch(raw)
        observed = total[:, :, :15]
        if microbatch is None:
            prediction = rollout(model, observed)
        else:
            # 仅切分推理，拼回原 batch 后计算指标。
            prediction = torch.cat([rollout(model, part) for part in observed.split(microbatch)])
        # GT 14:59（45 帧），与积分锚点 14 配套
        target = original[:, 14:59, ..., :3].permute(0, 2, 1, 3, 4)
        for m, fn in (('JPE', JPE), ('APE', APE), ('FDE', FDE)):
            totals[m] += fn(prediction, target, FRAME_IDX)
        count += 1
    return {k: v / count for k, v in totals.items()}, count


def format_metrics(metrics):
    lines = ['Lengths          |   1000 |   2000 |   3000']
    for m in ('JPE', 'APE', 'FDE'):
        lines += [
            '=== ' + m + ' Test Error ===',
            'Our              | ' + ' | '.join(f'{v:6.0f}' for v in metrics[m]),
        ]
    return '\n'.join(lines)
