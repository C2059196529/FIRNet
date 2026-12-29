import random

import numpy as np
import torch

from Model.util import rotate_Y
from Utils.metrics import FDE, JPE, APE


FRAME_IDX = [5, 10, 15, 20, 25]
HORIZONS = [200, 400, 600, 800, 1000]


def prepare_batch(batch, augmentation=False):
    batch_size, n_person = batch.shape[:2]
    original = (
        batch.permute(0, 2, 1, 3)
        .contiguous()
        .view(batch_size, 75, n_person, 15, 6)
        .float()
        .cuda()
    )
    total = original.clone()
    # 轴交换：位置 y<->z、速度 y<->z（评测积分前再换回）
    total[..., [1, 2]] = total[..., [2, 1]]
    total[..., [4, 5]] = total[..., [5, 4]]
    # 相机速度近似：观测窗（帧 1..49）全人全关节平均速度 → [3]
    camera_vel = total[:, 1:50, :, :, 3:].mean(dim=(1, 2, 3))
    total[..., 3:] -= camera_vel[:, None, None, None]
    # 用速度重新积分位置（锚在帧 0），保证位置与速度严格自洽
    total[..., :3] = total[:, 0:1, :, :, :3] + total[..., 3:].cumsum(dim=1)
    total = (
        total.permute(0, 2, 3, 1, 4).contiguous().view(batch_size, n_person * 15, 75, 6)
    )
    # 训练增强：绕 Y 轴随机旋转 + 0.8~1.2 随机缩放（位置与速度同步）
    if augmentation:
        total = rotate_Y(total, random.random() * 360)
        total *= random.random() * 0.4 + 0.8
    return original, total, camera_vel


def forecast_positions(pred_vel, original, camera_vel):
    batch_size, _, n_person, _, _ = original.shape
    future_vel = pred_vel[:, :, 50:].permute(0, 2, 1, 3).contiguous()
    # 相机速度加回、y/z 换回，与 original 同坐标系
    future_vel = future_vel + camera_vel[:, None, None]
    future_vel[..., [1, 2]] = future_vel[..., [2, 1]]
    motion_gt = original[..., :3].view(batch_size, 75, -1, 3)
    # 从观测末帧 x49 起逐帧累加 → 预测位置 [B,25,N*15,3]
    motion_pred = future_vel.cumsum(dim=1) + motion_gt[:, 49:50]
    # GT 取 original 的 49:74（与训练目标同一索引）→ [B,N,25,15,3]
    motion_gt = (
        motion_gt[:, 49:74].view(batch_size, 25, n_person, 15, 3).permute(0, 2, 1, 3, 4)
    )
    motion_pred = motion_pred.view(batch_size, 25, n_person, 15, 3).permute(
        0, 2, 1, 3, 4
    )
    return motion_pred, motion_gt


@torch.no_grad()
def validate(model, loader):
    model.eval()
    ape_total = np.zeros(5, dtype=np.float64)
    jpe_total = np.zeros(5, dtype=np.float64)
    fde_total = np.zeros(5, dtype=np.float64)
    batches = 0
    for test_data in loader:
        batches += 1
        original, total, camera_vel = prepare_batch(test_data)
        observed = total[:, :, :50]
        pred_vel = model(observed[..., :3], observed[..., 3:])
        motion_pred, motion_gt = forecast_positions(pred_vel, original, camera_vel)
        ape_total += APE(motion_pred, motion_gt, FRAME_IDX)
        jpe_total += JPE(motion_pred, motion_gt, FRAME_IDX)
        fde_total += FDE(motion_pred, motion_gt, FRAME_IDX)
    # 每个 batch 先求均值、再对 batch 平均（因此与 --batch-size 有关）
    return dict(
        JPE=jpe_total / batches, APE=ape_total / batches, FDE=fde_total / batches
    )


def format_metrics(metrics):
    rows = [
        "{0: <16} | {1:6d} | {2:6d} | {3:6d} | {4:6d} | {5:6d}".format(
            "Lengths", *HORIZONS
        )
    ]
    for name in ("JPE", "APE", "FDE"):
        rows.append(f"=== {name} Test Error ===")
        rows.append(
            "{0: <16} | {1:6.0f} | {2:6.0f} | {3:6.0f} | {4:6.0f} | {5:6.0f}".format(
                "Our", *metrics[name]
            )
        )
    return "\n".join(rows)
