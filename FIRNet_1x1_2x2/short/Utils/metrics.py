import numpy as np
import torch


# 先在每个人内平均关节误差，再对人和样本取平均，单位为 mm。
def JPE(V_pred, V_trgt, frame_idx):
    err = np.empty(len(frame_idx), dtype=np.float64)
    for idx, frame in enumerate(frame_idx):
        diff = V_trgt[:, :, frame - 1] - V_pred[:, :, frame - 1]
        per_sample = torch.norm(diff, dim=3).mean(dim=2).mean(dim=1)
        err[idx] = per_sample.detach().cpu().numpy().mean()
    return err * 1000


def APE(V_pred, V_trgt, frame_idx):
    # 以各自的根关节为原点。
    pred = V_pred - V_pred[:, :, :, :1]
    target = V_trgt - V_trgt[:, :, :, :1]
    return JPE(pred, target, frame_idx)


def FDE(V_pred, V_trgt, frame_idx):
    err = np.empty(len(frame_idx), dtype=np.float64)
    for idx, frame in enumerate(frame_idx):
        diff = V_trgt[:, :, frame - 1 : frame, :1] - V_pred[:, :, frame - 1 : frame, :1]
        err[idx] = torch.linalg.norm(diff, dim=-1).mean(1).mean().item()
    return err * 1000
