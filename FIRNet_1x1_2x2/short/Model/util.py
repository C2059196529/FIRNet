import numpy as np
import torch
import math


# 训练增强：绕 Y 轴旋转，输入 [B,N*15,T,6]，位置(0:3)与速度(3:6)同步旋转
def rotate_Y(input, beta):
    output = torch.zeros_like(input)
    beta = beta * (math.pi / 180)  # angle to radian
    output[..., 0] = np.cos(beta) * input[..., 0] + np.sin(beta) * input[..., 2]
    output[..., 2] = -np.sin(beta) * input[..., 0] + np.cos(beta) * input[..., 2]
    output[..., 1] = input[..., 1]

    output[..., 3] = np.cos(beta) * input[..., 3] + np.sin(beta) * input[..., 5]
    output[..., 5] = -np.sin(beta) * input[..., 3] + np.cos(beta) * input[..., 5]
    output[..., 4] = input[..., 4]
    return output


# [B,N*15,75,3] -> 前 50 帧历史重建速度 / 后 25 帧预测速度（长程另有 15/15 版本）
def process_pred(pred_vel):
    pred_vel_x = pred_vel[:, :, :50]
    pred_vel_y = pred_vel[:, :, 50:]

    return pred_vel_x, pred_vel_y
