import os
from pathlib import Path


# 数据与评测沿用 49:74 协议；MuPoTS 不参与训练，也不用于挑选 checkpoint。
train_dataset_name = 'mocap_umpm'
test_dataset_name = 'mocap_umpm'
batch_size = 16
test_batch_size = 30
T_Model = 'firnet'
PROTOCOL = 'firnet_short_49_74'
MODEL_CONFIG = dict(channels=128, heads=8, dropout=0.1)
TJR_LAYERS = 2
FJTI_LAYERS = 2
LOSS_WEIGHTS = dict(future=50.0, reconstruction=20.0)
epochs = 100
joint_epochs = 80
Lrate = 0.001

BASE_DIR = Path(__file__).resolve().parents[1]


def default_config():
    return dict(
        model=MODEL_CONFIG.copy(),
        loss_weights=LOSS_WEIGHTS.copy(),
        history_reader='relative_time_key_only',
        message_value='relative_motion_12_32',
        epochs=epochs,
        joint_epochs=joint_epochs,
        calibration_batches=32,
        training_order='interaction_then_self',
        # 人与人平均系数；层内再 /(N-1)
        fixed_gate=0.5,
        base_fixed_gate=0.5,
        seed=2026,
        batch_size=batch_size,
        test_batch_size=test_batch_size,
        train_dataset=train_dataset_name,
        test_dataset=test_dataset_name,
        lr=Lrate,
        refine_lr=0.0005,
        weight_decay=0.01,
        step_size=10,
        gamma=0.8,
        gradient_clip=1.0,
        evaluation_interval=5,
        coarse_weight=0.5,
        visible_gpus=os.environ.get('CUDA_VISIBLE_DEVICES', '0'),
        run_name=T_Model,
        history_slice=[0, 50],
        velocity_target_slice=[49, 74],
        evaluation_slice=[49, 74],
        integration_anchor=49,
    )
