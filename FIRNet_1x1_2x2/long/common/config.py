import os
from pathlib import Path


train_dataset_name = 'mocap_umpm'
test_dataset_name = 'mocap_umpm'
batch_size = 32
test_batch_size = 10
T_Model = 'firnet_long'
TJR_LAYERS = 2
FJTI_LAYERS = 2
PROTOCOL = 'firnet_long_15x3'
MODEL_CONFIG = dict(
    channels=128,
    heads=8,
    dropout=0.1,
    encoder_layers=1,
    decoder_layers=1,
    interaction_mode='motion',
)
LOSS_WEIGHTS = dict(future=50.0, reconstruction=20.0)
epochs = 100
joint_epochs = 80
Lrate = 0.001
BASE_DIR = Path(__file__).resolve().parents[1]


FRAME_IDX = [15, 30, 45]
HORIZONS = [1000, 2000, 3000]


def default_config():
    config = dict(
        model=MODEL_CONFIG.copy(),
        loss_weights=LOSS_WEIGHTS.copy(),
        history_reader='relative_time_key_only',
        input_coordinates='root_and_root_relative_input',
        input_projection='split_6_half_fuse_C_dct_180_C_long',
        message_value='relative_motion_12_32',
        epochs=epochs,
        joint_epochs=joint_epochs,
        calibration_batches=32,
        training_order='interaction_then_self',
        fixed_gate=0.5,
        base_fixed_gate=0.5,
        supervision='full_auxiliary_without_root_local',
        root_local_loss_scope='all_velocity_supervision',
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
        # 训练块 30 帧：前 15 观测（0:15）、后 15 目标（15:30）；测试 GT 14:59
        history_slice=[0, 15],
        velocity_target_slice=[15, 30],
        evaluation_slice=[14, 59],
        integration_anchor=14,
    )
    config['long_protocol'] = dict(
        source='AsymFormer_main',
        history=15,
        prediction_block=15,
        rollouts=3,
        raw_frames=60,
        data_slice=[0, 60],
        mupots_stride=2,
        gt_slice=[14, 59],
        frame_indices=[15, 30, 45],
        labels_ms=[1000, 2000, 3000],
        camera_removal=False,
        axis_swap=False,
        resampling='none_as_original_code',
        physical_fps_verified=False,
    )
    return config
