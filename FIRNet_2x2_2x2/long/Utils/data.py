from pathlib import Path

import numpy as np
import torch

DATA_DIR = Path(__file__).resolve().parents[3] / 'data'


class Data(torch.utils.data.Dataset):
    def __init__(self, dataset='mocap_umpm', mode=0, device='cuda:0', transform=False):
        paths = {
            'mocap_umpm': (
                'mocap/train_3_75_mocap_umpm.npy'
                if mode == 0
                else 'mocap/test_3_75_mocap_umpm.npy'
            ),
            'mupots': (
                'mupots3d/mupots_150_2persons.npy'
                if mode == 0
                else 'mupots3d/mupots_150_3persons.npy'
            ),
            'mix1': 'mix/mix1_6persons.npy',
            'mix2': 'mix/mix2_10persons.npy',
        }
        self.path = DATA_DIR / paths[dataset]
        self.data = np.load(self.path)
        if dataset == 'mupots':
            # MuPoTS 150 帧隔帧取 75
            self.data = self.data[:, :, ::2, :]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        position = torch.as_tensor(
            np.array(self.data[index, :, :60], dtype=np.float32)
        ).reshape(-1, 60, 15, 3)
        velocity = torch.zeros_like(position)
        velocity[:, 1:] = position[:, 1:] - position[:, :-1]
        # 观测段与预测段分别差分，帧 0 和帧 15 的速度为零。
        velocity[:, 15] = 0
        return torch.cat((position, velocity), dim=-1).flatten(2)
