import torch.utils.data as data
import torch
import numpy as np
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[3] / 'data'


class Data(data.Dataset):
    def __init__(self, dataset, mode=0, device='cuda', transform=False, opt=None):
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
        self.device = device
        self.input_time = 50

    def __getitem__(self, index):
        position = torch.as_tensor(self.data[index], dtype=torch.float32)
        position = position.to(self.device).reshape(-1, 75, 15, 3)
        # 观测段与预测段分别差分，帧 0 和帧 50 的速度为零。
        velocity = torch.zeros_like(position)
        velocity[:, 1:] = position[:, 1:] - position[:, :-1]
        velocity[:, self.input_time] = 0
        return torch.cat((position, velocity), dim=-1).flatten(2)

    def __len__(self):
        return len(self.data)
