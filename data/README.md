# 数据说明

三个配置共用仓库根目录的 `data/`。将 6 个预处理好的 `.npy` 文件按下表放入对应子目录，例如 `data/mocap/train_3_75_mocap_umpm.npy`。

| 文件                               | shape              | 用途                |
| ---------------------------------- | ------------------ | ------------------- |
| `mocap/train_3_75_mocap_umpm.npy`  | (13000, 3, 75, 45) | 训练                |
| `mocap/test_3_75_mocap_umpm.npy`   | (3000, 3, 75, 45)  | 评测                |
| `mupots3d/mupots_150_2persons.npy` | (176, 2, 150, 45)  | MuPoTS-3D，两人场景 |
| `mupots3d/mupots_150_3persons.npy` | (192, 3, 150, 45)  | MuPoTS-3D，三人场景 |
| `mix/mix1_6persons.npy`            | (1000, 6, 75, 45)  | Mix1                |
| `mix/mix2_10persons.npy`           | (1000, 10, 75, 45) | Mix2                |

载入并完成采样后，每个样本为 `(N, 75, 45)`：N 个人、75 帧、15 个关节 × 3 个坐标。
MuPoTS-3D 原文件为 150 帧，代码对帧轴取 `::2` 后为 75 帧；Mix2 用全部 10 人。

## 下载

Interactive training dataset: https://drive.google.com/drive/folders/1RAdB1lf_ffN-GaWLYW9s9Ux1UvTbAWbe?usp=drive_link
