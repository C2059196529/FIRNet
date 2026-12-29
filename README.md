# FIRNet: Forecast-Conditioned Interaction for Multi-Person 3D Motion Prediction

![Alt text](pic/Motivation.png)

## Abstract

Multi-person 3D motion prediction is challenging because future movement depends on both individual dynamics and interpersonal interactions. Existing methods capture fine-grained interactions, but often leave the relevance of others' historical motion to individual future joints and instants implicit, so irrelevant motion can dilute useful predictive cues. We propose FIRNet, a forecast-conditioned model that queries cross-person history for each target future state and refines the forecast within the target body to improve prediction accuracy. Our interaction evidence includes observed joint-pair motion and predicted relative geometry. We design Future-Conditioned Joint-Time Interaction (FJTI), in which each provisional target joint state at each future instant first queries historical tokens within source joints and then aggregates across source joints. Additionally, Target-Joint Refinement (TJR) combines the interaction-aware forecast with the target's own history to guide residual updates among its joints at each future instant. We evaluate three FIRNet configurations with different latent future predictor depths on CMU-Mocap (UMPM), MuPoTS-3D, and two mixed-person benchmarks.

## Interactive training dataset: https://drive.google.com/drive/folders/1RAdB1lf_ffN-GaWLYW9s9Ux1UvTbAWbe?usp=drive_link

```
your_project_folder/
├── data/
│   ├── mix/
│   │   ├── mix1_6persons.npy
│   │   ├── mix2_10persons.npy
│   ├── mocap/
│   │   ├── train_3_75_mocap_umpm.npy
│   │   ├── test_3_75_mocap_umpm.npy
│   ├── mupots3d/
│   │   ├── mupots_150_2persons.npy
│   │   ├── mupots_150_3persons.npy
│   └── README.md
├── FIRNet_1x1_2x2/
│   ├── short/
│   ├── long/
│   └── README.md
├── FIRNet_2x2_2x2/
├── FIRNet_3x3_2x2/
├── pic/
│   ├── Motivation.png
│   └── Overview.png
├── requirements.txt
├── LICENSE
└── README.md
```

## Requirements

- python==3.9
- pytorch==2.8.0+cu126
- numpy==1.26.3
- tqdm==4.67.1

```bash
pip install -r requirements.txt
```

## Pretrained weights

Each configuration directory contains its short-term and long-term checkpoints.

| Config            | LFP depth (encoder/decoder) | FJTI layers | TJR layers | Short-term weight | Long-term weight |
| ----------------- | --------------------------- | ----------- | ---------- | ----------------- | ---------------- |
| `FIRNet_1x1_2x2/` | 1 × 1                       | 2           | 2          | `1x1best.pt`      | `1x1longbest.pt` |
| `FIRNet_2x2_2x2/` | 2 × 2                       | 2           | 2          | `2x2best.pt`      | `2x2longbest.pt` |
| `FIRNet_3x3_2x2/` | 3 × 3                       | 2           | 2          | `3x3best.pt`      | `3x3longbest.pt` |

Short-term weights are in `short/train_model/firnet/`, long-term weights in `long/train_model/firnet_long/`.

| Weight           | SHA256                                                             |
| ---------------- | ------------------------------------------------------------------ |
| `1x1best.pt`     | `908153c177410519aba148a96d4aed0a925eb9b4e4d6e16461617fc63ced84c0` |
| `1x1longbest.pt` | `1f1d5679d5f05ccca77607814ee978c6000d3d8e9c5cbac333e87c3c00c3c576` |
| `2x2best.pt`     | `405d96f8a51f0a0f4d03c6329480efee6f648effb18bb154a907cf1b202e5df2` |
| `2x2longbest.pt` | `d4ba56a2a48ce2ffe3ef6d14f54dca3c4a2d89b6c05991854faaf118151453ee` |
| `3x3best.pt`     | `e0e04f45ddf2d399667b51fa1d65b0193719ad3e28b60482dab9bfb07d4ed256` |
| `3x3longbest.pt` | `646a87e555bf32bfe3a94ace39222224512f31644a94cf65c33a47b69456ab4d` |

## Training

```bash
cd FIRNet_1x1_2x2
python short/train.py
python long/train.py
```

Two-stage training: 80 joint epochs followed by 20 refinement epochs; seed 2026.

## Evaluation

```bash
cd FIRNet_1x1_2x2

# short-term: 50 observed frames -> 25 predicted frames
python short/test.py --checkpoint short/train_model/firnet/1x1best.pt --dataset all --batch-size 10

# long-term: 15 observed frames -> 15 predicted frames, rolled out 3 times
python long/test.py --checkpoint long/train_model/firnet_long/1x1longbest.pt --dataset all
```

## License

MIT — see [LICENSE](LICENSE).
