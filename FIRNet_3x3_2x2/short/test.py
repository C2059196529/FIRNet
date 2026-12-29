import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

import argparse
from pathlib import Path

import torch

from Model.model import FIRNet
from Utils.data import Data
from common.checkpoint import load_checkpoint, seed_everything
from common.config import BASE_DIR, T_Model
from pipeline import format_metrics, validate

test_dataset_name = 'mocap_umpm'
test_mode = 1
batch_size = 30
checkpoint_path = str(BASE_DIR / 'train_model' / T_Model / '3x3best.pt')


class InferenceChunks(torch.nn.Module):
    def __init__(self, model, size):
        super().__init__()
        self.model = model
        self.size = size

    def forward(self, position, velocity):
        predictions = []
        for begin in range(0, position.shape[0], self.size):
            end = begin + self.size
            predictions.append(self.model(position[begin:end], velocity[begin:end]))
        return torch.cat(predictions, dim=0)


def main():
    parser = argparse.ArgumentParser(description='FIRNet 短程测试')
    parser.add_argument('--checkpoint', default=checkpoint_path)
    parser.add_argument(
        '--dataset',
        default=test_dataset_name,
        choices=('mocap_umpm', 'mupots', 'mix1', 'mix2', 'all'),
    )
    parser.add_argument('--mode', type=int, choices=(0, 1), default=test_mode)
    parser.add_argument('--batch-size', type=int, default=batch_size)
    parser.add_argument('--microbatch', type=int, default=2, help='推理切块大小')
    args = parser.parse_args()
    if args.microbatch <= 0:
        parser.error('--microbatch must be positive')
    if args.batch_size <= 0:
        parser.error('--batch-size 必须为正数')
    if args.dataset != 'mupots' and args.mode != 1:
        parser.error('只有 mupots 支持 --mode 0 测试两人')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; check CUDA_VISIBLE_DEVICES and the driver.')

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    saved = load_checkpoint(checkpoint)
    config = saved['config']
    seed_everything(config['seed'])

    core = FIRNet(**config['model']).cuda(0)
    core.load_state_dict(saved['model'], strict=True)
    core.set_stage(saved['epoch'], config)
    parallel = torch.nn.DataParallel(core)
    # 推理切块（默认 2）：只降显存峰值，指标分组仍是 --batch-size
    model = InferenceChunks(parallel, args.microbatch)

    epoch, protocol = saved['epoch'], saved['protocol']
    del saved
    cases = (
        [('mocap_umpm', 1), ('mupots', 0), ('mupots', 1), ('mix1', 1), ('mix2', 1)]
        if args.dataset == 'all'
        else [(args.dataset, args.mode)]
    )
    for name, mode in cases:
        label = f'mupots_{2 if mode == 0 else 3}p' if name == 'mupots' else name
        print(f'-------------------------{label}-----------------------------')
        dataset = Data(dataset=name, mode=mode, device='cuda:0')
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
        )
        metrics = validate(model, loader)
        report = format_metrics(metrics)
        print(report)
        output = BASE_DIR / 'JRT_logs' / config['run_name'] / f'test_{label}.txt'
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('a', encoding='utf-8') as log:
            log.write(
                f'Checkpoint: {checkpoint}\nEpoch: {epoch}\nProtocol: {protocol}\n'
            )
            log.write(f'Dataset: {name}; mode: {mode}; batch_size: {args.batch_size}\n')
            log.write(report + '\n')
            for metric, values in metrics.items():
                log.write(
                    metric + ' (mm): ' + ', '.join(f'{x:.6f}' for x in values) + '\n'
                )
            log.write('\n')
        del loader, dataset


if __name__ == '__main__':
    main()
