import os

os.environ['NUMPY_MADVISE_HUGEPAGE'] = '0'
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from Model.model import FIRNet
from Utils.data import Data
from pipeline import format_metrics, validate
from common.checkpoint import load_checkpoint, seed_everything
from common.config import BASE_DIR, HORIZONS, PROTOCOL


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument(
        '--dataset',
        default='all',
        choices=('all', 'mocap_umpm', 'mupots_2p', 'mupots_3p', 'mix1', 'mix2_10p'),
    )
    parser.add_argument('--output-root', default='outputs/long_results')
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    saved = load_checkpoint(checkpoint)
    config = saved['config']
    seed_everything(config['seed'])
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Check CUDA_VISIBLE_DEVICES and the driver.')
    core = FIRNet(**config['model']).cuda(0)
    core.load_state_dict(saved['model'], strict=True)
    # 按 checkpoint 的 epoch 决定是否叠加 TJR
    core.set_stage(saved['epoch'], config)
    model = torch.nn.DataParallel(core)
    root = BASE_DIR / args.output_root / config['run_name'] / checkpoint.stem
    root.mkdir(parents=True, exist_ok=True)
    cases = (
        ['mocap_umpm', 'mupots_2p', 'mupots_3p', 'mix1', 'mix2_10p']
        if args.dataset == 'all'
        else [args.dataset]
    )
    for label in cases:
        dataset = Data(
            dataset=(
                'mupots'
                if label.startswith('mupots')
                else 'mix2' if label == 'mix2_10p' else label
            ),
            mode=0 if label == 'mupots_2p' else 1,
        )
        loader = DataLoader(dataset, batch_size=10)
        scores, batches = validate(model, loader, microbatch=2)
        metrics = {k: v.tolist() for k, v in scores.items()}
        result = dict(
            run=config['run_name'],
            phase=saved['phase'],
            epoch=saved['epoch'],
            checkpoint=str(checkpoint),
            dataset=label,
            people=int(dataset.data.shape[1]),
            scenes=len(dataset),
            batches=batches,
            metric_batch=loader.batch_size,
            horizons_ms=HORIZONS,
            metrics=metrics,
            protocol=PROTOCOL,
            config=config,
            source_protocol='AsymFormer_main long data and three-block rollout; no added FPS resampling',
        )
        p = root / (label + '.json')
        tmp = p.with_suffix('.tmp')
        tmp.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8'
        )
        os.replace(tmp, p)
        text = (
            format_metrics(metrics)
            + '\n'
            + '\n'.join(
                k + ' (mm): ' + ', '.join(f'{x:.6f}' for x in v)
                for k, v in metrics.items()
            )
        )
        (root / (label + '.txt')).write_text(text, encoding='utf-8')
        print(label, '\n' + text, flush=True)


if __name__ == '__main__':
    main()
