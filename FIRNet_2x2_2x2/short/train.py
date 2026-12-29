import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

import argparse
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from Model.model import FIRNet
from Utils.data import Data
from pipeline import prepare_batch, validate, format_metrics

from common.config import BASE_DIR, default_config
from common.checkpoint import (
    load_checkpoint,
    restore_state,
    save_checkpoint,
    seed_everything,
    update_best,
)
from common.losses import calibrate, training_forward, training_loss


def build_optimizer(core, config):
    parameters = [p for p in core.parameters() if p.requires_grad]
    lr = config['lr'] if core.phase == 'joint' else config['refine_lr']
    optimizer = torch.optim.AdamW(
        parameters, lr=lr, weight_decay=config['weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=config['step_size'], gamma=config['gamma']
    )
    return optimizer, scheduler


# 从第一阶段平均 JPE 最低的权重开始训练 TJR。
def enter_refine(core, config, progress):
    core.load_state_dict(progress.pop('stage1_best')['model'], strict=True)
    core.set_stage(config['joint_epochs'], config)
    return build_optimizer(core, config)


def prepare_run():
    parser = argparse.ArgumentParser(description='FIRNet 短期训练')
    parser.add_argument('--checkpoint', '--resume', type=Path, help='从完整 checkpoint 续训')
    parser.add_argument('--joint-epochs', type=int, help='第一阶段轮数，默认 80')
    parser.add_argument('--epochs', type=int, help='总轮数，默认 100')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()

    if args.checkpoint:
        if any(x is not None for x in (args.joint_epochs, args.epochs, args.seed)):
            parser.error('续训沿用 checkpoint 的轮数和种子')
        path = args.checkpoint.expanduser().resolve()
        saved = load_checkpoint(path)
        config = saved['config'].copy()
        if saved['epoch'] + 1 >= config['epochs']:
            parser.error('该 checkpoint 已完成设定的训练轮数。')
        model_dir = path.parent
    else:
        saved = None
        config = default_config()
        if args.joint_epochs is not None:
            config['joint_epochs'] = args.joint_epochs
            config['epochs'] = args.joint_epochs + 20
        if args.epochs is not None:
            config['epochs'] = args.epochs
        if args.seed is not None:
            config['seed'] = args.seed
            config['run_name'] += f'_s{args.seed}'
        if not 1 <= config['joint_epochs'] <= config['epochs']:
            parser.error('第一阶段轮数必须在 1 和总轮数之间')

        model_dir = BASE_DIR / 'train_model' / config['run_name']
        pretrained = BASE_DIR / 'train_model' / 'firnet' / '2x2best.pt'
        for path in model_dir.rglob('*.pt'):
            if path != pretrained:
                raise FileExistsError(f'检测到已有训练权重 {path}，请用 --resume 指定要恢复的 checkpoint')
    return config, saved, model_dir


def initialize_training(config, train_loader, saved):
    if saved is not None:
        return restore_state(saved, config, FIRNet, build_optimizer, device='cuda:0')

    core = FIRNet(**config['model'])
    calibrate(core.base, train_loader, config['calibration_batches'])
    core.set_stage(0, config)
    core = core.cuda(0)
    optimizer, scheduler = build_optimizer(core, config)
    progress = dict(best={}, global_step=0, elapsed_seconds=0.0, history=[])
    return core, optimizer, scheduler, progress, 0


def main():
    config, saved, model_dir = prepare_run()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Check CUDA_VISIBLE_DEVICES and the driver.')
    seed_everything(config['seed'])

    train_data = Data(dataset='mocap_umpm', mode=0, device='cuda:0')
    test_data = Data(dataset='mocap_umpm', mode=1, device='cuda:0')
    train_loader = DataLoader(train_data, batch_size=config['batch_size'], shuffle=True)
    test_loader = DataLoader(test_data, batch_size=config['test_batch_size'])

    core, optimizer, scheduler, progress, start_epoch = initialize_training(
        config, train_loader, saved
    )
    model = torch.nn.DataParallel(core)
    log_file = BASE_DIR / 'JRT_logs' / config['run_name'] / 'log.txt'
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open('a', encoding='utf-8') as log:
        tag = '恢复' if saved is not None else '随机初始化'
        log.write(f'{tag}; order: {config["training_order"]}; seed: {config["seed"]}\n')
        log.write(f'训练设置: {config!r}\n')
    del saved

    started, elapsed_before = time.time(), progress['elapsed_seconds']
    for epoch in range(start_epoch, config['epochs']):
        if epoch == config['joint_epochs']:
            optimizer, scheduler = enter_refine(core, config, progress)
        model.train()
        loss_sum, count, sums = 0.0, 0, {}
        for data in train_loader:
            _, total, _ = prepare_batch(data, augmentation=True)
            prediction, aux = training_forward(model, total)
            loss, statistics = training_loss(
                prediction, aux, total[..., 3:], config
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f'epoch {epoch} 出现非有限损失')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in core.parameters() if p.requires_grad],
                config['gradient_clip'],
                error_if_nonfinite=True,
            )
            optimizer.step()
            count += 1
            loss_sum += float(loss.detach())
            for name, value in statistics.items():
                sums[name] = sums.get(name, 0.0) + float(value.detach())
            progress['global_step'] += 1
        scheduler.step()
        statistics = {name: value / count for name, value in sums.items()}
        train_loss = loss_sum / count
        lr_text = '/'.join(f'{group["lr"]:.10f}' for group in optimizer.param_groups)
        stats_text = '; '.join(f'{name}: {value:.6f}' for name, value in statistics.items())
        progress['history'].append(
            dict(
                epoch=epoch,
                phase=core.phase,
                train_loss=train_loss,
                statistics=statistics,
                learning_rates=[group['lr'] for group in optimizer.param_groups],
            )
        )
        should_eval = (
            epoch == 0
            or (epoch + 1) % config['evaluation_interval'] == 0
            or epoch == config['epochs'] - 1
            or epoch + 1 == config['joint_epochs']
            or epoch == config['joint_epochs']
        )
        metrics, improved = None, []
        if should_eval:
            metrics = validate(model, test_loader)
            print(f'Epoch {epoch} ({core.phase})')
            print(format_metrics(metrics))
            improved = update_best(progress, metrics, core, epoch)
            progress['history'][-1]['metrics'] = metrics
        progress['elapsed_seconds'] = elapsed_before + time.time() - started
        for name in [*improved, 'last']:
            save_checkpoint(
                model_dir / f'{name}.pt', core, optimizer, scheduler, epoch, config, progress, metrics
            )
        with log_file.open('a', encoding='utf-8') as log:
            log.write(
                f'Epoch: {epoch}; Phase: {core.phase}\nTrain loss: {train_loss:.6f}; Next lr: {lr_text}\n'
            )
            log.write(
                f'Time since start: {progress["elapsed_seconds"] / 60:.1f} minutes.\n'
            )
            if metrics is not None:
                log.write(format_metrics(metrics) + '\n')
                for name, values in metrics.items():
                    log.write(
                        name
                        + ' (mm): '
                        + ', '.join(f'{value:.6f}' for value in values)
                        + '\n'
                    )
            log.write(stats_text + '\n\n')


if __name__ == '__main__':
    main()
