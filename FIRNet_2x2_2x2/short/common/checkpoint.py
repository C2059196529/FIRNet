import copy
import os
import random
import shutil

import numpy as np
import torch

from common.config import PROTOCOL, TJR_LAYERS


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def capture_rng():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all(),
    )


def restore_rng(state):
    if len(state['cuda']) != torch.cuda.device_count():
        raise ValueError('恢复随机状态需与保存时相同数量的 GPU')
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu().to(torch.uint8))
    torch.cuda.set_rng_state_all([value.cpu().to(torch.uint8) for value in state['cuda']])


def save_checkpoint(path, core, optimizer, scheduler, epoch, config, progress, metrics=None):
    value = dict(
        protocol=PROTOCOL,
        tjr_layers=TJR_LAYERS,
        model=core.state_dict(),
        epoch=epoch,
        phase=core.phase,
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        rng=capture_rng(),
        learning_rates=[group['lr'] for group in optimizer.param_groups],
        config=config,
        progress=progress,
        metrics=metrics,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)
    if path.name == 'last.pt':
        directory = path.parent / 'epochs'
        directory.mkdir(exist_ok=True)
        snapshot = directory / f'epoch_{epoch:04d}.pt'
        temporary_epoch = snapshot.with_suffix('.tmp')
        shutil.copyfile(path, temporary_epoch)
        os.replace(temporary_epoch, snapshot)


# 综合分 = 0.5*JPE + 0.25*APE + 0.25*FDE，各自除以固定参考值再取 (均值+末帧)/2
def metric_score(metrics):
    reference = dict(JPE=149.0, APE=106.0, FDE=104.0)
    score = 0.0
    for name, weight in (('JPE', 0.5), ('APE', 0.25), ('FDE', 0.25)):
        values = np.asarray(metrics[name], dtype=np.float64)
        score += weight * float((values.mean() + values[-1]) / (2.0 * reference[name]))
    return score


def metric_scores(metrics):
    return dict(
        best=metric_score(metrics),
        best_jpe=float(np.mean(metrics['JPE'])),
        best_1s=float(metrics['JPE'][-1]),
    )


def update_best(progress, metrics, core, epoch):
    scores = metric_scores(metrics)
    scores[core.phase] = scores['best_jpe']
    improved = []
    for name, score in scores.items():
        if score < progress['best'].get(name, {}).get('score', float('inf')):
            progress['best'][name] = dict(score=score, epoch=epoch, phase=core.phase)
            improved.append(name)
    if 'joint' in improved:
        progress['stage1_best'] = dict(
            epoch=epoch,
            metrics=copy.deepcopy(metrics),
            model={k: v.detach().cpu().clone() for k, v in core.state_dict().items()},
        )
    return improved


def restore_state(saved, config, build_model, build_optimizer, device=None):
    core = build_model(**config['model'])
    if device is not None:
        core = core.to(device)
    core.load_state_dict(saved['model'], strict=True)
    core.set_stage(saved['epoch'], config)
    optimizer, scheduler = build_optimizer(core, config)
    optimizer.load_state_dict(saved['optimizer'])
    for parameter, state in optimizer.state.items():
        for name in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
            if name in state:
                state[name] = state[name].to(parameter.device)
    scheduler.load_state_dict(saved['scheduler'])
    restore_rng(saved['rng'])
    return core, optimizer, scheduler, copy.deepcopy(saved['progress']), saved['epoch'] + 1


def load_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=False)
