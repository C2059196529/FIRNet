import torch

from Model.util import process_pred
from pipeline import prepare_batch
from common.checkpoint import capture_rng, restore_rng


def velocity_loss(pred_vel, gt_vel, weights):
    pred_x, pred_y = process_pred(pred_vel)
    target_y = gt_vel[:, :, 49:74]
    loss_future = torch.linalg.vector_norm(pred_y - target_y, dim=-1).mean()
    loss_recon = torch.linalg.vector_norm(pred_x - gt_vel[:, :, :50], dim=-1).mean()
    loss = weights['future'] * loss_future + weights['reconstruction'] * loss_recon
    return loss, (loss_future, loss_recon)


def future_cost(predicted, expected, weights):
    b, nj = predicted.shape[:2]
    predicted = predicted.reshape(b, nj // 15, 15, 25, 3)
    expected = expected.reshape_as(predicted)
    all_error = torch.linalg.vector_norm(predicted - expected, dim=-1).mean()
    return weights['future'] * all_error


def training_loss(prediction, aux, target, config):
    loss, parts = velocity_loss(prediction, target, config['loss_weights'])
    statistics = dict(zip(('future', 'reconstruction'), parts))
    expected = target[:, :, 49:74]
    coarse_loss = future_cost(aux['coarse'][:, :, 50:], expected, config['loss_weights'])
    loss = loss + config['coarse_weight'] * coarse_loss
    statistics['coarse_forecast'] = coarse_loss
    return loss, statistics


def training_forward(model, total):
    observed = total[:, :, :50]
    return model(observed[..., :3], observed[..., 3:], return_aux=True)


@torch.no_grad()
def calibrate(core, loader, batches):
    rng = capture_rng()
    squares = torch.zeros(2, dtype=torch.float64)
    count = 0
    try:
        for index, data in enumerate(loader):
            if index >= batches:
                break
            _, total, _ = prepare_batch(data)
            # 未来速度 [B,N*15,25,3] → 与其累计量一起算 RMS
            velocity = total[:, :, 49:74, 3:]
            values = (
                torch.stack((velocity, velocity.cumsum(-2)), dim=-1)
                .reshape(-1, 2)
                .double()
            )
            squares += values.square().sum(0).cpu()
            count += values.shape[0]
        core.motion_scale.copy_((squares / count).sqrt().clamp_min(1e-4))
        core.scale_ready.fill_(True)
    finally:
        restore_rng(rng)
