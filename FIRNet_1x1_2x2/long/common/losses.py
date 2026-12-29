import torch

from pipeline import process_pred


def velocity_loss(pred_vel, gt_vel, weights):
    pred_x, pred_y = process_pred(pred_vel)
    target_y = gt_vel[:, :, 15:30]
    loss_future = torch.linalg.vector_norm(pred_y - target_y, dim=-1).mean()
    loss_recon = torch.linalg.vector_norm(pred_x - gt_vel[:, :, :15], dim=-1).mean()
    loss = weights['future'] * loss_future + weights['reconstruction'] * loss_recon
    return loss, (loss_future, loss_recon)


def future_cost(predicted, expected, weights):
    b, nj = predicted.shape[:2]
    predicted = predicted.reshape(b, nj // 15, 15, 15, 3)
    expected = expected.reshape_as(predicted)
    all_error = torch.linalg.vector_norm(predicted - expected, dim=-1).mean()
    return weights['future'] * all_error


def training_loss(prediction, aux, target, config):
    loss, parts = velocity_loss(prediction, target, config['loss_weights'])
    statistics = dict(zip(('future', 'reconstruction'), parts))
    expected = target[:, :, 15:30]
    coarse_loss = future_cost(aux['coarse'][:, :, 15:], expected, config['loss_weights'])
    loss = loss + config['coarse_weight'] * coarse_loss
    statistics['coarse_forecast'] = coarse_loss
    return loss, statistics


def training_forward(model, total):
    observed = total[:, :, :15]
    return model(observed[..., :3], observed[..., 3:], return_aux=True)
