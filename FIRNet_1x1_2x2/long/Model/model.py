import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from common.config import FJTI_LAYERS, TJR_LAYERS, MODEL_CONFIG

torch.backends.mha.set_fastpath_enabled(False)

EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (0, 4),
    (4, 5),
    (5, 6),
    (0, 7),
    (7, 8),
    (7, 9),
    (9, 10),
    (10, 11),
    (7, 12),
    (12, 13),
    (13, 14),
)


def dct_matrix(frames, coefficients):
    time = torch.arange(frames, dtype=torch.float32)[None]
    frequency = torch.arange(coefficients, dtype=torch.float32)[:, None]
    matrix = torch.cos(math.pi * (time + 0.5) * frequency / frames)
    matrix[0] *= math.sqrt(1.0 / frames)
    matrix[1:] *= math.sqrt(2.0 / frames)
    return matrix


def time_encoding(frames, channels):
    time = torch.arange(frames, dtype=torch.float32)[:, None]
    frequency = torch.exp(
        torch.arange(0, channels, 2, dtype=torch.float32)
        * (-math.log(10000.0) / channels)
    )
    result = torch.zeros(frames, channels)
    result[:, 0::2] = torch.sin(time * frequency)
    result[:, 1::2] = torch.cos(time * frequency)
    return result


def transformer(channels, heads, dropout):
    return nn.TransformerEncoderLayer(
        channels,
        heads,
        channels * 2,
        dropout=dropout,
        activation='gelu',
        batch_first=True,
        norm_first=True,
    )


class FutureBlock(nn.Module):
    def __init__(self, channels, heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.self_attention = nn.MultiheadAttention(
            channels, heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(channels)
        self.memory_norm = nn.LayerNorm(channels)
        self.cross_attention = nn.MultiheadAttention(
            channels, heads, dropout=dropout, batch_first=True
        )
        self.norm3 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, future, memory):
        normalized = self.norm1(future)
        message, _ = self.self_attention(
            normalized, normalized, normalized, need_weights=False
        )
        future = future + self.dropout(message)
        normalized = self.norm2(future)
        memory = self.memory_norm(memory)
        message, _ = self.cross_attention(
            normalized, memory, memory, need_weights=False
        )
        future = future + self.dropout(message)
        return future + self.dropout(self.ffn(self.norm3(future)))


class JointBlock(nn.Module):
    def __init__(self, channels, heads, dropout):
        super().__init__()
        self.layer = transformer(channels, heads, dropout)

    def forward(self, value, skeleton):
        b, n, j, t, c = value.shape
        value = value.permute(0, 1, 3, 2, 4).reshape(b * n * t, j, c)
        value = self.layer(value, src_mask=skeleton)
        return value.reshape(b, n, t, j, c).permute(0, 1, 3, 2, 4)


# 自身预测：根/局部在输入端分解，融合后统一编码和预测。
class LFP(nn.Module):
    def __init__(
        self, channels, heads, dropout,
        encoder_layers=MODEL_CONFIG['encoder_layers'],
        decoder_layers=MODEL_CONFIG['decoder_layers'],
    ):
        super().__init__()
        self.channels = channels
        self.root_input = nn.Linear(6, channels // 2)
        self.local_input = nn.Linear(6, channels // 2)
        self.fusion = nn.Linear(channels, channels)
        # 5 帧拼一个 patch token
        self.patch = nn.Linear(5 * channels, channels)
        # DCT：root 6 维 + local 6 维，各取 15 个系数
        self.dct = nn.Linear(12 * 15, channels)
        self.identity = nn.Parameter(torch.randn(15, channels) * 0.02)
        self.register_buffer('basis', dct_matrix(15, 15))
        self.register_buffer('history_time', time_encoding(15, channels))
        self.register_buffer('future_time', time_encoding(15, channels))
        self.temporal = nn.ModuleList(
            transformer(channels, heads, dropout) for _ in range(encoder_layers)
        )
        self.spatial = nn.ModuleList(
            JointBlock(channels, heads, dropout) for _ in range(encoder_layers)
        )
        self.future = nn.ModuleList(
            FutureBlock(channels, heads, dropout) for _ in range(decoder_layers)
        )
        self.future_spatial = nn.ModuleList(
            JointBlock(channels, heads, dropout) for _ in range(decoder_layers)
        )
        self.reconstruction = nn.Linear(channels, 15)
        nn.init.normal_(self.reconstruction.weight, std=0.001)
        nn.init.zeros_(self.reconstruction.bias)

    def forward(self, position, velocity, skeleton):
        b, n, j, frames, _ = position.shape
        c = self.channels
        root_p, root_v = position[:, :, :1], velocity[:, :, :1]
        root = torch.cat((root_p - root_p[..., -1:, :], root_v), dim=-1).expand(-1, -1, j, -1, -1)
        local = torch.cat((position - root_p, velocity - root_v), dim=-1)
        frame = self.fusion(torch.cat((self.root_input(root), self.local_input(local)), dim=-1))
        patches = frames // 5
        patch = self.patch(frame.reshape(b, n, j, patches, 5 * self.channels))
        coefficients = torch.matmul(torch.cat((root, local), dim=-1).transpose(-1, -2), self.basis.T)
        patch = patch + self.dct(coefficients.flatten(-2))[:, :, :, None]
        patch = patch + self.history_time[2:frames:5]
        recent = frame[..., -10:, :] + self.history_time[-10:]
        memory = torch.cat((patch, recent), dim=3) + self.identity[None, None, :, None]
        for temporal, spatial in zip(self.temporal, self.spatial):
            memory = temporal(memory.reshape(b * n * j, 13, c)).reshape(b, n, j, 13, c)
            memory = spatial(memory, skeleton)
        future = memory[..., -1:, :] + self.future_time
        for temporal, spatial in zip(self.future, self.future_spatial):
            future = temporal(future.reshape(b * n * j, 15, c), memory.reshape(b * n * j, 13, c))
            future = spatial(future.reshape(b, n, j, 15, c), skeleton)
        state = F.layer_norm(future, (c,))
        # L_history 重建头：[B,N,15,3,C] -> [B,N,15,15,3]（每 token 出 5 帧速度）
        reconstruction = self.reconstruction(memory[..., :3, :]).reshape(b, n, j, 15, 3)
        return (state, memory, reconstruction)


# TJR 在同一人、同一预测时刻的关节之间传递消息。
class TJR(nn.Module):
    def __init__(self, channels, heads, dropout):
        super().__init__()
        self.heads = heads
        self.query_norm = nn.LayerNorm(channels)
        self.source_norm = nn.LayerNorm(channels)
        self.source = nn.Linear(channels * 2, channels)
        self.query = nn.Linear(channels, channels)
        self.key = nn.Linear(channels, channels)
        self.value = nn.Linear(channels, channels)
        self.geometry = nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Linear(64, heads))
        self.ffn = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels),
        )
        self.message_norm = nn.LayerNorm(channels)
        self.output = nn.Linear(channels, channels, bias=False)
        nn.init.normal_(self.output.weight, std=0.001)
        self.dropout = nn.Dropout(dropout)

    def forward(self, state, coarse, memory, geometry, gate):
        (b, n, j, t, c) = state.shape
        (h, d) = (self.heads, c // self.heads)
        (coarse_weight, history_weight) = (self.source.weight[:, :c], self.source.weight[:, c:])
        # K、V 使用固定的交互结果和自身历史均值，Q 随层更新。
        history_source = F.linear(memory.mean(3, keepdim=True), history_weight, self.source.bias)
        source = self.source_norm(F.linear(coarse, coarse_weight) + history_source)
        query = self.query(self.query_norm(state)).reshape(b, n, j, t, h, d).permute(0, 1, 4, 3, 2, 5)
        key = self.key(source).reshape(b, n, j, t, h, d).permute(0, 1, 4, 3, 2, 5)
        value = self.value(source).reshape(b, n, j, t, h, d).permute(0, 1, 4, 3, 2, 5)
        score = torch.einsum('bnhtkd,bnhtld->bnhtkl', query, key) / math.sqrt(d)
        index = torch.arange(n, device=geometry.device)
        own_geometry = geometry[:, index, index]
        bias = self.geometry(own_geometry).tanh().permute(0, 1, 5, 2, 3, 4)
        attention = self.dropout((score + bias).softmax(-1))
        message = torch.einsum('bnhtkl,bnhtld->bnhtkd', attention, value)
        message = message.permute(0, 1, 3, 4, 2, 5).reshape(b, n, t, j, c)
        message = self.output(self.message_norm(message + self.ffn(message)))
        diagonal = gate.diagonal(dim1=1, dim2=2)
        message = self.dropout(message) * diagonal[:, :, None, None, None]
        return (message / max(1, n - 1)).permute(0, 1, 3, 2, 4)


class UnifiedFuture(nn.Module):
    def __init__(
        self,
        channels=MODEL_CONFIG['channels'],
        heads=MODEL_CONFIG['heads'],
        dropout=MODEL_CONFIG['dropout'],
        encoder_layers=MODEL_CONFIG['encoder_layers'],
        decoder_layers=MODEL_CONFIG['decoder_layers'],
    ):
        super().__init__()
        self.channels = channels
        self.own = LFP(channels, heads, dropout, encoder_layers, decoder_layers)
        self.decoder = nn.Sequential(
            nn.Linear(channels, channels // 2), nn.GELU(), nn.Linear(channels // 2, 3)
        )
        nn.init.normal_(self.decoder[-1].weight, std=0.001)
        nn.init.zeros_(self.decoder[-1].bias)
        self.tjr_layers = nn.ModuleList(
            TJR(channels, heads, dropout) for _ in range(TJR_LAYERS)
        )
        skeleton = torch.full((15, 15), -1.5)
        skeleton.fill_diagonal_(0)
        for first, second in EDGES:
            skeleton[first, second] = skeleton[second, first] = 0
        # B_skel：对角与骨连接为 0，其余 -1.5（加性 mask）
        self.register_buffer('skeleton', skeleton)
        # [RMS(未来速度), RMS(累计量)]，calibrate 写入；decode 只乘 [0]
        self.register_buffer('motion_scale', torch.tensor([0.01, 0.1]))
        self.register_buffer('scale_ready', torch.tensor(False))
        self.register_buffer('correction_strength', torch.tensor(0.0))


    # [B,N,15,T,C] -> 速度 [B,N,15,T,3]（乘训练集 RMS 还原量纲）
    def decode(self, state):
        return self.decoder(state) * self.motion_scale[0]

    @staticmethod
    def pair_geometry(position, velocity):
        p, v = position.permute(0, 1, 3, 2, 4), velocity.permute(0, 1, 3, 2, 4)
        # dp/dv [B,N,N,T,15_k,15_l,3]；distance/radial [.,1]
        dp = p[:, None, :, :, None] - p[:, :, None, :, :, None]
        dv = v[:, None, :, :, None] - v[:, :, None, :, :, None]
        distance = torch.linalg.vector_norm(dp, dim=-1, keepdim=True)
        radial = (dp * dv).sum(-1, keepdim=True) / distance.clamp_min(1e-6)
        # 8 维关节对几何 g（给 FJTI 的 bias/Value 与 TJR 的 bias）
        return torch.cat((dp, dv, distance, radial), dim=-1)


# 返回 list[N]：每项 [B,N-1,15_k,15_l,15,12]（只在观测段）
def relative_motion_history(position, velocity, scale):
    b, n, j, frames, _ = position.shape
    velocity = velocity.clone()
    velocity[..., 0, :] = 0
    change = torch.zeros_like(velocity)
    change[..., 2:, :] = velocity[..., 2:, :] - velocity[..., 1:-1, :]
    scale = scale.clamp_min(1e-6)
    feature = (velocity / scale).asinh()
    change_feature = (change / scale).asinh()
    result = []
    for receiver in range(n):
        sources = [index for index in range(n) if index != receiver]
        dp = position[:, sources, None] - position[:, receiver, None, :, None]
        # 12 维 = Δx(3)+v_target(3)+v_source(3)+δv_source(3)，各自 asinh 归一
        result.append(
            torch.cat(
                (
                    dp.asinh(),
                    feature[:, receiver, None, :, None].expand_as(dp),
                    feature[:, sources, None].expand_as(dp),
                    change_feature[:, sources, None].expand_as(dp),
                ),
                dim=-1,
            )
        )
    return result


class MotionValue(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.frame = nn.Sequential(nn.Linear(12, 32), nn.LeakyReLU(0.1))
        self.patch = nn.Linear(5 * 32, 32)
        self.recent = nn.Linear(32, 32)
        self.residual = nn.Sequential(
            nn.LayerNorm(32), nn.Linear(32, 64), nn.LeakyReLU(0.1), nn.Linear(64, 32)
        )
        self.output = nn.Linear(32, channels, bias=False)

    def forward(self, history):
        frame = self.frame(history)
        patch = self.patch(frame.reshape(*frame.shape[:-2], 3, 5 * 32))
        recent = self.recent(frame[..., -10:, :])
        # 13 token x 32 维（与自身历史 3+10 同构）
        tokens = torch.cat((patch, recent), dim=-2)
        return tokens + self.residual(tokens)


# FJTI：目标未来查询选择邻居历史和来源关节，读取具体相对运动内容。
class FJTI(nn.Module):
    def __init__(self, channels, heads, dropout):
        super().__init__()
        self.heads = heads
        self.future_norm = nn.LayerNorm(channels)
        self.history_norm = nn.LayerNorm(channels)
        self.history_attention = nn.MultiheadAttention(
            channels, heads, dropout=dropout, batch_first=True
        )
        self.source = nn.Sequential(
            nn.Linear(2 * channels, channels), nn.LayerNorm(channels)
        )
        self.query_norm = nn.LayerNorm(channels)
        self.query = nn.Linear(channels, channels)
        self.key = nn.Linear(channels, channels)
        self.value = nn.Linear(channels, channels)
        self.edge = nn.Sequential(
            nn.Linear(8, 32), nn.LeakyReLU(0.1), nn.Linear(32, 16), nn.Tanh()
        )
        self.edge_score = nn.Linear(16, heads, bias=False)
        self.edge_value = nn.Linear(16, channels, bias=False)
        self.ffn = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, channels * 2),
            nn.LeakyReLU(0.1),
            nn.Linear(channels * 2, channels),
        )
        self.message_norm = nn.LayerNorm(channels)
        self.output = nn.Linear(channels, channels, bias=False)
        nn.init.normal_(self.output.weight, std=0.001)
        self.dropout = nn.Dropout(dropout)
        self.motion_value = MotionValue(channels)
        self.motion_time_key = nn.Sequential(
            nn.LayerNorm(32), nn.Linear(32, channels, bias=False)
        )
        nn.init.normal_(self.motion_time_key[1].weight, std=0.01)

    # state [B,N,J,T,C]，memory [B,N,J,S,C]。
    def forward(self, state, own_state, memory, geometry, gate, motion_history):
        (b, n, j, t, c) = state.shape
        (h, d) = (self.heads, c // self.heads)
        if n == 1:
            return torch.zeros_like(state)
        s = memory.shape[3]
        weights = self.history_attention.in_proj_weight.chunk(3, dim=0)
        biases = self.history_attention.in_proj_bias.chunk(3, dim=0)
        query_time = F.linear(self.future_norm(state), weights[0], biases[0])
        history = self.history_norm(memory)
        # 拆头后，目标 Q 为 [B,N,h,T,J,d]，历史 K/V 为 [B,N,h,J,S,d]。
        history_key = F.linear(history, weights[1], biases[1])
        history_value = F.linear(history, weights[2], biases[2])
        query_time = query_time.reshape(b, n, j, t, h, d).permute(0, 1, 4, 3, 2, 5)
        history_key = history_key.reshape(b, n, j, s, h, d).permute(0, 1, 4, 2, 3, 5)
        history_value = history_value.reshape(b, n, j, s, h, d).permute(0, 1, 4, 2, 3, 5)
        query_joint = self.query(self.query_norm(state))
        query_joint = query_joint.reshape(b, n, j, t, h, d).permute(0, 1, 4, 3, 2, 5)
        # q^T(Wk x + b) = (Wk^T q)^T x + q^T b，将投影移到较小的Q上。
        joint_query = torch.einsum('bnhtkd,hdc->bnhtkc', query_joint, self.key.weight.reshape(h, d, c))
        joint_bias = torch.einsum('bnhtkd,hd->bnhtk', query_joint, self.key.bias.reshape(h, d))
        edge_weights = self.edge_value.weight.reshape(h, d, 16)
        fusion_weight = self.source[0].weight
        (future_weight, history_weight) = (fusion_weight[:, :c], fusion_weight[:, c:])
        combined_weight = history_weight @ self.history_attention.out_proj.weight
        combined_bias = torch.nn.functional.linear(self.history_attention.out_proj.bias, history_weight, self.source[0].bias)
        future_source = torch.nn.functional.linear(own_state, future_weight).permute(0, 1, 3, 2, 4)
        history_value_fused = torch.einsum('ohd,bnhlsd->bnhlso', combined_weight.reshape(c, h, d), history_value)
        results = []
        for receiver in range(n):
            sources = [index for index in range(n) if index != receiver]
            # score_time [B,N-1,h,15,15_k,15_l,S]：目标时刻 t x 源关节 l x 历史 token s
            score_time = torch.einsum('bhtkd,bmhlsd->bmhtkls', query_time[:, receiver], history_key[:, sources]) / math.sqrt(d)
            tokens = self.motion_value(motion_history[receiver])
            motion_key = self.motion_time_key(tokens).reshape(b, n - 1, j, j, s, h, d)
            motion_key = motion_key.permute(0, 1, 5, 2, 3, 4, 6)
            score_time = score_time + torch.einsum('bhtkd,bmhklsd->bmhtkls', query_time[:, receiver], motion_key) / math.sqrt(d)
            # α 在历史轴归一化，同一组权重读取历史表征和相对运动。
            time_weights = score_time.softmax(-1)
            attention_time = F.dropout(time_weights, p=self.history_attention.dropout, training=self.training)
            # Σ_s α·V_H（已复合 out_proj 与 W_r 历史半区）-> [B,N-1,15,15_k,15_l,C]
            history_fused = torch.einsum('bmhtkls,bmhlso->bmtklo', attention_time, history_value_fused[:, sources]) + combined_bias
            # r = LN(W_r[Z0_{j,l,t} | H_bar]) -> [B,N-1,15,15_k,15_l,C]
            source = self.source[1](history_fused + future_source[:, sources, :, None])
            score_joint = (torch.einsum('bhtkc,bmtklc->bmhtkl', joint_query[:, receiver], source) + joint_bias[:, receiver].unsqueeze(1).unsqueeze(-1)) / math.sqrt(d)
            edge = self.edge(geometry[:, receiver, sources])
            bias = self.edge_score(edge).permute(0, 1, 5, 2, 3, 4)
            # β 在来源关节轴归一化，几何偏置来自初步预测。
            attention_joint = self.dropout((score_joint + bias).softmax(-1))
            # 先按 α、β 在 32 维空间聚合，再用合并的投影映射到 C 维。
            selected = torch.einsum('bmhtkls,bmklsr->bmhtklr', attention_time, tokens)
            selected = torch.einsum('bmhtkl,bmhtklr->bmhtkr', attention_joint, selected)
            value_weights = (self.value.weight @ self.motion_value.output.weight).reshape(h, d, 32)
            message = torch.einsum('bmhtkr,hdr->bmhtkd', selected, value_weights)
            # Dropout 后权重和未必为 1，Value 偏置按实际权重和缩放。
            mass = (attention_joint * attention_time.sum(-1)).sum(-1)
            message = message + mass[..., None] * self.value.bias.reshape(1, 1, h, 1, 1, d)
            # 几何 Value：Σ_l β·φ(g) -> [B,N-1,h,15,15,16]
            relative = torch.einsum('bmhtkl,bmtkle->bmhtke', attention_joint, edge)
            message = message + torch.einsum('bmhtke,hde->bmhtkd', relative, edge_weights)
            message = message.permute(0, 1, 3, 4, 2, 5).reshape(b, n - 1, t, j, c)
            message = self.output(self.message_norm(message + self.ffn(message)))
            message = self.dropout(message) * gate[:, receiver, sources, None, None, None]
            results.append((message.sum(1) / (n - 1)).transpose(1, 2))
        return torch.stack(results, dim=1)


# 第一阶段训练 LFP、速度解码器和 FJTI，第二阶段只训练 TJR。
class FIRNet(nn.Module):
    def __init__(
        self,
        channels=MODEL_CONFIG['channels'],
        heads=MODEL_CONFIG['heads'],
        dropout=MODEL_CONFIG['dropout'],
        encoder_layers=MODEL_CONFIG['encoder_layers'],
        decoder_layers=MODEL_CONFIG['decoder_layers'],
        interaction_mode=MODEL_CONFIG['interaction_mode'],
    ):
        super().__init__()
        self.interaction_mode = interaction_mode
        self.base = UnifiedFuture(
            channels, heads, dropout, encoder_layers, decoder_layers
        )
        self.fjti_layers = nn.ModuleList(
            FJTI(channels, heads, dropout) for _ in range(FJTI_LAYERS)
        )
        # 关闭交互时也保留相同的初始化随机数消耗。
        if interaction_mode == 'none':
            self.fjti_layers = nn.ModuleList()
        self.phase = 'joint'
        self.fixed_gate = 0.5
        self.set_stage(0, dict(joint_epochs=80, fixed_gate=0.5))

    def set_stage(self, epoch, config):
        self.phase = 'joint' if epoch < config['joint_epochs'] else 'refine'
        self.fixed_gate = config['fixed_gate']
        self.activation_checkpointing = bool(
            config.get('activation_checkpointing', False)
        )
        for name, parameter in self.named_parameters():
            if self.phase == 'joint':
                active = name.startswith(
                    (
                        'base.own.',
                        'base.decoder.',
                        'fjti_layers.',
                    )
                )
            else:
                active = name.startswith('base.tjr_layers.')
            parameter.requires_grad_(active)
            if not active:
                parameter.grad = None
        self.train(self.training)

    def train(self, mode=True):
        nn.Module.train(self, mode)
        if self.phase == 'joint':
            self.base.own.train(mode)
            self.base.decoder.train(mode)
            self.base.tjr_layers.eval()
            self.fjti_layers.train(mode)
        else:
            self.base.eval()
            self.fjti_layers.eval()
            self.base.tjr_layers.train(mode)
        return self

    def _run(self, module, *args, **kwargs):
        if (
            self.training
            and torch.is_grad_enabled()
            and self.activation_checkpointing
        ):
            return checkpoint(
                module, *args, use_reentrant=False, preserve_rng_state=True, **kwargs
            )
        return module(*args, **kwargs)

    def initial_prediction(self, p, v):
        state, memory, history = self._run(self.base.own, p, v, self.base.skeleton)
        own_velocity = self.base.decode(state)
        b, n = state.shape[:2]
        interaction = state
        if self.interaction_mode == 'motion' and n > 1:
            mask = ~torch.eye(n, device=state.device, dtype=torch.bool)
            gate = mask.to(state.dtype)[None].expand(b, -1, -1) * self.fixed_gate
            # 阻断几何分支向初步预测的反向传播。
            predicted_velocity = own_velocity.detach()
            predicted_position = p[..., -1:, :].detach() + predicted_velocity.cumsum(-2)
            raw = self.base.pair_geometry(predicted_position, predicted_velocity)
            scale = self.base.motion_scale[0]
            # 8 维几何归一化：位置/距离 asinh，速度/径向速度再除 s_v
            geometry = torch.cat(
                (
                    raw[..., :3].asinh(),
                    (raw[..., 3:6] / scale).asinh(),
                    raw[..., 6:7].asinh(),
                    (raw[..., 7:8] / scale).asinh(),
                ),
                dim=-1,
            )
            motion_history = relative_motion_history(p, v, scale)
            # 2 层 FJTI：Z0 作源侧不变量，query 逐层更新 -> Z1
            for layer in self.fjti_layers:
                interaction = interaction + self._run(
                    layer, interaction, state, memory, geometry, gate, motion_history
                )
        return state, interaction, memory, history, own_velocity

    def forward(self, position, velocity, return_aux=False):
        b, nj = position.shape[:2]
        if not bool(self.base.scale_ready):
            raise RuntimeError('先用训练集校准运动尺度，或恢复完整 checkpoint')
        n = nj // 15
        p = position.reshape(b, n, 15, 15, 3)
        v = velocity.reshape_as(p)
        # 第二阶段冻结 LFP 和 FJTI，保留最终解码到 TJR 的梯度。
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.phase == 'joint'):
            _, interaction, memory, history, own_velocity = self.initial_prediction(p, v)
            interaction_velocity = self.base.decode(interaction)
        if self.phase == 'refine':
            state = interaction
            predicted_velocity = interaction_velocity.detach()
            predicted_position = p[..., -1:, :].detach() + predicted_velocity.cumsum(-2)
            geometry = self.base.pair_geometry(predicted_position, predicted_velocity)
            # 抵消层内的人数归一化，使自身修正系数恒为 0.5。
            identity = torch.eye(n, device=state.device, dtype=state.dtype)
            self_gate = identity[None].expand(b, -1, -1) * max(1, n - 1) * 0.5
            for layer in self.base.tjr_layers:
                state = state + layer(state, interaction, memory, geometry, self_gate)
            final_velocity = self.base.decode(state)
        else:
            final_velocity = interaction_velocity
        final = torch.cat((history, final_velocity), dim=3).flatten(1, 2)
        if not return_aux:
            return final
        # 粗预测监督在第一阶段对应 Z0，在第二阶段对应冻结的 Z1。
        initial_velocity = own_velocity if self.phase == 'joint' else interaction_velocity
        aux = dict(coarse=torch.cat((history, initial_velocity), dim=3).flatten(1, 2))
        return final, aux
