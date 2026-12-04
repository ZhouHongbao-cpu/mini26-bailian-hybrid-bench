"""
src/aux_free_moe.py —— 纯 NumPy 白盒实现：Classic Aux-Loss MoE vs Aux-Loss-Free MoE
================================================================================
继承自 Mini26-LLM (src/moe.py)，以纯 NumPy + 精确解析反向传播梯度对比两代 MoE 负载均衡机制：
1. SwiGLUFFN        : 现代 LLM 标准门控前馈网络 Out = (SiLU(x W_g) * (x W_u)) W_d；
2. ClassicAuxLossMoE: 传统 Switch-Transformer 路线，通过辅助损失 L_aux = alpha * N * sum(f_i * P_i)
                      给 Router 注入惩罚梯度，强均衡时与主任务梯度激烈冲突导致表征偏移；
3. AuxLossFreeMoE   : DeepSeek-V3 / Qwen3-MoE / Mini26 同款，1 个常驻 Shared Expert + N 个
                      Routed Experts；Sigmoid 独立打分；选人看 raw_scores + expert_bias，
                      加权合并严格只用 raw_scores；步后执行无梯度 sign(target - load) 动态调偏。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class MoEConfig:
    d_model: int = 128
    moe_d_ff: int = 128
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    top_k_experts: int = 2
    bias_update_speed: float = 0.015


def silu(x: np.ndarray) -> np.ndarray:
    """SiLU / Swish 激活函数：x * sigmoid(x)。"""
    x_clip = np.clip(x, -60.0, 60.0)
    return x / (1.0 + np.exp(-x_clip))


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


class SwiGLUFFN:
    """现代 LLM 标准 SwiGLU 前馈网络（纯 NumPy 实现）。"""

    def __init__(self, d_model: int, d_ff: int, rng: np.random.Generator) -> None:
        scale_in = 1.0 / math.sqrt(d_model)
        scale_out = 1.0 / math.sqrt(d_ff)
        self.w_gate = rng.normal(0.0, scale_in, size=(d_model, d_ff)).astype(np.float32)
        self.w_up = rng.normal(0.0, scale_in, size=(d_model, d_ff)).astype(np.float32)
        self.w_down = rng.normal(0.0, scale_out, size=(d_ff, d_model)).astype(np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return (silu(x @ self.w_gate) * (x @ self.w_up)) @ self.w_down


def generate_skewed_tokens(
    n_tokens: int,
    d_model: int,
    seed: int = 2026,
) -> np.ndarray:
    """
    构造贴近真实预训练语料分布的偏态 Token 隐状态：
    70% 的高频语法/标点 Token 聚集在主语义锥体方向，其余 30% 分散在长尾专科方向，
    自然诱发未均衡 Router 的「热门专家塌缩 (Expert Collapse)」。
    """
    rng = np.random.default_rng(seed)
    dominant_dir = rng.normal(0.0, 1.0, size=(1, d_model)).astype(np.float32)
    dominant_dir /= np.linalg.norm(dominant_dir) + 1e-8

    n_dom = int(n_tokens * 0.72)
    n_tail = n_tokens - n_dom

    dom_tokens = (
        dominant_dir * 3.2 + rng.normal(0.0, 0.55, size=(n_dom, d_model)).astype(np.float32)
    )
    tail_tokens = rng.normal(0.0, 1.0, size=(n_tail, d_model)).astype(np.float32)
    x = np.concatenate([dom_tokens, tail_tokens], axis=0)
    rng.shuffle(x, axis=0)
    return x


def make_skewed_router_weight(
    d_model: int, n_experts: int, seed: int = 2026
) -> np.ndarray:
    """构造与主语义方向高度相关的初始路由器权重，真实复现训练初期路由向 0/1 号专家塌缩。"""
    rng = np.random.default_rng(seed)
    dominant_dir = rng.normal(0.0, 1.0, size=(d_model,)).astype(np.float32)
    dominant_dir /= np.linalg.norm(dominant_dir) + 1e-8

    w = rng.normal(0.0, 1.0 / math.sqrt(d_model), size=(d_model, n_experts)).astype(np.float32)
    # 0 号与 1 号专家初始对高频语义锥体亲和度过高，模拟早期马太效应塌缩
    w[:, 0] += 0.95 * dominant_dir
    w[:, 1] += 0.70 * dominant_dir
    w[:, 2] += 0.25 * dominant_dir
    w[:, -1] -= 0.45 * dominant_dir
    w[:, -2] -= 0.35 * dominant_dir
    return w


class ClassicAuxLossMoE:
    """
    经典 Aux-Loss MoE（Switch Transformer / Mixtral 路线）：
    使用 Softmax 路由 + 辅助均衡惩罚 L_aux = alpha * N * sum(f_i * P_i)。
    通过解析梯度同时施加「主语义对齐梯度」与「aux_loss 均衡梯度」来量化二者的梯度冲突。
    """

    def __init__(
        self,
        cfg: MoEConfig,
        aux_loss_coef: float = 0.8,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg
        self.n_routed = cfg.n_routed_experts
        self.top_k = cfg.top_k_experts
        self.aux_loss_coef = aux_loss_coef

        rng = np.random.default_rng(seed)
        self.shared_experts = [
            SwiGLUFFN(cfg.d_model, cfg.moe_d_ff, rng) for _ in range(cfg.n_shared_experts)
        ]
        self.routed_experts = [
            SwiGLUFFN(cfg.d_model, cfg.moe_d_ff, rng) for _ in range(self.n_routed)
        ]
        self.w_router = make_skewed_router_weight(cfg.d_model, self.n_routed, seed=seed)
        self.last_expert_load = np.zeros(self.n_routed, dtype=np.float32)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray | float]]:
        """x: [B, L, D] -> (out: [B, L, D], aux_info)"""
        B, L, D = x.shape
        x_flat = x.reshape(-1, D)
        T = x_flat.shape[0]

        shared_out = sum(exp.forward(x_flat) for exp in self.shared_experts)
        logits = x_flat @ self.w_router  # [T, N]
        probs = softmax(logits, axis=-1)  # [T, N]

        topk_idx = np.argpartition(-probs, kth=self.top_k - 1, axis=-1)[:, : self.top_k]
        row_ids = np.arange(T)[:, None]
        topk_raw = probs[row_ids, topk_idx]
        order = np.argsort(-topk_raw, axis=-1)
        topk_idx = topk_idx[row_ids, order]
        topk_weights = topk_raw[row_ids, order]
        topk_weights = topk_weights / (np.sum(topk_weights, axis=-1, keepdims=True) + 1e-6)

        counts = np.bincount(topk_idx.reshape(-1), minlength=self.n_routed).astype(np.float32)
        f_load = counts / max(1, T * self.top_k)  # [N] 实际分配比例
        p_mean = np.mean(probs, axis=0)  # [N] 平均路由概率
        aux_loss = float(self.aux_loss_coef * self.n_routed * np.sum(f_load * p_mean))
        self.last_expert_load = f_load

        routed_out = np.zeros_like(x_flat)
        for exp_id, expert in enumerate(self.routed_experts):
            t_pos, k_pos = np.where(topk_idx == exp_id)
            if t_pos.size == 0:
                continue
            y_exp = expert.forward(x_flat[t_pos])
            routed_out[t_pos] += y_exp * topk_weights[t_pos, k_pos][:, None]

        out = (shared_out + routed_out).reshape(B, L, D)
        return out, {
            "aux_loss": aux_loss,
            "expert_load": f_load.copy(),
            "probs": probs,
            "logits": logits,
        }

    def step_router_with_aux_loss(
        self,
        x_flat: np.ndarray,
        target_router_w: np.ndarray,
        lr: float = 0.08,
    ) -> Tuple[float, float, np.ndarray]:
        """
        执行 1 步同时受「主任务路由偏好梯度」与「aux_loss 梯度」驱动的路由器更新。
        返回: (aux_loss, router_semantic_drift, current_expert_load)
        """
        T = x_flat.shape[0]
        logits = x_flat @ self.w_router
        probs = softmax(logits, axis=-1)

        topk_idx = np.argpartition(-probs, kth=self.top_k - 1, axis=-1)[:, : self.top_k]
        counts = np.bincount(topk_idx.reshape(-1), minlength=self.n_routed).astype(np.float32)
        f_load = counts / max(1, T * self.top_k)
        p_mean = np.mean(probs, axis=0)
        aux_loss = float(self.aux_loss_coef * self.n_routed * np.sum(f_load * p_mean))
        self.last_expert_load = f_load

        # 精确解析梯度：d(L_aux) / d(logits) = (alpha * N / T) * p * (f - sum_j(p_j * f_j))
        dot_pf = np.sum(probs * f_load[None, :], axis=-1, keepdims=True)
        d_logits_aux = (self.aux_loss_coef * self.n_routed / T) * probs * (f_load[None, :] - dot_pf)
        grad_aux = x_flat.T @ d_logits_aux

        # 主任务期望路由器靠近理想语义投影 target_router_w（表征主目标梯度方向）
        grad_task = 0.05 * (self.w_router - target_router_w)

        self.w_router = self.w_router - lr * (grad_task + grad_aux)

        # 衡量 Router 权重相对初始语义偏好被 aux_loss 扭曲的相对偏移率
        drift = float(
            np.linalg.norm(self.w_router - target_router_w)
            / (np.linalg.norm(target_router_w) + 1e-8)
        )
        return aux_loss, drift, f_load.copy()


class AuxLossFreeMoE:
    """
    [2025-2026 免辅助损失 MoE (Aux-Loss-Free MoE)]
    严格遵循 DeepSeek-V3 / Mini26-LLM 工程铁律：
    1. 选专家看 `raw_scores + expert_bias`（仅用于 Top-K 离散选人）；
    2. 加权合并输出严格只用 `raw_scores`（零偏置污染前向语义！）；
    3. 每步结束通过无梯度 `expert_bias += gamma * sign(target_load - load)` 调节负载。
    """

    def __init__(self, cfg: MoEConfig, seed: int = 42) -> None:
        self.cfg = cfg
        self.n_routed = cfg.n_routed_experts
        self.top_k = cfg.top_k_experts
        self.bias_update_speed = cfg.bias_update_speed

        rng = np.random.default_rng(seed)
        self.shared_experts = [
            SwiGLUFFN(cfg.d_model, cfg.moe_d_ff, rng) for _ in range(cfg.n_shared_experts)
        ]
        self.routed_experts = [
            SwiGLUFFN(cfg.d_model, cfg.moe_d_ff, rng) for _ in range(self.n_routed)
        ]
        self.w_router = make_skewed_router_weight(cfg.d_model, self.n_routed, seed=seed)

        # 无梯度动态偏置与统计缓冲区
        self.expert_bias = np.zeros(self.n_routed, dtype=np.float32)
        self.last_expert_load = np.zeros(self.n_routed, dtype=np.float32)

    def forward(
        self,
        x: np.ndarray,
        buggy_mix_bias_in_weights: bool = False,
    ) -> np.ndarray:
        """
        输入 x: [B, L, D] -> 输出: [B, L, D]（零 aux_loss！）。
        当 buggy_mix_bias_in_weights=True 时复现 Pitfall 2：将 expert_bias 错混入加权融合。
        """
        B, L, D = x.shape
        x_flat = x.reshape(-1, D)
        T = x_flat.shape[0]

        # A. 共享专家常驻兜底
        shared_out = sum(exp.forward(x_flat) for exp in self.shared_experts)

        # B. Sigmoid 独立亲和度打分（各专家解耦不互斥）
        raw_scores = sigmoid(x_flat @ self.w_router)  # [T, N]

        # C. 选人看 raw_scores + expert_bias
        biased_scores = raw_scores + self.expert_bias[None, :]
        topk_idx = np.argpartition(-biased_scores, kth=self.top_k - 1, axis=-1)[:, : self.top_k]
        row_ids = np.arange(T)[:, None]
        order = np.argsort(-biased_scores[row_ids, topk_idx], axis=-1)
        topk_idx = topk_idx[row_ids, order]

        # D. 加权合并：正确分支严格只用原始 raw_scores；Buggy 分支错用 biased_scores
        score_source = biased_scores if buggy_mix_bias_in_weights else raw_scores
        topk_weights = score_source[row_ids, topk_idx]  # [T, K]
        denom = np.sum(topk_weights, axis=-1, keepdims=True)
        topk_weights = topk_weights / (denom + 1e-6)

        # E. 统计当前步各专科专家负载比例
        counts = np.bincount(topk_idx.reshape(-1), minlength=self.n_routed).astype(np.float32)
        self.last_expert_load = counts / max(1, T * self.top_k)

        # F. 稀疏分组前向与加权聚合
        routed_out = np.zeros_like(x_flat)
        for exp_id, expert in enumerate(self.routed_experts):
            t_pos, k_pos = np.where(topk_idx == exp_id)
            if t_pos.size == 0:
                continue
            y_exp = expert.forward(x_flat[t_pos])
            routed_out[t_pos] += y_exp * topk_weights[t_pos, k_pos][:, None]

        return (shared_out + routed_out).reshape(B, L, D)

    def update_expert_bias(self, gamma: float | None = None) -> np.ndarray:
        """
        [免辅助损失无梯度更新]：
        - 实际负载 > 1/N（过载）：load_error < 0 -> 调低 bias；
        - 实际负载 < 1/N（清闲）：load_error > 0 -> 调高 bias。
        """
        step = self.bias_update_speed if gamma is None else gamma
        target_load = 1.0 / self.n_routed
        load_error = target_load - self.last_expert_load
        # 极小死区防止在完美均衡点微抖
        direction = np.where(np.abs(load_error) < 1e-4, 0.0, np.sign(load_error))
        self.expert_bias = self.expert_bias + (step * direction).astype(np.float32)
        return self.expert_bias.copy()


def run_moe_convergence_experiment(
    n_steps: int = 80,
    n_tokens: int = 512,
    aux_loss_coef: float = 0.8,
    gamma: float = 0.015,
    seed: int = 2026,
) -> Dict[str, object]:
    """
    真实对比 Classic Aux-Loss MoE 与 Aux-Loss-Free MoE 在偏态分布下的 80 步收敛轨迹。
    全程真实执行矩阵前向与更新，返回完整逐 step 指标供绘图与落盘。
    """
    cfg = MoEConfig(bias_update_speed=gamma)
    x_tokens = generate_skewed_tokens(n_tokens=n_tokens, d_model=cfg.d_model, seed=seed)
    x_batch = x_tokens.reshape(1, n_tokens, cfg.d_model)

    classic = ClassicAuxLossMoE(cfg, aux_loss_coef=aux_loss_coef, seed=seed)
    aux_free = AuxLossFreeMoE(cfg, seed=seed)

    # 锁定初始理想语义路由器权重，用于量化 aux_loss 对路由器语义的扭曲幅度
    initial_router_w = classic.w_router.copy()
    # 基线输出：未经偏置干扰的初始前向语义
    ref_x = x_batch[:, :64, :]

    steps: List[int] = []
    classic_max_load: List[float] = []
    classic_std: List[float] = []
    classic_drift: List[float] = []
    aux_free_max_load: List[float] = []
    aux_free_std: List[float] = []
    aux_free_drift: List[float] = []

    final_load_snapshot = np.zeros(cfg.n_routed_experts, dtype=np.float32)

    for step in range(n_steps):
        # 1. Classic Aux-Loss MoE 路由更新（aux_loss 梯度直接修改 W_router）
        _, drift_c, load_c = classic.step_router_with_aux_loss(
            x_tokens, target_router_w=initial_router_w, lr=0.08
        )

        # 2. Aux-Loss-Free MoE 前向统计 + 步后无梯度更新 expert_bias（W_router 零 aux_loss 梯度干扰）
        _ = aux_free.forward(x_batch)
        load_af = aux_free.last_expert_load.copy()
        final_load_snapshot = load_af.copy()
        drift_af = float(
            np.linalg.norm(aux_free.w_router - initial_router_w)
            / (np.linalg.norm(initial_router_w) + 1e-8)
        )

        steps.append(step)
        classic_max_load.append(round(float(np.max(load_c)), 6))
        classic_std.append(round(float(np.std(load_c)), 6))
        classic_drift.append(round(drift_c, 6))

        aux_free_max_load.append(round(float(np.max(load_af)), 6))
        aux_free_std.append(round(float(np.std(load_af)), 6))
        aux_free_drift.append(round(drift_af, 6))

        aux_free.update_expert_bias()

    # 额外测算：同样收敛后的路由器前向输出相对初始语义投影的偏移比
    # 用相同专家组对同一批 ref_x 算输出偏移（不覆盖 512-token 全批量终态分布快照）
    classic_ref_out, _ = classic.forward(ref_x)
    classic_orig = ClassicAuxLossMoE(cfg, aux_loss_coef=aux_loss_coef, seed=seed)
    classic_orig_out, _ = classic_orig.forward(ref_x)
    classic_output_drift_ratio = float(
        np.linalg.norm(classic_ref_out - classic_orig_out)
        / (np.linalg.norm(classic_orig_out) + 1e-8)
    )

    # Aux-Loss-Free：检验错误混入 bias 到权重 vs 正确仅用 raw_scores 加权的输出畸变
    af_clean_out = aux_free.forward(ref_x, buggy_mix_bias_in_weights=False)
    af_buggy_out = aux_free.forward(ref_x, buggy_mix_bias_in_weights=True)
    buggy_bias_output_drift = float(
        np.linalg.norm(af_buggy_out - af_clean_out)
        / (np.linalg.norm(af_clean_out) + 1e-8)
    )

    ideal_load = 1.0 / cfg.n_routed_experts
    return {
        "n_routed_experts": cfg.n_routed_experts,
        "top_k": cfg.top_k_experts,
        "ideal_load": ideal_load,
        "n_steps": n_steps,
        "n_tokens": n_tokens,
        "gamma": gamma,
        "aux_loss_coef": aux_loss_coef,
        "steps": steps,
        "classic_aux_max_load": classic_max_load,
        "classic_aux_std_history": classic_std,
        "classic_router_drift_history": classic_drift,
        "aux_free_max_load": aux_free_max_load,
        "aux_free_std_history": aux_free_std,
        "aux_free_router_drift_history": aux_free_drift,
        "initial_imbalance_max_load": aux_free_max_load[0],
        "final_aux_free_max_load": aux_free_max_load[-1],
        "initial_std": aux_free_std[0],
        "final_aux_free_std": aux_free_std[-1],
        "std_reduction_pct": round(
            (1.0 - aux_free_std[-1] / max(1e-8, aux_free_std[0])) * 100.0, 2
        ),
        "classic_final_max_load": classic_max_load[-1],
        "classic_final_std": classic_std[-1],
        "classic_router_weight_drift_ratio": round(classic_drift[-1], 4),
        "aux_free_router_weight_drift_ratio": round(aux_free_drift[-1], 4),
        "classic_output_drift_ratio": round(classic_output_drift_ratio, 4),
        "buggy_bias_weight_mix_drift_ratio": round(buggy_bias_output_drift, 4),
        "final_expert_load_distribution": [round(float(v), 4) for v in final_load_snapshot],
    }
