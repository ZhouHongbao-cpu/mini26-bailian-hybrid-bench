"""
src/latent_mla.py —— 纯 NumPy 白盒实现：Standard MHA vs GQA vs Latent MLA
================================================================================
继承自 Mini26-LLM (src/attention.py) 的一线架构实现，去除 PyTorch/GPU 依赖，
仅使用纯 Python + NumPy 还原 2025-2026 旗舰模型核心显存优化算子：
1. StandardMHA          : 传统多头注意力，缓存全部 H_q 个头的 K/V，长文本显存爆炸；
2. GroupedQueryAttention: Qwen3/Llama3 路线，多组 Query 共享 H_kv 个 KV 头 + QK-Norm + 门控；
3. LatentMLA            : DeepSeek-V3/Kimi K2 路线，低秩压缩潜向量 c_kv + 解耦单头位置键 k_pe：
   - KV Cache 仅保存极小的 (c_kv: [B, L, kv_lora_rank], k_pe: [B, 1, L, d_rope])；
   - 支持「显式解压前向」与「矩阵吸收 (Weight Absorption) 无损前向」双路径；
   - 严格验证全量前向 vs 增量 KV Cache 逐步推理的数值等价性 (max_abs_diff < 1e-5)。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class MLAConfig:
    """对齐 Mini26-LLM Base 30M 架构比例的注意力基准配置。"""

    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 2
    d_head: int = 64
    kv_lora_rank: int = 128
    qk_nope_head_dim: int = 48
    qk_rope_head_dim: int = 16
    n_layers: int = 8
    max_seq_len: int = 4096
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    use_qk_norm: bool = True
    use_attn_gate: bool = True

    def __post_init__(self) -> None:
        if self.qk_nope_head_dim + self.qk_rope_head_dim != self.d_head:
            raise ValueError(
                f"qk_nope_head_dim({self.qk_nope_head_dim}) + "
                f"qk_rope_head_dim({self.qk_rope_head_dim}) 必须等于 d_head({self.d_head})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads 必须能被 n_kv_heads 整除")


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """均方根归一化：在 float64/float32 下稳定求倒数均方根，防止深层点积溢出。"""
    x_f32 = x.astype(np.float32, copy=False)
    variance = np.mean(x_f32 * x_f32, axis=-1, keepdims=True)
    normed = x_f32 / np.sqrt(variance + eps)
    return (normed * weight).astype(x.dtype, copy=False)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """数值稳定版 Sigmoid，避免极端负值触发 exp 溢出警告。"""
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """数值稳定版 Softmax（先减去最大值）。"""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def precompute_rope_cos_sin(
    dim: int, max_seq_len: int, theta: float = 10000.0
) -> Tuple[np.ndarray, np.ndarray]:
    """预计算旋转位置编码 (RoPE) 的 cos 和 sin 查找表，形状均为 [max_seq_len, dim]。"""
    if dim % 2 != 0:
        raise ValueError(f"RoPE 维度必须为偶数，当前为 {dim}")
    freqs = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    positions = np.arange(max_seq_len, dtype=np.float32)
    angles = np.outer(positions, freqs)  # [max_seq_len, dim // 2]
    emb = np.concatenate([angles, angles], axis=-1)  # [max_seq_len, dim]
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def rotate_half(x: np.ndarray) -> np.ndarray:
    """将最后一维拆为两半并旋转 90 度：[x1, x2] -> [-x2, x1]。"""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([-x2, x1], axis=-1)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """
    对张量 x: [B, H, L, D_rope] 施加 RoPE。
    cos, sin 切片形状为 [L, D_rope]，广播至 [1, 1, L, D_rope]。
    """
    cos_b = cos[None, None, :, :].astype(x.dtype, copy=False)
    sin_b = sin[None, None, :, :].astype(x.dtype, copy=False)
    return (x * cos_b) + (rotate_half(x) * sin_b)


def apply_rope_3d_buggy(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """
    [仅用于 Pitfall 1 反例复现] 对压缩潜向量 c_kv: [B, L, R] 强行施加 RoPE。
    数学缺陷：一旦先旋转再经过线性解压矩阵 W_uk，旋转矩阵 R_m 与 W_uk 不可交换，
    位置相对相位彻底破坏且无法进行矩阵吸收！
    """
    cos_b = cos[None, :, :].astype(x.dtype, copy=False)
    sin_b = sin[None, :, :].astype(x.dtype, copy=False)
    return (x * cos_b) + (rotate_half(x) * sin_b)


def build_causal_mask(q_len: int, kv_len: int) -> np.ndarray:
    """构造支持增量 KV Cache 与多词验证 (q_len > 1 且 kv_len >= q_len) 的因果掩码。"""
    q_idx = np.arange(kv_len - q_len, kv_len)[:, None]
    k_idx = np.arange(kv_len)[None, :]
    return k_idx > q_idx  # True 表示不可见的未来位置


def kv_cache_nbytes(
    past_kv: Tuple[np.ndarray, np.ndarray], n_layers: int = 1
) -> int:
    """精确统计单层或全模型 n_layers 层 KV Cache 的真实内存字节数 (nbytes)。"""
    single_layer_bytes = int(past_kv[0].nbytes + past_kv[1].nbytes)
    return single_layer_bytes * n_layers


def _init_weight(rng: np.random.Generator, in_dim: int, out_dim: int) -> np.ndarray:
    """Xavier/小方差正态初始化，保证多头点积数值尺度稳定。"""
    scale = 1.0 / math.sqrt(in_dim)
    return rng.normal(0.0, scale, size=(in_dim, out_dim)).astype(np.float32)


class StandardMHA:
    """经典 Multi-Head Attention：每个 Query 头独占独立的 K/V 缓存。"""

    def __init__(self, cfg: MLAConfig, seed: int = 42) -> None:
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        rng = np.random.default_rng(seed)

        qkv_dim = self.n_heads * self.d_head
        self.w_q = _init_weight(rng, cfg.d_model, qkv_dim)
        self.w_k = _init_weight(rng, cfg.d_model, qkv_dim)
        self.w_v = _init_weight(rng, cfg.d_model, qkv_dim)
        self.w_o = _init_weight(rng, qkv_dim, cfg.d_model)

    def forward(
        self,
        x: np.ndarray,
        cos: np.ndarray,
        sin: np.ndarray,
        past_kv: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        B, L, _ = x.shape
        q = (x @ self.w_q).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
        k = (x @ self.w_k).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
        v = (x @ self.w_v).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if past_kv is not None:
            k = np.concatenate([past_kv[0], k], axis=2)
            v = np.concatenate([past_kv[1], v], axis=2)
        present_kv = (k, v)  # [B, H_q, L_total, d_head] x 2

        L_total = k.shape[2]
        scores = np.matmul(q, np.swapaxes(k, -2, -1)) / math.sqrt(self.d_head)
        if L > 1:
            mask = build_causal_mask(L, L_total)
            scores = np.where(mask[None, None, :, :], -1e9, scores)

        probs = softmax(scores, axis=-1)
        attn_out = np.matmul(probs, v).transpose(0, 2, 1, 3).reshape(B, L, -1)
        return attn_out @ self.w_o, present_kv


class GroupedQueryAttention:
    """
    Grouped-Query Attention (Qwen3 / Mini26 GatedGQA 同款)：
    通过减少 KV 头数至 n_kv_heads 压缩缓存，叠加 QK-Norm 与 Sigmoid 输出门控。
    """

    def __init__(self, cfg: MLAConfig, seed: int = 42) -> None:
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.d_head = cfg.d_head
        self.use_qk_norm = cfg.use_qk_norm
        self.use_attn_gate = cfg.use_attn_gate

        rng = np.random.default_rng(seed)
        q_dim = self.n_heads * self.d_head
        kv_dim = self.n_kv_heads * self.d_head

        self.w_q = _init_weight(rng, cfg.d_model, q_dim)
        self.w_k = _init_weight(rng, cfg.d_model, kv_dim)
        self.w_v = _init_weight(rng, cfg.d_model, kv_dim)
        self.w_o = _init_weight(rng, q_dim, cfg.d_model)
        self.q_norm_w = np.ones(self.d_head, dtype=np.float32)
        self.k_norm_w = np.ones(self.d_head, dtype=np.float32)
        self.w_gate = _init_weight(rng, cfg.d_model, q_dim) if self.use_attn_gate else None

    def forward(
        self,
        x: np.ndarray,
        cos: np.ndarray,
        sin: np.ndarray,
        past_kv: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        B, L, _ = x.shape
        q = (x @ self.w_q).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
        k = (x @ self.w_k).reshape(B, L, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3)
        v = (x @ self.w_v).reshape(B, L, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3)

        if self.use_qk_norm:
            q = rms_norm(q, self.q_norm_w, self.cfg.rms_norm_eps)
            k = rms_norm(k, self.k_norm_w, self.cfg.rms_norm_eps)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if past_kv is not None:
            k = np.concatenate([past_kv[0], k], axis=2)
            v = np.concatenate([past_kv[1], v], axis=2)
        present_kv = (k, v)  # [B, H_kv, L_total, d_head] x 2

        # 按分组复制 KV 头对齐 Query 头数
        k_full = np.repeat(k, self.n_rep, axis=1)
        v_full = np.repeat(v, self.n_rep, axis=1)

        L_total = k_full.shape[2]
        scores = np.matmul(q, np.swapaxes(k_full, -2, -1)) / math.sqrt(self.d_head)
        if L > 1:
            mask = build_causal_mask(L, L_total)
            scores = np.where(mask[None, None, :, :], -1e9, scores)

        probs = softmax(scores, axis=-1)
        attn_out = np.matmul(probs, v_full).transpose(0, 2, 1, 3).reshape(B, L, -1)

        if self.use_attn_gate and self.w_gate is not None:
            attn_out = attn_out * sigmoid(x @ self.w_gate)

        return attn_out @ self.w_o, present_kv


class LatentMLA:
    """
    Multi-Head Latent Attention (DeepSeek-V3 / Mini26-LLM 同款)：
    - 压缩投影 w_dkv 将隐状态压成极窄低秩潜在向量 c_kv: [B, L, kv_lora_rank]；
    - 独立解耦投影 w_k_pe 生成所有头共享的单头位置键 k_pe: [B, 1, L, d_rope]；
    - KV Cache 只存 (c_kv, k_pe)，相比 MHA/GQA 显存大幅压缩；
    - 同时提供 `use_matrix_absorption=True` 路径：利用矩阵乘法结合律将 W_uk 吸收到 Query 侧，
      避免推理期显式解压巨型 K_nope 矩阵，证明解耦 RoPE 的核心数学价值！
    """

    def __init__(self, cfg: MLAConfig, seed: int = 42) -> None:
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.d_nope = cfg.qk_nope_head_dim
        self.d_rope = cfg.qk_rope_head_dim
        self.d_head = self.d_nope + self.d_rope
        self.kv_lora_rank = cfg.kv_lora_rank
        self.use_qk_norm = cfg.use_qk_norm
        self.use_attn_gate = cfg.use_attn_gate

        rng = np.random.default_rng(seed)

        # Query 投影（包含内容分量 q_nope 与位置分量 q_pe）
        self.w_q = _init_weight(rng, cfg.d_model, self.n_heads * self.d_head)
        self.q_norm_w = np.ones(self.d_head, dtype=np.float32)

        # Down-Projection：低秩压缩潜向量 c_kv + 单头解耦位置键 k_pe
        self.w_dkv = _init_weight(rng, cfg.d_model, self.kv_lora_rank)
        self.kv_norm_w = np.ones(self.kv_lora_rank, dtype=np.float32)
        self.w_k_pe = _init_weight(rng, cfg.d_model, self.d_rope)

        # Up-Projection：从潜空间解压多头内容键 k_nope 与多头值 v
        self.w_uk = _init_weight(rng, self.kv_lora_rank, self.n_heads * self.d_nope)
        self.w_uv = _init_weight(rng, self.kv_lora_rank, self.n_heads * self.d_head)
        # 预重排用于零拷贝矩阵吸收路径，避免推理期重复 reshape/transpose
        self._w_uk_h = np.ascontiguousarray(
            self.w_uk.reshape(self.kv_lora_rank, self.n_heads, self.d_nope).transpose(1, 2, 0)
        )  # [H, d_nope, R]
        self._w_uv_h = np.ascontiguousarray(
            self.w_uv.reshape(self.kv_lora_rank, self.n_heads, self.d_head).transpose(1, 0, 2)
        )  # [H, R, d_head]

        self.w_gate = (
            _init_weight(rng, cfg.d_model, self.n_heads * self.d_head)
            if self.use_attn_gate
            else None
        )
        self.w_o = _init_weight(rng, self.n_heads * self.d_head, cfg.d_model)

    def forward(
        self,
        x: np.ndarray,
        cos: np.ndarray,
        sin: np.ndarray,
        past_kv: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        use_matrix_absorption: bool = False,
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        前向推理：
        - past_kv: (c_kv: [B, L_past, kv_lora_rank], k_pe: [B, 1, L_past, d_rope])
        - use_matrix_absorption=False: 显式解压 k_nope 后算点积（教学直观路径）
        - use_matrix_absorption=True : 将 W_uk 吸收到 q_nope 侧，直接对压缩态 c_kv 算内容得分
          (q_nope @ W_uk_h^T) @ c_kv^T == q_nope @ (c_kv @ W_uk_h)^T，数学完全等价！
        """
        B, L, _ = x.shape

        # 1. Query 分支：拆分为内容部分 q_nope 与位置部分 q_pe（仅对 q_pe 施 RoPE）
        q = (x @ self.w_q).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
        if self.use_qk_norm:
            q = rms_norm(q, self.q_norm_w, self.cfg.rms_norm_eps)
        q_nope = q[..., : self.d_nope]  # [B, H, L, d_nope]
        q_pe = apply_rope(q[..., self.d_nope :], cos, sin)  # [B, H, L, d_rope]

        # 2. KV 低秩压缩分支 + 解耦 RoPE 单头位置键
        c_kv = rms_norm(x @ self.w_dkv, self.kv_norm_w, self.cfg.rms_norm_eps)  # [B, L, R]
        k_pe = (x @ self.w_k_pe).reshape(B, L, 1, self.d_rope).transpose(0, 2, 1, 3)  # [B, 1, L, d_rope]
        k_pe = apply_rope(k_pe, cos, sin)

        # 3. [省显存核心] KV Cache 仅追加极窄的 (c_kv, k_pe)
        if past_kv is not None:
            c_kv = np.concatenate([past_kv[0], c_kv], axis=1)  # [B, L_total, R]
            k_pe = np.concatenate([past_kv[1], k_pe], axis=2)  # [B, 1, L_total, d_rope]
        present_kv = (c_kv, k_pe)
        L_total = c_kv.shape[1]

        # 4. 计算注意力得分与输出（显式解压 vs 完整 K/V 矩阵吸收）
        if use_matrix_absorption:
            # 将 w_uk [H, d_nope, R] 直接吸收到 Query 侧，全程走原生 BLAS matmul 零 einsum 字符串开销
            q_absorbed = np.matmul(q_nope, self._w_uk_h)  # [B, H, L, R]
            c_kv_t = np.swapaxes(c_kv[:, None, :, :], -2, -1)  # [B, 1, R, L_total]
            content_scores = np.matmul(q_absorbed, c_kv_t)  # [B, H, L, L_total]
            rope_scores = np.matmul(q_pe, np.swapaxes(k_pe, -2, -1))  # [B, H, L, L_total]
            scores = (content_scores + rope_scores) / math.sqrt(self.d_head)

            if L > 1:
                mask = build_causal_mask(L, L_total)
                scores = np.where(mask[None, None, :, :], -1e9, scores)

            probs = softmax(scores, axis=-1)
            # 吸收 W_uv：先在低秩潜空间加权汇聚，再对极短的 L 映射回 d_head，免解压历史 V！
            ctx_latent = np.matmul(probs, c_kv[:, None, :, :])  # [B, H, L, R]
            attn_heads = np.matmul(ctx_latent, self._w_uv_h)  # [B, H, L, d_head]
            attn_out = attn_heads.transpose(0, 2, 1, 3).reshape(B, L, -1)
        else:
            q_full = np.concatenate([q_nope, q_pe], axis=-1)  # [B, H, L, d_head]
            k_nope = (c_kv @ self.w_uk).reshape(B, L_total, self.n_heads, self.d_nope).transpose(0, 2, 1, 3)
            k_pe_exp = np.broadcast_to(k_pe, (B, self.n_heads, L_total, self.d_rope))
            k_full = np.concatenate([k_nope, k_pe_exp], axis=-1)  # [B, H, L_total, d_head]
            scores = np.matmul(q_full, np.swapaxes(k_full, -2, -1)) / math.sqrt(self.d_head)

            if L > 1:
                mask = build_causal_mask(L, L_total)
                scores = np.where(mask[None, None, :, :], -1e9, scores)

            probs = softmax(scores, axis=-1)
            v_full = (c_kv @ self.w_uv).reshape(B, L_total, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
            attn_out = np.matmul(probs, v_full).transpose(0, 2, 1, 3).reshape(B, L, -1)

        if self.use_attn_gate and self.w_gate is not None:
            attn_out = attn_out * sigmoid(x @ self.w_gate)

        return attn_out @ self.w_o, present_kv

    def forward_buggy_coupled_rope(
        self,
        x: np.ndarray,
        cos_latent: np.ndarray,
        sin_latent: np.ndarray,
        cos_head: np.ndarray,
        sin_head: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        [Pitfall 1 复现函数] 错误做法：不解耦 k_pe，企图直接把 RoPE 施在压缩潜向量 c_kv 上，
        对比「正确在解压 K 上施 RoPE」与「错误在压缩态 c_kv 施 RoPE 再经 W_uk 解压」的注意力得分漂移。
        返回: (正确解压后施 RoPE 的完整注意力得分, 错误在压缩态施 RoPE 的注意力得分)
        """
        B, L, _ = x.shape
        q = (x @ self.w_q).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
        if self.use_qk_norm:
            q = rms_norm(q, self.q_norm_w, self.cfg.rms_norm_eps)
        q_rot = apply_rope(q, cos_head, sin_head)

        c_kv = rms_norm(x @ self.w_dkv, self.kv_norm_w, self.cfg.rms_norm_eps)  # [B, L, R]
        # 复用 w_uv 的完整 d_head 映射作为对照的整头 K 解压矩阵 W_k_up: [R, H * d_head]
        w_k_full = self.w_uv

        # 参照系 A：先从 c_kv 解压出多头 K，再对多头 K 施加标准 RoPE（数学期望值）
        k_decompressed = (c_kv @ w_k_full).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
        k_expected = apply_rope(k_decompressed, cos_head, sin_head)
        scores_expected = np.matmul(q_rot, np.swapaxes(k_expected, -2, -1)) / math.sqrt(self.d_head)

        # 错误路径 B：为了只缓存压缩态，直接对 c_kv 施 RoPE，之后再过线性投影 W_k_up
        c_kv_rotated = apply_rope_3d_buggy(c_kv, cos_latent, sin_latent)
        k_corrupted = (c_kv_rotated @ w_k_full).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
        scores_corrupted = np.matmul(q_rot, np.swapaxes(k_corrupted, -2, -1)) / math.sqrt(self.d_head)

        return scores_expected, scores_corrupted
