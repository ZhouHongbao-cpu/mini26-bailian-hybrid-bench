"""
src/mtp_speculative.py —— 纯 NumPy 白盒实现：标准自回归 vs MTP 无损自推测解码
================================================================================
继承自 Mini26-LLM (src/model.py & src/inference.py)，在零 PyTorch 环境下完整构建：
1. Mini26NumPyLM                : 含 Embedding + 多层 (LatentMLA + SwiGLU) + RMSNorm + LM Head + MTPModule；
2. StandardAutoregressiveDecoder: 经典 Prefill + Decode 逐词增量 KV Cache 生成；
3. MTPSpeculativeDecoder        : 利用主干自带的轻量 MTP 头顺手起草第 t+2 个词，
                                  再将 [last_token, draft_token] 打包送入主干一次前向同时验证 2 词：
                                  - 命中：1 次主干前向产出 2 个确认词；
                                  - 拒收：调用 crop_kv_cache() 精准截断回滚 1 步脏 KV Cache，保底产出 1 词！
                                  - 数学铁律：严格保证 np.array_equal(std_ids, mtp_ids) == True (100% 无损)！
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .aux_free_moe import SwiGLUFFN
from .latent_mla import (
    LatentMLA,
    MLAConfig,
    precompute_rope_cos_sin,
    rms_norm,
    softmax,
)


@dataclass
class Mini26NumPyConfig:
    """面向 CPU 纯 NumPy 实时压测的紧凑白盒 Transformer 配置。"""

    vocab_size: int = 128
    max_seq_len: int = 256
    d_model: int = 192
    n_layers: int = 6
    n_heads: int = 6
    d_head: int = 32
    kv_lora_rank: int = 48
    qk_nope_head_dim: int = 24
    qk_rope_head_dim: int = 8
    d_ff: int = 512
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    eos_token_id: int = 2

    def to_mla_config(self) -> MLAConfig:
        return MLAConfig(
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_kv_heads=2,
            d_head=self.d_head,
            kv_lora_rank=self.kv_lora_rank,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            n_layers=self.n_layers,
            max_seq_len=self.max_seq_len,
            rope_theta=self.rope_theta,
            rms_norm_eps=self.rms_norm_eps,
            use_qk_norm=True,
            use_attn_gate=True,
        )


class Mini26NumPyBlock:
    """单层 Pre-RMSNorm Transformer 块（LatentMLA + SwiGLUFFN）。"""

    def __init__(self, cfg: Mini26NumPyConfig, layer_seed: int) -> None:
        self.eps = cfg.rms_norm_eps
        self.attn_norm_w = np.ones(cfg.d_model, dtype=np.float32)
        self.ffn_norm_w = np.ones(cfg.d_model, dtype=np.float32)
        self.attn = LatentMLA(cfg.to_mla_config(), seed=layer_seed)
        rng = np.random.default_rng(layer_seed + 1000)
        self.ffn = SwiGLUFFN(cfg.d_model, cfg.d_ff, rng)

    def forward(
        self,
        x: np.ndarray,
        cos: np.ndarray,
        sin: np.ndarray,
        past_kv: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        # 推理期开启 MLA 矩阵吸收路径，免除重复解压历史 K/V 的额外算力
        attn_out, present_kv = self.attn.forward(
            rms_norm(x, self.attn_norm_w, self.eps),
            cos=cos,
            sin=sin,
            past_kv=past_kv,
            use_matrix_absorption=True,
        )
        x = x + attn_out
        x = x + self.ffn.forward(rms_norm(x, self.ffn_norm_w, self.eps))
        return x, present_kv


class MTPModuleNumPy:
    """
    [2025-2026 Multi-Token Prediction 多词预测轻量融合头]
    已知主干隐状态 h_t 与下一词嵌入 emb(x_{t+1})，融合投影后直接预测第 t+2 个词，
    全程无需维护第二套 KV Cache，计算量仅相当于单层线性融合 + 共享分类头。
    """

    def __init__(self, cfg: Mini26NumPyConfig, seed: int = 777) -> None:
        self.eps = cfg.rms_norm_eps
        self.d_model = cfg.d_model
        rng = np.random.default_rng(seed)
        self.h_norm_w = np.ones(cfg.d_model, dtype=np.float32)
        self.emb_norm_w = np.ones(cfg.d_model, dtype=np.float32)
        # 融合投影矩阵 [2*D, D]：将 [RMSNorm(h_t), RMSNorm(emb(x_{t+1}))] 压回 D 维
        scale = 1.0 / math.sqrt(cfg.d_model * 2)
        self.w_proj = rng.normal(0.0, scale, size=(cfg.d_model * 2, cfg.d_model)).astype(np.float32)
        self.b_proj = np.zeros(cfg.d_model, dtype=np.float32)

    def fuse_features(self, h_trunk: np.ndarray, next_token_emb: np.ndarray) -> np.ndarray:
        """构造归一化拼接特征 [..., 2*D]。"""
        h_n = rms_norm(h_trunk, self.h_norm_w, self.eps)
        e_n = rms_norm(next_token_emb, self.emb_norm_w, self.eps)
        return np.concatenate([h_n, e_n], axis=-1)

    def forward(self, h_trunk: np.ndarray, next_token_emb: np.ndarray) -> np.ndarray:
        """输入 h_trunk: [B, S, D], next_token_emb: [B, S, D] -> 输出 h_mtp: [B, S, D]。"""
        fused = self.fuse_features(h_trunk, next_token_emb)
        return fused @ self.w_proj + self.b_proj


class Mini26NumPyLM:
    """完整可运行的纯 NumPy Mini26 语言模型（带 MLA KV Cache 与 MTP 自推测起草头）。"""

    def __init__(self, cfg: Mini26NumPyConfig, seed: int = 2026) -> None:
        self.cfg = cfg
        rng = np.random.default_rng(seed)

        self.embed_tokens = rng.normal(
            0.0, 0.35, size=(cfg.vocab_size, cfg.d_model)
        ).astype(np.float32)
        self.layers = [
            Mini26NumPyBlock(cfg, layer_seed=seed + i * 17) for i in range(cfg.n_layers)
        ]
        self.final_norm_w = np.ones(cfg.d_model, dtype=np.float32)
        # 独立分类输出头（避免未训练权重绑定引发单词自循环复读，真实反映上下文注意力依赖）
        self.lm_head_w = rng.normal(
            0.0, 1.0 / math.sqrt(cfg.d_model), size=(cfg.d_model, cfg.vocab_size)
        ).astype(np.float32)

        # 挂载轻量 MTP 预测头
        self.mtp = MTPModuleNumPy(cfg, seed=seed + 999)

        # 预计算解耦 RoPE 旋转查找表（仅针对 qk_rope_head_dim）
        self.rope_cos, self.rope_sin = precompute_rope_cos_sin(
            cfg.qk_rope_head_dim, cfg.max_seq_len * 2, cfg.rope_theta
        )

    def forward(
        self,
        input_ids: np.ndarray,
        past_kvs: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        use_cache: bool = True,
    ) -> Dict[str, object]:
        """
        前向传播：
        - input_ids: [B, L] int64
        - past_kvs : 每层 (c_kv: [B, L_past, R], k_pe: [B, 1, L_past, d_rope])
        """
        _, L = input_ids.shape
        past_len = int(past_kvs[0][0].shape[1]) if past_kvs else 0

        cos = self.rope_cos[past_len : past_len + L]
        sin = self.rope_sin[past_len : past_len + L]

        h = self.embed_tokens[input_ids]  # [B, L, D]
        present_kvs: List[Tuple[np.ndarray, np.ndarray]] = []

        for idx, block in enumerate(self.layers):
            layer_past = past_kvs[idx] if past_kvs is not None else None
            h, layer_present = block.forward(h, cos=cos, sin=sin, past_kv=layer_past)
            if use_cache:
                present_kvs.append(layer_present)

        h_normed = rms_norm(h, self.final_norm_w, self.cfg.rms_norm_eps)
        logits = h_normed @ self.lm_head_w  # [B, L, V]

        return {
            "logits": logits,
            "hidden_states": h,
            "past_kvs": present_kvs if use_cache else None,
        }

    def predict_mtp_draft(self, last_hidden: np.ndarray, next_token_id: int) -> np.ndarray:
        """
        [推理期自推测起草]
        输入主干末端隐状态 last_hidden: [1, 1, D] 与刚确认词 next_token_id，
        一步预测草稿词分布 logits: [1, 1, V]。
        """
        next_emb = self.embed_tokens[np.array([[next_token_id]], dtype=np.int64)]
        h_mtp = self.mtp.forward(last_hidden, next_emb)
        return h_mtp @ self.lm_head_w

    @staticmethod
    def crop_kv_cache(
        past_kvs: List[Tuple[np.ndarray, np.ndarray]],
        keep_len: int,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        [MTP 拒收安全回滚核心函数]
        当草稿词被主干拒绝时，必须将每层的 MLA 潜缓存精确截断回 keep_len：
        - c_kv: [B, L_total, kv_lora_rank] -> [:, :keep_len, :]
        - k_pe: [B, 1, L_total, d_rope]    -> [:, :, :keep_len, :]
        漏掉这一步会导致脏缓存污染注意力 + 后续 RoPE 位置错位（Pitfall 3）！
        """
        return [
            (c_kv[:, :keep_len, :], k_pe[:, :, :keep_len, :])
            for (c_kv, k_pe) in past_kvs
        ]


def calibrate_mtp_head_distill(
    model: Mini26NumPyLM,
    calib_prompts: List[List[int]],
    max_new_tokens: int = 40,
    train_steps: int = 45,
    lr: float = 0.25,
) -> Dict[str, float]:
    """
    [真实纯 NumPy MTP 头蒸馏训练]
    模拟预训练/后训练阶段的 MTP 联合对齐：
    1. 用冻结的 6 层主干网络在若干校准 Prompt 上真实跑自回归，采集 (h_t, emb(x_{t+1})) -> x_{t+2} 样本；
    2. 在纯 NumPy 中用真实交叉熵损失 + 解析反向传播梯度优化 MTPModule 的投影权重 w_proj / b_proj；
    3. 严禁修改任何主干参数，保证后续对比的标准解码基线完全恒定。
    """
    fused_list: List[np.ndarray] = []
    target_list: List[int] = []

    for prompt in calib_prompts:
        inp = np.array([prompt], dtype=np.int64)
        out = model.forward(inp, use_cache=True)
        past_kvs = out["past_kvs"]
        last_hidden = out["hidden_states"][:, -1:, :]
        tok = int(np.argmax(out["logits"][0, -1]))

        for _ in range(max_new_tokens - 1):
            next_out = model.forward(
                np.array([[tok]], dtype=np.int64), past_kvs=past_kvs, use_cache=True
            )
            past_kvs = next_out["past_kvs"]
            next_tok = int(np.argmax(next_out["logits"][0, -1]))

            # 采集样本：(h_t, emb(x_{t+1})) -> target x_{t+2}
            tok_emb = model.embed_tokens[np.array([[tok]], dtype=np.int64)]
            feat = model.mtp.fuse_features(last_hidden, tok_emb).reshape(-1)
            fused_list.append(feat)
            target_list.append(next_tok)

            last_hidden = next_out["hidden_states"][:, -1:, :]
            tok = next_tok

    X = np.stack(fused_list, axis=0)  # [N, 2*D]
    y = np.array(target_list, dtype=np.int64)  # [N]
    N = X.shape[0]
    W_lm = model.lm_head_w  # [D, V]

    initial_loss = 0.0
    final_loss = 0.0

    for step in range(train_steps):
        h_mtp = X @ model.mtp.w_proj + model.mtp.b_proj  # [N, D]
        logits = h_mtp @ W_lm  # [N, V]
        probs = softmax(logits, axis=-1)
        loss = float(-np.mean(np.log(probs[np.arange(N), y] + 1e-9)))
        if step == 0:
            initial_loss = loss
        final_loss = loss

        # 精确交叉熵解析梯度
        d_logits = probs.copy()
        d_logits[np.arange(N), y] -= 1.0
        d_logits /= N

        d_h = d_logits @ W_lm.T  # [N, D]
        grad_w = X.T @ d_h + 1e-4 * model.mtp.w_proj
        grad_b = np.sum(d_h, axis=0)

        model.mtp.w_proj -= (lr * grad_w).astype(np.float32)
        model.mtp.b_proj -= (lr * grad_b).astype(np.float32)

    # 验证校准集准确率
    preds = np.argmax((X @ model.mtp.w_proj + model.mtp.b_proj) @ W_lm, axis=-1)
    calib_acc = float(np.mean(preds == y))
    return {
        "calib_samples": float(N),
        "initial_ce_loss": round(initial_loss, 4),
        "final_ce_loss": round(final_loss, 4),
        "calib_top1_acc": round(calib_acc, 4),
    }


class StandardAutoregressiveDecoder:
    """标准逐 Token 增量 KV Cache 贪婪解码器（作为 100% 黄金参照基准）。"""

    def __init__(self, model: Mini26NumPyLM) -> None:
        self.model = model

    def generate(
        self, prompt_ids: List[int], max_new_tokens: int = 48
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        inp = np.array([prompt_ids], dtype=np.int64)

        out = self.model.forward(inp, use_cache=True)
        past_kvs = out["past_kvs"]
        next_tok = int(np.argmax(out["logits"][0, -1]))
        generated: List[int] = [next_tok]
        trunk_forwards = 1

        while len(generated) < max_new_tokens:
            step_inp = np.array([[next_tok]], dtype=np.int64)
            out = self.model.forward(step_inp, past_kvs=past_kvs, use_cache=True)
            past_kvs = out["past_kvs"]
            trunk_forwards += 1
            next_tok = int(np.argmax(out["logits"][0, -1]))
            generated.append(next_tok)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "token_ids": np.array(generated, dtype=np.int64),
            "trunk_forwards": trunk_forwards,
            "elapsed_ms": elapsed_ms,
            "tokens_per_step": len(generated) / max(1, trunk_forwards),
        }


class MTPSpeculativeDecoder:
    """
    [2025-2026 核心无损推理引擎：MTP 自推测贪婪解码]
    - 正常模式 (buggy_skip_kv_rollback=False)：严格 100% 逐 Token 等价于标准解码；
    - 故障复现模式 (buggy_skip_kv_rollback=True)：故意跳过拒收分支的 crop_kv_cache()，
      用于 Pitfall 3 精准复现脏缓存与 RoPE 错位导致的输出漂移！
    """

    def __init__(self, model: Mini26NumPyLM) -> None:
        self.model = model

    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 48,
        buggy_skip_kv_rollback: bool = False,
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        inp = np.array([prompt_ids], dtype=np.int64)

        # 1. Prefill 阶段
        out = self.model.forward(inp, use_cache=True)
        past_kvs = out["past_kvs"]
        cur_cache_len = len(prompt_ids)

        last_token = int(np.argmax(out["logits"][0, -1]))
        last_hidden = out["hidden_states"][:, -1:, :]

        generated: List[int] = [last_token]
        trunk_forwards = 1
        draft_total = 0
        draft_accepted = 0
        rollback_count = 0

        # 2. MTP 起草 + 主干单步双词验证循环
        while len(generated) < max_new_tokens:
            # Step A: MTP 轻量头顺手猜测草稿词
            draft_logits = self.model.predict_mtp_draft(last_hidden, last_token)
            draft_token = int(np.argmax(draft_logits[0, -1]))
            draft_total += 1

            # Step B: 将 [last_token, draft_token] 拼成 [1, 2] 一次性交给主干并行验证
            verify_pair = np.array([[last_token, draft_token]], dtype=np.int64)
            v_out = self.model.forward(verify_pair, past_kvs=past_kvs, use_cache=True)
            trunk_forwards += 1

            # 位置 0 的输出对应 last_token 真正的下一词 true_t1
            true_t1 = int(np.argmax(v_out["logits"][0, 0]))

            if true_t1 == draft_token:
                # [命中分支] 草稿正确！接受 draft_token，再白嫖位置 1 算出的 true_t2
                draft_accepted += 1
                generated.append(draft_token)
                if len(generated) >= max_new_tokens:
                    break

                true_t2 = int(np.argmax(v_out["logits"][0, 1]))
                generated.append(true_t2)

                past_kvs = v_out["past_kvs"]
                cur_cache_len += 2
                last_token = true_t2
                last_hidden = v_out["hidden_states"][:, 1:2, :]
            else:
                # [拒收分支] 丢弃草稿词，保底接受 true_t1，并必须精确裁剪回滚 1 步脏 KV Cache！
                rollback_count += 1
                generated.append(true_t1)
                if buggy_skip_kv_rollback:
                    # [Pitfall 3 幽灵 Bug] 忘记裁剪，草稿词的脏 KV 永久滞留在缓存中！
                    past_kvs = v_out["past_kvs"]
                    cur_cache_len += 2
                else:
                    past_kvs = self.model.crop_kv_cache(
                        v_out["past_kvs"], keep_len=cur_cache_len + 1
                    )
                    cur_cache_len += 1
                last_token = true_t1
                last_hidden = v_out["hidden_states"][:, 0:1, :]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        decode_steps = max(1, trunk_forwards - 1)
        decode_tokens = max(0, len(generated) - 1)
        return {
            "token_ids": np.array(generated, dtype=np.int64),
            "trunk_forwards": trunk_forwards,
            "draft_total": draft_total,
            "draft_accepted": draft_accepted,
            "rollback_count": rollback_count,
            "accept_rate": draft_accepted / max(1, draft_total),
            "avg_tokens_per_step_tau": decode_tokens / decode_steps if decode_tokens > 0 else 1.0,
            "elapsed_ms": elapsed_ms,
        }
