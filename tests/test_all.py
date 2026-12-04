"""
tests/test_all.py —— companion_repo 全量白盒单元测试（零重依赖，一键秒跑）
================================================================================
运行方式：python tests/test_all.py
覆盖：
  1. Latent MLA 显存精确压缩比、全量 vs 增量缓存等价性 (<1e-5)、显式解压 vs 矩阵吸收等价性 (<1e-5)
  2. Aux-Loss-Free MoE 无梯度动态偏置均衡收敛、零语义权重污染、与 Classic Aux-Loss 对比
  3. MTP 无损自推测解码 100% 逐词等价 (np.array_equal) 与 crop_kv_cache 回滚验证
  4. 阿里云百炼 Qwen3 兼容客户端：extra_body 严格校验、非流式思考 HTTP 400 保护、SSE 判空分流、
     429 指数退避恢复、端云三层路由成本下降与零硬编码密钥检查
"""

from __future__ import annotations

import os
import random
import re
import sys
import unittest
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.aux_free_moe import (
    AuxLossFreeMoE,
    MoEConfig,
    generate_skewed_tokens,
    run_moe_convergence_experiment,
)
from src.bailian_hybrid_router import (
    BailianDashScopeClient,
    BailianHybridRouter,
    BailianPricingConfig,
    ComplexityScorer,
    build_openai_sdk_kwargs,
    build_realistic_workload,
    create_offline_bailian_transport,
    parse_qwen3_sse_stream,
    validate_openai_sdk_kwargs,
)
from src.latent_mla import (
    GroupedQueryAttention,
    LatentMLA,
    MLAConfig,
    StandardMHA,
    kv_cache_nbytes,
    precompute_rope_cos_sin,
)
from src.mtp_speculative import (
    MTPSpeculativeDecoder,
    Mini26NumPyConfig,
    Mini26NumPyLM,
    StandardAutoregressiveDecoder,
    calibrate_mtp_head_distill,
)


class TestLatentMLA(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = MLAConfig(
            d_model=256,
            n_heads=8,
            n_kv_heads=2,
            d_head=32,
            kv_lora_rank=64,
            qk_nope_head_dim=24,
            qk_rope_head_dim=8,
            n_layers=4,
            max_seq_len=256,
        )
        self.rng = np.random.default_rng(123)

    def test_kv_cache_compression_ratio(self) -> None:
        mha = StandardMHA(self.cfg, seed=1)
        gqa = GroupedQueryAttention(self.cfg, seed=1)
        mla = LatentMLA(self.cfg, seed=1)
        L = 64
        x = self.rng.normal(0.0, 0.5, size=(1, L, self.cfg.d_model)).astype(np.float32)
        cos_f, sin_f = precompute_rope_cos_sin(self.cfg.d_head, L)
        cos_r, sin_r = precompute_rope_cos_sin(self.cfg.qk_rope_head_dim, L)

        _, kv_mha = mha.forward(x, cos_f, sin_f)
        _, kv_gqa = gqa.forward(x, cos_f, sin_f)
        _, kv_mla = mla.forward(x, cos_r, sin_r)

        b_mha = kv_cache_nbytes(kv_mha, n_layers=self.cfg.n_layers)
        b_gqa = kv_cache_nbytes(kv_gqa, n_layers=self.cfg.n_layers)
        b_mla = kv_cache_nbytes(kv_mla, n_layers=self.cfg.n_layers)

        # (64 + 8) / (2 * 8 * 32) = 72 / 512 -> 节省 85.9375%
        self.assertAlmostEqual(1.0 - b_mla / b_mha, 1.0 - 72.0 / 512.0, places=6)
        self.assertAlmostEqual(1.0 - b_mla / b_gqa, 1.0 - 72.0 / 128.0, places=6)

    def test_incremental_and_absorption_equivalence(self) -> None:
        mla = LatentMLA(self.cfg, seed=7)
        L = 48
        x = self.rng.normal(0.0, 0.5, size=(1, L, self.cfg.d_model)).astype(np.float32)
        cos_r, sin_r = precompute_rope_cos_sin(self.cfg.qk_rope_head_dim, L)

        y_full, _ = mla.forward(x, cos_r, sin_r, use_matrix_absorption=False)
        y_abs, _ = mla.forward(x, cos_r, sin_r, use_matrix_absorption=True)
        self.assertLess(float(np.max(np.abs(y_full - y_abs))), 1e-5)

        y_pre, past = mla.forward(x[:, :42, :], cos_r[:42], sin_r[:42])
        outs = [y_pre]
        for pos in range(42, L):
            y_step, past = mla.forward(
                x[:, pos : pos + 1, :], cos_r[pos : pos + 1], sin_r[pos : pos + 1], past_kv=past
            )
            outs.append(y_step)
        y_inc = np.concatenate(outs, axis=1)
        self.assertLess(float(np.max(np.abs(y_full - y_inc))), 1e-5)

    def test_buggy_coupled_rope_fails_phase_preservation(self) -> None:
        mla = LatentMLA(self.cfg, seed=7)
        L = 32
        x = self.rng.normal(0.0, 1.0, size=(1, L, self.cfg.d_model)).astype(np.float32)
        cos_lat, sin_lat = precompute_rope_cos_sin(self.cfg.kv_lora_rank, L)
        cos_h, sin_h = precompute_rope_cos_sin(self.cfg.d_head, L)
        s_exp, s_bad = mla.forward_buggy_coupled_rope(x, cos_lat, sin_lat, cos_h, sin_h)
        self.assertGreater(float(np.max(np.abs(s_exp - s_bad))), 1e-2)


class TestAuxLossFreeMoE(unittest.TestCase):
    def test_bias_convergence_and_zero_router_weight_drift(self) -> None:
        res = run_moe_convergence_experiment(
            n_steps=60, n_tokens=256, aux_loss_coef=0.8, gamma=0.015, seed=42
        )
        # Aux-Loss-Free 负载标准差显著下降，且路由器参数零 aux_loss 梯度污染
        self.assertLess(res["final_aux_free_std"], res["initial_std"] * 0.4)
        self.assertEqual(res["aux_free_router_weight_drift_ratio"], 0.0)
        self.assertGreater(res["classic_router_weight_drift_ratio"], 0.05)

    def test_buggy_bias_weight_mix_causes_output_drift(self) -> None:
        cfg = MoEConfig(d_model=64, moe_d_ff=64, n_routed_experts=8, top_k_experts=2)
        moe = AuxLossFreeMoE(cfg, seed=42)
        x = generate_skewed_tokens(128, cfg.d_model, seed=42).reshape(1, 128, cfg.d_model)
        for _ in range(30):
            _ = moe.forward(x)
            moe.update_expert_bias()
        y_clean = moe.forward(x[:, :32, :], buggy_mix_bias_in_weights=False)
        y_buggy = moe.forward(x[:, :32, :], buggy_mix_bias_in_weights=True)
        rel_err = float(np.linalg.norm(y_buggy - y_clean) / (np.linalg.norm(y_clean) + 1e-8))
        self.assertGreater(rel_err, 0.01)


class TestMTPSpeculative(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = Mini26NumPyConfig(
            vocab_size=64,
            max_seq_len=96,
            d_model=96,
            n_layers=3,
            n_heads=4,
            d_head=24,
            kv_lora_rank=24,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            d_ff=192,
        )
        self.model = Mini26NumPyLM(self.cfg, seed=99)
        calibrate_mtp_head_distill(
            self.model, [[1, 4, 8, 12, 16]], max_new_tokens=20, train_steps=20, lr=0.2
        )

    def test_lossless_exact_match_across_prompts(self) -> None:
        std_dec = StandardAutoregressiveDecoder(self.model)
        mtp_dec = MTPSpeculativeDecoder(self.model)
        for prompt in [[1, 4, 8, 12, 16], [1, 5, 9, 13, 19], [1, 7, 15, 22, 31]]:
            r_std = std_dec.generate(prompt, max_new_tokens=24)
            r_mtp = mtp_dec.generate(prompt, max_new_tokens=24, buggy_skip_kv_rollback=False)
            self.assertTrue(
                np.array_equal(r_std["token_ids"], r_mtp["token_ids"]),
                "MTP 自推测解码输出必须与标准自回归 100% 逐词一致",
            )

    def test_missing_kv_crop_causes_drift(self) -> None:
        std_dec = StandardAutoregressiveDecoder(self.model)
        mtp_dec = MTPSpeculativeDecoder(self.model)
        prompt = [1, 7, 15, 22, 31]
        r_std = std_dec.generate(prompt, max_new_tokens=28)
        r_bug = mtp_dec.generate(prompt, max_new_tokens=28, buggy_skip_kv_rollback=True)
        self.assertGreater(r_bug["rollback_count"], 0)
        self.assertFalse(np.array_equal(r_std["token_ids"], r_bug["token_ids"]))


class TestBailianHybridRouter(unittest.TestCase):
    def test_sdk_extra_body_validation_and_http400_guard(self) -> None:
        bad_kw = build_openai_sdk_kwargs(
            model="qwen3-32b",
            system_prompt="sys",
            user_query="q",
            enable_thinking=True,
            buggy_top_level_thinking=True,
        )
        with self.assertRaises(TypeError):
            validate_openai_sdk_kwargs(bad_kw)

        good_kw = build_openai_sdk_kwargs(
            model="qwen3-32b",
            system_prompt="sys",
            user_query="q",
            enable_thinking=True,
            buggy_top_level_thinking=False,
        )
        validate_openai_sdk_kwargs(good_kw)
        self.assertTrue(good_kw["extra_body"]["enable_thinking"])

        # 非流式开思考应触发服务端 HTTP 400
        transport = create_offline_bailian_transport(BailianPricingConfig(), rate_limit_prob=0.0)
        client = BailianDashScopeClient(model="qwen3-32b", transport=transport)
        with self.assertRaises(httpx.HTTPStatusError) as ctx:
            client.call_chat_completion(
                "sys", "q", enable_thinking=True, stream=False, enforce_stream_for_thinking=False
            )
        self.assertEqual(ctx.exception.response.status_code, 400)

    def test_sse_none_guard_and_429_retry_recovery(self) -> None:
        sse = [
            'data: {"choices":[{"delta":{"reasoning_content":"step1","content":null}}]}',
            'data: {"choices":[{"delta":{"reasoning_content":null,"content":"ans"}}]}',
            "data: [DONE]",
        ]
        with self.assertRaises(TypeError):
            parse_qwen3_sse_stream(sse, buggy_no_none_guard=True)

        parsed = parse_qwen3_sse_stream(sse, buggy_no_none_guard=False)
        self.assertEqual(parsed["reasoning_content"], "step1")
        self.assertEqual(parsed["content"], "ans")

        # 注入 30% 429 限流，带退避重试应全部恢复成功
        transport = create_offline_bailian_transport(
            BailianPricingConfig(), rate_limit_prob=0.30, seed=7
        )
        client = BailianDashScopeClient(
            model="qwen3-32b", transport=transport, max_retries=6, base_backoff_s=0.001
        )
        for i in range(20):
            res = client.call_chat_completion(
                "sys", f"query {i}", enable_thinking=True, stream=True, rng=random.Random(i)
            )
            self.assertEqual(res["status_code"], 200)

    def test_hybrid_router_reduces_cost_and_latency(self) -> None:
        scorer = ComplexityScorer()
        self.assertEqual(
            scorer.score_and_route("把字段 user_id 转驼峰并格式化").tier, "local_mini26"
        )
        self.assertEqual(
            scorer.score_and_route("请总结这段代码并列出三条建议").tier, "cloud_qwen3_fast"
        )
        self.assertEqual(
            scorer.score_and_route("请推导 MLA 矩阵吸收数学等价并排查 RoPE 相位破坏根因").tier,
            "cloud_qwen3_think",
        )

        router = BailianHybridRouter()
        wl = build_realistic_workload(n_requests=60, seed=2026)
        r_base = router.run_strategy_benchmark(wl, "cloud_think_nocache", seed=2026)
        r_hyb = router.run_strategy_benchmark(wl, "hybrid_routed_cached", seed=2026)
        self.assertLess(r_hyb["total_cost_cny"], r_base["total_cost_cny"] * 0.5)
        self.assertLess(r_hyb["avg_latency_ms"], r_base["avg_latency_ms"] * 0.6)

    def test_no_hardcoded_api_key_in_repo(self) -> None:
        """安全红线自检：确保源码目录无任何硬编码 sk- 格式密钥。"""
        pattern = re.compile(r"sk-[A-Za-z0-9]{16,}")
        for py_file in (REPO_ROOT / "src").glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            self.assertIsNone(
                pattern.search(content), f"检测到疑似硬编码 API Key 于 {py_file.name}"
            )
        # 确认 live_mode=True 且未配置环境变量时会抛出清晰 EnvironmentError
        old_val = os.environ.pop("DASHSCOPE_API_KEY", None)
        try:
            with self.assertRaises(EnvironmentError):
                BailianDashScopeClient(live_mode=True)
        finally:
            if old_val is not None:
                os.environ["DASHSCOPE_API_KEY"] = old_val


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    unittest.main(verbosity=2)
