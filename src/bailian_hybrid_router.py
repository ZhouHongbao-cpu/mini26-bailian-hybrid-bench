"""
src/bailian_hybrid_router.py —— 阿里云百炼 (Model Studio / DashScope) 端云混合路由器
================================================================================
对接阿里云百炼 OpenAI 兼容端点：
    https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions

核心能力：
1. 严格从环境变量 `DASHSCOPE_API_KEY` 读取鉴权凭据，代码与日志零硬编码密钥；
2. 原生支持 Qwen3 快/慢双模切换 (`extra_body={"enable_thinking": True/False, "clear_thinking": True}`)
   与上下文前缀缓存标记 (`cache_control: {"type": "ephemeral"}`)；
3. 流式 SSE 安全解析器：防御式判空拆分 `reasoning_content` 与 `content`，杜绝 `NoneType` 拼接崩溃；
4. 生产级 HTTP 429 / 503 指数退避 + 随机 Jitter 自动重试；
5. 本地轻量复杂度门控路由器 (`ComplexityScorer` + `BailianHybridRouter`)：
   - Tier 0 (简单格式化/模板提取) -> 本地轻量引擎 (Mini26 白盒端侧，零云端 API 费用)
   - Tier 1 (常规问答/代码摘要)   -> 阿里云百炼 Qwen3 快思考 (`enable_thinking=False`) + Context Caching
   - Tier 2 (复杂推演/排错/证明)  -> 阿里云百炼 Qwen3 慢思考 (`enable_thinking=True`) + Context Caching
6. 双运行模式：
   - 离线透明基准模式（默认，基于 `httpx.MockTransport` 完整走通真实 HTTP 协议栈与路由逻辑，
     费率与云端模拟延迟口径 100% 透明注明）；
   - Live API 模式（当设置环境变量 `DASHSCOPE_API_KEY` 且显式传入 `live_mode=True` 时直连阿里云百炼）。
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
import zlib
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

import httpx

DASHSCOPE_COMPAT_URL = (
    "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
)

# 标准 OpenAI Python SDK chat.completions.create() 合法顶层参数子集（用于复现 Pitfall 4 参数位校验）
OPENAI_SDK_ALLOWED_TOP_LEVEL_KEYS = {
    "model",
    "messages",
    "stream",
    "temperature",
    "top_p",
    "max_tokens",
    "extra_body",
    "extra_headers",
    "timeout",
}


@dataclass(frozen=True)
class BailianPricingConfig:
    """
    阿里云百炼 Qwen3 阶梯公开参考单价模型（单位：人民币 元 / 百万 Token，RMB / 1M tokens）。
    声明：本配置用于离线端云路由架构的透明可复现成本核算，具体实时账单请以阿里云百炼控制台为准。
    """

    # 慢思考模式（例如 qwen-plus / qwen3 旗舰档开启 enable_thinking=True 参考口径）
    think_input_uncached_per_1m: float = 0.80
    think_input_cached_per_1m: float = 0.16  # 命中 Context Caching 按 20% 计费（省 80%）
    think_output_per_1m: float = 4.00  # 思考过程 reasoning_tokens + 最终回答均计入输出

    # 快思考模式（enable_thinking=False 参考口径）
    fast_input_uncached_per_1m: float = 0.80
    fast_input_cached_per_1m: float = 0.16
    fast_output_per_1m: float = 2.00

    # 端侧本地 Mini26 轻量推理边际 API 费用
    local_edge_per_1m: float = 0.0

    # 模拟的固定长 System Prompt Token 长度（如研发规范 + 工具定义 + 项目背景）
    system_prompt_tokens: int = 2400

    def compute_request_cost_cny(
        self,
        tier: str,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
    ) -> float:
        """精确核算单次请求的云端 API 费用（元）。"""
        if tier == "local_mini26":
            return 0.0
        uncached_tokens = max(0, prompt_tokens - cached_tokens)
        if tier == "cloud_qwen3_think":
            in_cost = (
                uncached_tokens * self.think_input_uncached_per_1m
                + cached_tokens * self.think_input_cached_per_1m
            ) / 1_000_000.0
            out_cost = completion_tokens * self.think_output_per_1m / 1_000_000.0
            return in_cost + out_cost
        # cloud_qwen3_fast
        in_cost = (
            uncached_tokens * self.fast_input_uncached_per_1m
            + cached_tokens * self.fast_input_cached_per_1m
        ) / 1_000_000.0
        out_cost = completion_tokens * self.fast_output_per_1m / 1_000_000.0
        return in_cost + out_cost


@dataclass
class RouteDecision:
    tier: str  # "local_mini26" | "cloud_qwen3_fast" | "cloud_qwen3_think"
    complexity_score: float
    enable_thinking: bool
    reason: str
    router_cpu_us: float


class ComplexityScorer:
    """
    轻量级端侧复杂度门控打分器（微秒级纯 CPU 判定，零额外模型调用开销）。
    通过句长、推理关键词、代码/数学符号密度与多步约束特征将 Query 精确分流至三层算力。
    """

    THINK_KEYWORDS = (
        "证明",
        "推导",
        "为什么",
        "根因",
        "架构设计",
        "复杂度",
        "死锁",
        "内存泄漏",
        "优化方案",
        "数学等价",
        "梯度冲突",
        "回滚",
        "排查",
        "algorithm",
        "prove",
        "debug",
        "trade-off",
        "bottleneck",
        "concurrency",
    )
    FAST_KEYWORDS = (
        "总结",
        "翻译",
        "注释",
        "解释",
        "对比",
        "列出",
        "写一个",
        "生成",
        "改写",
        "示例",
        "sql",
        "regex",
        "docstring",
        "summary",
    )
    LOCAL_KEYWORDS = (
        "格式化",
        "转json",
        "提取",
        "大小写",
        "时间戳",
        "状态码",
        "拼写",
        "清洗",
        "正则匹配",
        "字段名",
        "驼峰",
    )

    def score_and_route(self, query: str) -> RouteDecision:
        t0 = time.perf_counter()
        q_lower = query.lower().strip()
        q_len = len(q_lower)

        score = 0.15
        reasons: List[str] = []

        # 1. 长度特征
        if q_len > 120:
            score += 0.25
            reasons.append("长上下文需求")
        elif q_len > 55:
            score += 0.12

        # 2. 深度推理 / 排错 / 算法关键词命中
        think_hits = sum(1 for kw in self.THINK_KEYWORDS if kw in q_lower)
        if think_hits > 0:
            score += min(0.55, 0.30 + 0.15 * (think_hits - 1))
            reasons.append(f"命中深度推理词x{think_hits}")

        # 3. 常规生成 / 摘要关键词命中
        fast_hits = sum(1 for kw in self.FAST_KEYWORDS if kw in q_lower)
        if fast_hits > 0:
            score += min(0.28, 0.20 + 0.08 * (fast_hits - 1))
            reasons.append(f"命中常规生成词x{fast_hits}")

        # 4. 本地确定性简单任务扣分
        local_hits = sum(1 for kw in self.LOCAL_KEYWORDS if kw in q_lower)
        if local_hits > 0 and think_hits == 0:
            score -= 0.18
            reasons.append("命中端侧模板任务")

        # 5. 代码块 / 数学公式 / 多约束子句特征
        if "```" in query or re.search(r"[=+\-*/^]{2,}|O\(.+\)", query):
            score += 0.18
            reasons.append("含代码或数学表达式")
        if query.count("，") + query.count("并") + query.count("且") >= 3:
            score += 0.12
            reasons.append("多约束复合指令")

        score = max(0.0, min(1.0, score))
        cpu_us = (time.perf_counter() - t0) * 1_000_000.0

        if score >= 0.62:
            return RouteDecision(
                tier="cloud_qwen3_think",
                complexity_score=round(score, 4),
                enable_thinking=True,
                reason="; ".join(reasons) or "高复杂度推理",
                router_cpu_us=cpu_us,
            )
        if score >= 0.30:
            return RouteDecision(
                tier="cloud_qwen3_fast",
                complexity_score=round(score, 4),
                enable_thinking=False,
                reason="; ".join(reasons) or "中等常规请求",
                router_cpu_us=cpu_us,
            )
        return RouteDecision(
            tier="local_mini26",
            complexity_score=round(score, 4),
            enable_thinking=False,
            reason="; ".join(reasons) or "极简确定性任务",
            router_cpu_us=cpu_us,
        )


def build_openai_sdk_kwargs(
    model: str,
    system_prompt: str,
    user_query: str,
    enable_thinking: bool = True,
    use_context_cache: bool = True,
    stream: bool = True,
    buggy_top_level_thinking: bool = False,
) -> Dict[str, Any]:
    """
    构造面向阿里云百炼 OpenAI Python SDK (`client.chat.completions.create(**kwargs)`) 的标准参数字典。
    - 正确姿势：将 Qwen3 专有扩展字段放进 `extra_body={"enable_thinking": ..., "clear_thinking": True}`；
    - 错误反例 (`buggy_top_level_thinking=True`)：误放顶层，触发 SDK 参数签名 TypeError（Pitfall 4-①）。
    """
    if use_context_cache:
        system_msg: Dict[str, Any] = {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
    else:
        system_msg = {"role": "system", "content": system_prompt}

    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": [system_msg, {"role": "user", "content": user_query}],
        "stream": stream,
        "temperature": 0.6 if enable_thinking else 0.2,
    }

    if buggy_top_level_thinking:
        # [Pitfall 4-①] OpenAI SDK 顶层不识别 enable_thinking，会直接抛出 TypeError！
        kwargs["enable_thinking"] = enable_thinking
    else:
        kwargs["extra_body"] = {
            "enable_thinking": enable_thinking,
            "clear_thinking": True,
        }
    return kwargs


def validate_openai_sdk_kwargs(kwargs: Dict[str, Any]) -> None:
    """模拟 OpenAI Python SDK 的严格顶层关键字参数校验，揪出误放顶层的非标准字段。"""
    unknown = [k for k in kwargs if k not in OPENAI_SDK_ALLOWED_TOP_LEVEL_KEYS]
    if unknown:
        raise TypeError(
            f"Completions.create() got an unexpected keyword argument '{unknown[0]}'"
        )


def parse_qwen3_sse_stream(
    sse_lines: Iterable[str],
    buggy_no_none_guard: bool = False,
) -> Dict[str, Any]:
    """
    解析阿里云百炼 Qwen3 OpenAI 兼容模式的流式 SSE 分片：
    - 思考阶段分片仅含 `delta["reasoning_content"]`，而 `delta["content"]` 为 None；
    - 回答阶段分片仅含 `delta["content"]`，而 `delta["reasoning_content"]` 为 None；
    - 若开启 `buggy_no_none_guard=True`，直接执行 `answer += delta["content"]` 复现真实 TypeError 崩溃！
    """
    reasoning_buf: List[str] = []
    answer_buf: List[str] = []
    answer_str_buggy = ""
    usage: Dict[str, Any] = {}

    for raw_line in sse_lines:
        line = raw_line.strip()
        if not line or not line.startswith("data:"):
            continue
        payload_str = line[len("data:") :].strip()
        if payload_str == "[DONE]":
            break
        chunk = json.loads(payload_str)
        if chunk.get("usage"):
            usage = chunk["usage"]
        choices = chunk.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}

        if buggy_no_none_guard:
            # [Pitfall 4-②] 典型线上崩溃：未判空直接拼接 delta["content"]
            answer_str_buggy += delta["content"]
        else:
            r_piece = delta.get("reasoning_content") or ""
            c_piece = delta.get("content") or ""
            if r_piece:
                reasoning_buf.append(r_piece)
            if c_piece:
                answer_buf.append(c_piece)

    return {
        "reasoning_content": "".join(reasoning_buf),
        "content": answer_str_buggy if buggy_no_none_guard else "".join(answer_buf),
        "usage": usage,
    }


class BailianDashScopeClient:
    """
    阿里云百炼 DashScope OpenAI 兼容端点 HTTP 客户端（基于 httpx）。
    严格遵守安全铁律：仅通过 `os.getenv("DASHSCOPE_API_KEY")` 获取凭据，绝不硬编码密钥。
    """

    def __init__(
        self,
        model: str = "qwen3-32b",
        base_url: str = DASHSCOPE_COMPAT_URL,
        live_mode: bool = False,
        transport: Optional[httpx.BaseTransport] = None,
        max_retries: int = 4,
        base_backoff_s: float = 0.01,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.live_mode = live_mode
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s
        self._transport = transport

        env_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
        if self.live_mode and not env_key:
            raise EnvironmentError(
                "已启用 live_mode=True，但未检测到环境变量 DASHSCOPE_API_KEY。"
                "请先在终端设置该环境变量后再直连阿里云百炼。"
            )
        # 离线压测模式下仅注入无意义占位头，绝不写入任何真实密钥格式字符串
        self._auth_header = (
            f"Bearer {env_key}" if env_key else "Bearer OFFLINE_BENCHMARK_NO_CREDENTIAL"
        )

    def _to_http_payload(self, sdk_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """先按 OpenAI SDK 严格规范校验，再将 extra_body 展开为 HTTP JSON 请求体。"""
        validate_openai_sdk_kwargs(sdk_kwargs)
        payload = {k: v for k, v in sdk_kwargs.items() if k != "extra_body"}
        extra = sdk_kwargs.get("extra_body") or {}
        payload.update(extra)
        return payload

    def call_chat_completion(
        self,
        system_prompt: str,
        user_query: str,
        enable_thinking: bool = True,
        use_context_cache: bool = True,
        stream: bool = True,
        enforce_stream_for_thinking: bool = True,
        rng: Optional[random.Random] = None,
    ) -> Dict[str, Any]:
        """
        发送百炼兼容请求，支持：
        - 开源版 Qwen3 开启 enable_thinking 时的流式保护校验；
        - 针对 HTTP 429 / 503 的指数退避 + 随机 Jitter 自动重试。
        """
        if enable_thinking and not stream and enforce_stream_for_thinking:
            stream = True

        sdk_kwargs = build_openai_sdk_kwargs(
            model=self.model,
            system_prompt=system_prompt,
            user_query=user_query,
            enable_thinking=enable_thinking,
            use_context_cache=use_context_cache,
            stream=stream,
        )
        http_payload = self._to_http_payload(sdk_kwargs)
        headers = {
            "Authorization": self._auth_header,
            "Content-Type": "application/json",
        }
        jitter_rng = rng or random.Random(2026)

        attempts = 0
        retries = 0
        with httpx.Client(transport=self._transport, timeout=30.0) as client:
            while True:
                attempts += 1
                resp = client.post(self.base_url, headers=headers, json=http_payload)
                if resp.status_code == 200:
                    if stream:
                        parsed = parse_qwen3_sse_stream(resp.text.splitlines())
                        parsed["attempts"] = attempts
                        parsed["retries"] = retries
                        parsed["status_code"] = 200
                        return parsed
                    body = resp.json()
                    msg = body["choices"][0]["message"]
                    return {
                        "reasoning_content": msg.get("reasoning_content") or "",
                        "content": msg.get("content") or "",
                        "usage": body.get("usage") or {},
                        "attempts": attempts,
                        "retries": retries,
                        "status_code": 200,
                    }

                if resp.status_code in (429, 503) and retries < self.max_retries:
                    retries += 1
                    sleep_s = self.base_backoff_s * (2 ** (retries - 1)) * (
                        0.7 + 0.6 * jitter_rng.random()
                    )
                    time.sleep(sleep_s)
                    continue

                # 不可重试错误（如 HTTP 400 开启思考却传 stream=False）或耗尽重试次数
                raise httpx.HTTPStatusError(
                    message=f"DashScope API 错误 HTTP {resp.status_code}: {resp.text}",
                    request=resp.request,
                    response=resp,
                )


def create_offline_bailian_transport(
    pricing: BailianPricingConfig,
    rate_limit_prob: float = 0.0,
    seed: int = 2026,
) -> httpx.MockTransport:
    """
    构造 100% 遵循阿里云百炼 DashScope OpenAI 兼容协议语义的离线 `httpx.MockTransport`：
    - 校验 Qwen3 开源版 `enable_thinking=True` 且 `stream=False` 时返回真实规范的 HTTP 400；
    - 支持可控比例的 HTTP 429 Too Many Requests 突发限流注入；
    - 真实输出包含交替 `None` 字段（`reasoning_content` / `content`）的标准 SSE 分片与 `usage.prompt_tokens_details.cached_tokens`。
    """
    rng = random.Random(seed)
    prefix_cache_warm: Dict[str, bool] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        enable_thinking = bool(body.get("enable_thinking", False))
        stream = bool(body.get("stream", False))
        messages = body.get("messages", [])

        # 还原阿里云百炼 Qwen3 开源版真实校验：开启 enable_thinking 时非流式请求报 HTTP 400
        if enable_thinking and not stream:
            err_body = {
                "error": {
                    "code": "invalid_parameter_error",
                    "type": "invalid_request_error",
                    "message": (
                        "parameter.enable_thinking must be set to false for non-streaming calls"
                    ),
                }
            }
            return httpx.Response(status_code=400, json=err_body, request=request)

        # 可选突发限流故障注入
        if rate_limit_prob > 0.0 and rng.random() < rate_limit_prob:
            err_429 = {
                "error": {
                    "code": "Throttling.RateQuota",
                    "message": "Requests rate limit exceeded, please retry with exponential backoff.",
                }
            }
            return httpx.Response(status_code=429, json=err_429, request=request)

        # 检测系统提示词是否启用 Context Caching 且已预热命中
        sys_content = messages[0].get("content") if messages else ""
        has_cache_control = isinstance(sys_content, list) and any(
            isinstance(part, dict) and "cache_control" in part for part in sys_content
        )
        cache_key = json.dumps(sys_content, ensure_ascii=False, sort_keys=True)
        cached_tokens = 0
        if has_cache_control:
            if prefix_cache_warm.get(cache_key, False):
                cached_tokens = pricing.system_prompt_tokens
            else:
                prefix_cache_warm[cache_key] = True

        user_text = str(messages[-1].get("content", "")) if messages else ""
        user_tokens = max(24, int(len(user_text) * 1.15))
        prompt_tokens = pricing.system_prompt_tokens + user_tokens

        if enable_thinking:
            # 开启慢思考：包含较长的 reasoning_tokens + 最终回答 tokens（crc32 确保跨进程 100% 确定性复现）
            reasoning_tokens = 420 + (zlib.crc32(user_text.encode("utf-8")) % 260)
            answer_tokens = 180 + (zlib.crc32((user_text + "ans").encode("utf-8")) % 110)
            completion_tokens = reasoning_tokens + answer_tokens
            sse_chunks = [
                {
                    "id": "chatcmpl-bailian-think",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "reasoning_content": "先拆解张量维度与边界条件，再核对缓存回滚位置。",
                                "content": None,
                            },
                        }
                    ],
                },
                {
                    "id": "chatcmpl-bailian-think",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "reasoning_content": None,
                                "content": "已按 Qwen3 慢思考模式完成根因推导并给出修复方案。",
                            },
                        }
                    ],
                },
                {
                    "id": "chatcmpl-bailian-think",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                        "completion_tokens_details": {
                            "reasoning_tokens": reasoning_tokens
                        },
                    },
                },
            ]
        else:
            # 快思考模式：无 reasoning_tokens，直接精简输出
            answer_tokens = 110 + (zlib.crc32((user_text + "fast").encode("utf-8")) % 80)
            completion_tokens = answer_tokens
            sse_chunks = [
                {
                    "id": "chatcmpl-bailian-fast",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "reasoning_content": None,
                                "content": "已按 Qwen3 快思考模式快速生成精简结果。",
                            },
                        }
                    ],
                },
                {
                    "id": "chatcmpl-bailian-fast",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                        "completion_tokens_details": {"reasoning_tokens": 0},
                    },
                },
            ]

        if stream:
            sse_body = "\n".join(
                f"data: {json.dumps(c, ensure_ascii=False)}" for c in sse_chunks
            ) + "\ndata: [DONE]\n"
            return httpx.Response(
                status_code=200,
                content=sse_body.encode("utf-8"),
                headers={"content-type": "text/event-stream; charset=utf-8"},
                request=request,
            )

        # 非流式快思考返回
        final_usage = sse_chunks[-1]["usage"]
        resp_json = {
            "id": "chatcmpl-bailian-fast-nonstream",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "已按 Qwen3 快思考模式返回结果。",
                    },
                }
            ],
            "usage": final_usage,
        }
        return httpx.Response(status_code=200, json=resp_json, request=request)

    return httpx.MockTransport(handler)


def build_realistic_workload(n_requests: int = 300, seed: int = 2026) -> List[Dict[str, str]]:
    """
    构造贴近真实研发/Agent 线上流量配比的 Query 压测集：
    约 28% 简单格式化/提取（适合端侧）+ 44% 常规生成/问答（适合云端快思考）+ 28% 深度推理排错（需云端慢思考）。
    """
    simple_templates = [
        "把字段 user_login_count 转驼峰格式并格式化输出",
        "提取下面日志里的 HTTP 状态码并转json",
        "帮我清洗这串时间戳字段名并统一大小写",
        "对这行配置做格式化与拼写检查",
        "用正则匹配提取出列表里的订单号并转json",
    ]
    medium_templates = [
        "请解释 Python 中 asyncio.gather 和 TaskGroup 的核心区别，并给出简短示例",
        "帮我总结这段 PyTorch DataLoader 代码的性能注意点并列出三条建议",
        "把下面这段接口变更说明翻译成精炼的英文 Changelog 并加简要注释",
        "写一个 SQL 查询统计过去 7 天每日活跃用户数并对比环比变化",
        "请为这个 FastAPI 路由函数补充规范的 Google 风格 docstring 与调用示例",
    ]
    complex_templates = [
        "请从数学等价性推导 Latent MLA 为什么不能直接对压缩潜向量 c_kv 施加 RoPE，并分析矩阵吸收失效的根因与修复方案",
        "线上 8 节点分布式训练在 step 12000 发生 MoE 路由塌缩且梯度冲突严重，请排查根因并对比 aux_loss 与无梯度 expert_bias 的优化方案与架构设计",
        "我们的 MTP 自推测解码在高温度下偶发静默输出漂移，怀疑是拒收分支 KV Cache 回滚越界或 RoPE 位置错位，请深度排查根因并给出完整并发边界证明",
        "高并发调用阿里云百炼 Qwen3 开启 enable_thinking 时频繁遇到 HTTP 429 与流式 NoneType 异常，请设计一套带前缀缓存复用与指数退避的端云混合网关架构设计方案",
    ]

    rng = random.Random(seed)
    workload: List[Dict[str, str]] = []
    for idx in range(n_requests):
        r = rng.random()
        if r < 0.28:
            base = rng.choice(simple_templates)
            category = "simple_edge"
        elif r < 0.72:
            base = rng.choice(medium_templates)
            category = "medium_fast"
        else:
            base = rng.choice(complex_templates)
            category = "complex_think"
        workload.append(
            {
                "id": f"req-{idx:04d}",
                "category": category,
                "query": f"{base} [case#{idx}]",
            }
        )
    return workload


class BailianHybridRouter:
    """端云双层智能路由器：串联本地 ComplexityScorer、端侧执行引擎与阿里云百炼网关。"""

    SYSTEM_PROMPT = (
        "你是面向大语言模型推理与系统架构优化的工程助手，遵循严谨的张量维度推导、"
        "可复现基准测试规范与生产级容错编码标准。" * 40
    )

    def __init__(
        self,
        pricing: Optional[BailianPricingConfig] = None,
        live_mode: bool = False,
    ) -> None:
        self.pricing = pricing or BailianPricingConfig()
        self.scorer = ComplexityScorer()
        self.live_mode = live_mode

    @staticmethod
    def _simulate_service_latency_ms(
        tier: str, cached_tokens: int, completion_tokens: int, rng: random.Random
    ) -> float:
        """
        离线透明延迟模型（明确区分于真实跨网 RTT）：
        反映各档位真实的生成 Token 数与首字预填充开销差异：
        - 端侧本地：无需跨网 RTT，短任务极速响应 (~22-45 ms)
        - 云端快思考：短输出 + 命中缓存降 TTFT (~320-680 ms)
        - 云端慢思考：长思维链输出主导耗时 (~1600-3400 ms)
        """
        if tier == "local_mini26":
            return 22.0 + rng.uniform(3.0, 22.0)
        ttft_base = 180.0 if cached_tokens > 0 else 420.0
        if tier == "cloud_qwen3_fast":
            # 快思考吞吐按 ~65 tok/s 估算解码时间
            return ttft_base + (completion_tokens / 65.0) * 100.0 + rng.uniform(-25.0, 40.0)
        # 慢思考含思维链输出，解码阶段耗时显著更长
        return ttft_base + 140.0 + (completion_tokens / 42.0) * 135.0 + rng.uniform(-60.0, 120.0)

    def run_strategy_benchmark(
        self,
        workload: List[Dict[str, str]],
        strategy: str,
        seed: int = 2026,
    ) -> Dict[str, Any]:
        """
        在统一负载集上真实执行整套路由与 HTTP 协议栈压测：
        - strategy == "cloud_think_nocache" : 全量云端 Qwen3 慢思考，关闭 Context Caching
        - strategy == "cloud_think_cached"  : 全量云端 Qwen3 慢思考，开启 Context Caching
        - strategy == "hybrid_routed_cached": 端云三层智能路由 + Context Caching
        """
        transport = create_offline_bailian_transport(self.pricing, rate_limit_prob=0.0, seed=seed)
        client = BailianDashScopeClient(
            model="qwen3-32b",
            live_mode=False,
            transport=transport,
        )
        lat_rng = random.Random(seed + 101)

        total_cost = 0.0
        total_prompt_tokens = 0
        total_cached_tokens = 0
        total_completion_tokens = 0
        latencies_ms: List[float] = []
        router_cpu_us_list: List[float] = []
        tier_counts = {
            "local_mini26": 0,
            "cloud_qwen3_fast": 0,
            "cloud_qwen3_think": 0,
        }

        t_wall_start = time.perf_counter()
        for item in workload:
            q = item["query"]
            if strategy == "cloud_think_nocache":
                tier = "cloud_qwen3_think"
                enable_thinking = True
                use_cache = False
                router_cpu_us_list.append(0.0)
            elif strategy == "cloud_think_cached":
                tier = "cloud_qwen3_think"
                enable_thinking = True
                use_cache = True
                router_cpu_us_list.append(0.0)
            elif strategy == "hybrid_routed_cached":
                decision = self.scorer.score_and_route(q)
                tier = decision.tier
                enable_thinking = decision.enable_thinking
                use_cache = True
                router_cpu_us_list.append(decision.router_cpu_us)
            else:
                raise ValueError(f"未知策略: {strategy}")

            tier_counts[tier] += 1

            if tier == "local_mini26":
                # 端侧白盒本地执行：零云端 Token 计费
                p_tok, c_tok, out_tok = 0, 0, 32
                sim_lat = self._simulate_service_latency_ms(tier, 0, out_tok, lat_rng)
            else:
                resp = client.call_chat_completion(
                    system_prompt=self.SYSTEM_PROMPT,
                    user_query=q,
                    enable_thinking=enable_thinking,
                    use_context_cache=use_cache,
                    stream=True,
                )
                usage = resp["usage"]
                p_tok = int(usage.get("prompt_tokens", 0))
                c_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
                out_tok = int(usage.get("completion_tokens", 0))
                sim_lat = self._simulate_service_latency_ms(tier, c_tok, out_tok, lat_rng)

            req_cost = self.pricing.compute_request_cost_cny(tier, p_tok, c_tok, out_tok)
            total_cost += req_cost
            total_prompt_tokens += p_tok
            total_cached_tokens += c_tok
            total_completion_tokens += out_tok
            latencies_ms.append(sim_lat)

        wall_ms = (time.perf_counter() - t_wall_start) * 1000.0
        n = len(workload)
        lat_sorted = sorted(latencies_ms)
        p95_idx = min(n - 1, int(math.ceil(0.95 * n)) - 1)
        avg_lat = sum(latencies_ms) / max(1, n)
        cache_hit_pct = (
            (total_cached_tokens / total_prompt_tokens) * 100.0
            if total_prompt_tokens > 0
            else 0.0
        )

        return {
            "strategy": strategy,
            "n_requests": n,
            "total_cost_cny": round(total_cost, 6),
            "cost_per_1k_requests_cny": round(total_cost * (1000.0 / n), 4),
            "total_prompt_tokens": total_prompt_tokens,
            "total_cached_tokens": total_cached_tokens,
            "total_completion_tokens": total_completion_tokens,
            "cache_hit_rate_pct": round(cache_hit_pct, 2),
            "avg_latency_ms": round(avg_lat, 2),
            "p95_latency_ms": round(lat_sorted[p95_idx], 2),
            "router_avg_cpu_us": round(sum(router_cpu_us_list) / max(1, n), 2),
            "offline_benchmark_wall_ms": round(wall_ms, 2),
            "tier_counts": tier_counts,
            "local_or_fast_ratio_pct": round(
                (tier_counts["local_mini26"] + tier_counts["cloud_qwen3_fast"])
                / max(1, n)
                * 100.0,
                2,
            ),
            "local_ratio_pct": round(tier_counts["local_mini26"] / max(1, n) * 100.0, 2),
            "fast_ratio_pct": round(tier_counts["cloud_qwen3_fast"] / max(1, n) * 100.0, 2),
            "think_ratio_pct": round(tier_counts["cloud_qwen3_think"] / max(1, n) * 100.0, 2),
        }
