# Mini26-LLM 纯 NumPy 白盒压测与阿里云百炼 Qwen3 端云混合路由实战仓

> **作者**：周宏宝（北京邮电大学人工智能学院研一，GitHub: [`ZhouHongbao-cpu`](https://github.com/ZhouHongbao-cpu)）
> **架构溯源**：脱胎于自研全栈白盒项目 `Mini26-LLM`，剥离 PyTorch 与 GPU 门槛，仅依赖 **Python 标准库 + NumPy + httpx**，可在任意普通 CPU 笔记本上**一键复现** 2025–2026 旗舰 LLM 四大核心底层机制与阿里云百炼 Qwen3 端云混合路由压测。

![项目封面图](./assets/01_cover_16x9.png)

---

## 架构全景与真实压测总览

![端云协同全景架构图](./assets/02_architecture_flow.png)

![全量真实压测多维对比](./assets/03_benchmark_comparison.png)

---

## 仓库核心内容一览

```text
companion_repo/
├── README.md                        # 本文件（架构总览、一键复现命令与真实压测表）
├── requirements.txt                 # 零重依赖：仅 numpy + httpx
├── src/
│   ├── latent_mla.py                # Standard MHA vs GQA (4:1) vs Latent MLA（低秩 c_kv + 解耦 k_pe + K/V 完整矩阵吸收）
│   ├── aux_free_moe.py              # SwiGLU + Classic Aux-Loss MoE vs Aux-Loss-Free MoE（共享专家 + 无梯度动态偏置）
│   ├── mtp_speculative.py           # 6 层纯 NumPy MLA 模型 + 标准解码 vs MTP 100% 数学无损自推测解码 & crop_kv_cache
│   └── bailian_hybrid_router.py     # 阿里云百炼 DashScope 兼容客户端（Qwen3 enable_thinking + Context Caching + 429 指数退避 + 端云三层路由）
├── benchmarks/
│   ├── run_benchmarks.py            # 一键跑通全量 4 组压测并落盘 logs/benchmark_raw.log 与 logs/benchmark_metrics.json
│   └── repro_pitfalls.py            # 一键真实复现并修复 4 个一线血泪暗坑，落盘 logs/pitfalls_repro.log
├── tests/
│   └── test_all.py                  # 11 项全量自动化单元测试（含安全零硬编码 API Key 校验）
└── logs/
    ├── benchmark_raw.log            # 完整真实终端压测日志
    ├── benchmark_metrics.json       # 结构化精确指标真源 JSON
    └── pitfalls_repro.log           # 4 大经典报错原文与一键修复对比日志
```

---

## 一键快速复现（零 GPU / 零 PyTorch）

```bash
# 0. 克隆仓库并进入目录
git clone https://github.com/ZhouHongbao-cpu/mini26-bailian-hybrid-bench.git
cd mini26-bailian-hybrid-bench

# 1. 安装极简依赖（仅 numpy 与 httpx）
pip install -r requirements.txt

# 2. 一键运行全部 11 项白盒单元测试（约 1 秒完成）
python tests/test_all.py

# 3. 一键运行 4 组全量真实压测 + 4 大暗坑复现，并重新生成 logs/ 下全部日志与 JSON
python benchmarks/run_benchmarks.py

# 4. 单独复现 4 个经典底层与 API 暗坑及其修复验证
python benchmarks/repro_pitfalls.py
```

### 可选：切换阿里云百炼 Live API 模式

默认压测使用基于 `httpx.MockTransport` 的离线透明协议栈，无需配置密钥或外网即可 100% 跑通；如需直连阿里云百炼 OpenAI 兼容端点 (`https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions`)，请通过环境变量注入凭据（**严禁在代码中硬编码 API Key**）：

```bash
# Linux / macOS
export DASHSCOPE_API_KEY="your_dashscope_api_key"

# Windows PowerShell
$env:DASHSCOPE_API_KEY="your_dashscope_api_key"
```

---

## 本机真实压测核心指标汇总

> **实测环境**（见 [`logs/benchmark_raw.log`](./logs/benchmark_raw.log) 与 [`logs/benchmark_metrics.json`](./logs/benchmark_metrics.json)）：
> Windows 11 (AMD64) | CPU: AMD64 Family 25 Model 80 Stepping 0 | Python `3.14.6` | NumPy `2.4.6` | httpx `0.28.1` | 单线程确定性 BLAS（零 GPU / 零 PyTorch）

### 1. Exp 1：Standard MHA vs GQA (4:1) vs Latent MLA（对齐 Mini26 Base 30M 维度）

参数配置：`d_model=512, n_heads=8, n_kv_heads=2, d_head=64, kv_lora_rank=128, d_nope=48, d_rope=16, n_layers=8`

| 序列长度 (`seq_len`) | Standard MHA (FP32 / FP16) | 4:1 GQA (FP32 / FP16) | Latent MLA (FP32 / FP16) | 较 MHA 省显存 | 较 GQA 再省 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `256` | `8.00 MB` / `4.00 MB` | `2.00 MB` / `1.00 MB` | `1.125 MB` / `0.5625 MB` | **85.94%** | **43.75%** |
| `512` | `16.00 MB` / `8.00 MB` | `4.00 MB` / `2.00 MB` | `2.25 MB` / `1.125 MB` | **85.94%** | **43.75%** |
| `1024` | `32.00 MB` / `16.00 MB` | `8.00 MB` / `4.00 MB` | `4.50 MB` / `2.25 MB` | **85.94%** | **43.75%** |
| `2048` | `64.00 MB` / `32.00 MB` | `16.00 MB` / `8.00 MB` | `9.00 MB` / `4.50 MB` | **85.94%** | **43.75%** |

- 全量前向 vs 增量 KV Cache 误差：`max_abs_diff = 2.53e-07` (`< 1e-5` PASS)
- 显式解压 vs K/V 完整矩阵吸收误差：`max_abs_diff = 5.07e-07` (`< 1e-5` PASS)

### 2. Exp 2：Classic Aux-Loss MoE vs Aux-Loss-Free MoE（8 专科 + 1 共享专家，Top-2，80 步）

| 机制 | 初始最高专家负载 | 终态最高专家负载（理想 `12.50%`） | 负载标准差（初 → 终） | 路由器语义权重漂移 |
| :--- | :---: | :---: | :---: | :---: |
| **Classic Aux-Loss MoE (`alpha=0.8`)** | `39.75%` | `16.21%` | `0.1522` → `0.0442` | **27.78%**（辅助损抢主任务梯度） |
| **Aux-Loss-Free MoE (`gamma=0.015`)** | `39.75%` | **15.33%** | `0.1522` → **0.0157**（降幅 **89.70%**） | **0.00%**（零梯度污染） |

### 3. Exp 3：标准逐词解码 vs MTP 自推测解码（6 层 MLA 主干，5 条 Prompt 共 280 tokens）

| 解码方式 | 主干前向次数 | 接受率 / 拒收回滚 | 平均步进 `tau` | 端到端真实耗时 | 实测吞吐 | 加速比 | 数学无损校验 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard AR** | `280` 次 | — | `1.00` | `2101.21 ms` | `133.3 tok/s` | `1.00x` | 黄金基线 |
| **MTP 自推测** | **170 次**（降 **39.29%**） | **69.09%**（命中 114 / 回滚 51） | **1.67 tok/step** | **1546.29 ms** | **181.1 tok/s** | **1.36x** | **100% Exact Match** |

### 4. Exp 4：阿里云百炼 Qwen3 快慢双模 + Context Caching 端云混合路由（300 条混合研发 Query）

> **口径透明声明**：费用按阿里云百炼公开阶梯参考单价模型离线透明核算（输入未缓存 `0.80 元/1M`、缓存命中 `0.16 元/1M`、慢思考输出 `4.00 元/1M`、快思考输出 `2.00 元/1M`、端侧本地 `0.00 元/1M`）；端侧路由 CPU 耗时为本机实测（`79.35 us/req`），云端响应延迟为基于 Token 产出量与前缀缓存 TTFT 缩减的离线透明模拟口径，非真实跨网 RTT。

| 路由策略 | 千次请求成本 (元) | 相对基线降本 | 前缀缓存命中率 | 模拟平均延迟 | 模拟 P95 延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cloud_think_nocache`（全量慢思考无缓存） | `5.0917` | `0.00%` | `0.00%` | `3095.3 ms` | `3489.7 ms` |
| `cloud_think_cached`（全量慢思考 + 缓存） | `3.5609` | **30.07%** | `97.02%` | `2856.2 ms` | `3249.7 ms` |
| `hybrid_routed_cached`（端云三层路由 + 缓存） | **1.1487** | **77.44%**（较纯缓存再省 **67.74%**） | `96.48%` | **833.8 ms**（降 **73.06%**） | `3064.9 ms` |

- 三层流量分流占比：本地 Mini26 `26.67%` | 百炼 Qwen3 快思考 `52.00%` | 百炼 Qwen3 慢思考 `21.33%`
- HTTP 429 突发限流韧性（25% 限流注入，40 请求）：经 9 次指数退避 + Jitter 重试，恢复成功率 **40/40 (100.0%)**

---

## 4 大经典踩坑一键复现索引（[`logs/pitfalls_repro.log`](./logs/pitfalls_repro.log)）

| 编号 | 暗坑场景 | Buggy 分支真实报错 / 异常值 | Fixed 分支修复验证 |
| :---: | :--- | :--- | :--- |
| **Pitfall 1** | MLA 压缩潜向量 `c_kv` 错施 RoPE | `max_abs_diff = 6.059835`，位置相位破坏 | 解耦内容 `k_nope` + 单头位置 `k_pe`，吸收与增量误差均降至 `3.87e-07` / `2.98e-07` |
| **Pitfall 2** | MoE `expert_bias` 混入加权 & `gamma=0.60` 过大 | 输出偏移 `10.61%`（出现负权 `-0.2182`）；尾段标准差 `0.1491` 锯齿震荡 | 选人加偏置、加权严格用 `raw_scores` + `gamma=0.015`，零偏移且尾段标准差降至 `0.0151` |
| **Pitfall 3** | MTP 拒收后漏调 `crop_kv_cache` | 第 3 词起静默输出漂移，`33/36 (91.7%)` Token 错乱 | 拒收精准截断 `c_kv` 与 `k_pe`，触发 35 次回滚仍 **100% 逐词零误差** |
| **Pitfall 4** | 阿里云百炼 Qwen3 兼容四连暗坑 | 顶层传参抛 `TypeError`；非流式思考报 `HTTP 400`；流式未判空报 `NoneType TypeError`；429 限流成功率跌至 `77.5%` | `extra_body` 传参 + 强开流式 + 判空双通道分流 + 指数退避 Jitter，恢复 **100.0%** 成功率 |

![4大经典踩坑排雷速查图](./assets/04_pitfalls_mindmap.png)
