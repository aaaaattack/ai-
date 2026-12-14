# 04｜端到端 — 使用与性能验证

![engine 的张量 shape 流转图](../diagrams/engine.svg)


> 学习路线：阶段5 端到端跑通
> 对应文件：`nano-vllm/example.py` + `nano-vllm/bench.py`

---

## 一、example.py — 最小使用示例

```python
import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer

def main():
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    tokenizer = AutoTokenizer.from_pretrained(path)

    # 1. 加载模型
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    # 2. 定义采样参数
    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)

    # 3. 构造 prompt（用 chat_template 格式化）
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]

    # 4. 生成
    outputs = llm.generate(prompts, sampling_params)

    # 5. 打印结果
    for prompt, output in zip(prompts, outputs):
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")
```

### 一行 `llm.generate()` 背后的完整链路

```
用户调用 llm.generate(prompts, sampling_params)
    │
    ├─ [LLMEngine.generate]  --------- 循环直到所有请求完成
    │   ├─ tokenize → Sequence → Scheduler.add()
    │   │
    │   └─ while not done:
    │       ├─ [Scheduler.schedule]       → 决定本轮 prefill/decode 哪些 seq
    │       ├─ [ModelRunner.run]
    │       │   ├─ prepare_prefill/decode → 拼装 input_ids, slot_mapping, block_tables
    │       │   ├─ run_model              → prefill=eager, decode=CUDA Graph replay
    │       │   └─ Sampler                → temperature + softmax + Gumbel-max
    │       └─ [Scheduler.postprocess]    → 更新 KV Cache hash, check EOS
    │
    └─ detokenize → 返回 {"text": "...", "token_ids": [...]}
```

### `output['text']` 和 `output['token_ids']` 的来源

```python
# LLMEngine.generate() 的返回 (llm_engine.py:89-90):
return [{"text": self.tokenizer.decode(token_ids),
         "token_ids": token_ids}
        for token_ids in outputs]
```

---

## 二、bench.py — 性能基准测试

```python
import os, time
from random import randint, seed
from nanovllm import LLM, SamplingParams

def main():
    seed(0)

    # 测试参数
    num_seqs = 256            # 256 个请求
    max_input_len = 1024      # 输入 100-1024 tokens
    max_ouput_len = 1024      # 输出 100-1024 tokens

    # 加载模型（开启 CUDA Graph）
    llm = LLM("~/huggingface/Qwen3-0.6B/",
              enforce_eager=False,    # ← CUDA Graph ON
              max_model_len=4096)

    # 生成随机 prompt（直接用 token IDs，跳过 tokenize）
    prompt_token_ids = [
        [randint(0, 10000) for _ in range(randint(100, max_input_len))]
        for _ in range(num_seqs)
    ]
    sampling_params = [
        SamplingParams(temperature=0.6, ignore_eos=True,
                      max_tokens=randint(100, max_ouput_len))
        for _ in range(num_seqs)
    ]

    # Warmup（第一次运行有 kernel 编译开销）
    llm.generate(["Benchmark: "], SamplingParams())

    # 正式测试
    t = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    elapsed = time.time() - t

    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    throughput = total_tokens / elapsed
    print(f"Total: {total_tokens}tok, Time: {elapsed:.2f}s, "
          f"Throughput: {throughput:.2f}tok/s")
```

### 基准结果（官方）

| 推理引擎 | 输出 Tokens | 耗时 | 吞吐量 |
|---|---|---|---|
| vLLM | 133,966 | 98.37s | 1361.84 tok/s |
| **nano-vllm** | 133,966 | 93.41s | **1434.13 tok/s** |

nano-vllm 以 1200 行代码达到甚至超越了标准 vLLM 的吞吐。CUDA Graph 在 decode 阶段的 kernel launch 消除是关键优化。

### 测试参数分析

```
num_seqs = 256          → Scheduler 的 waiting queue 初始有 256 个请求
max_input_len = 1024    → prompt 长度 100-1024 随机
max_output_len = 1024   → 生成长度 100-1024 随机
ignore_eos = True       → 不提前终止（保证 output 长度可控）

enforce_eager = False   → CUDA Graph ON
                        = Decode 阶段 batch 1~512 用预录制图 → 零 launch 开销
```

### Warmup 为什么必要？

```python
llm.generate(["Benchmark: "], SamplingParams())
# 第一次运行：
#   1. 已初始化的模型首次触发某些库的初始化/内核选择
#   2. 可能发生首次内存分配、图捕获或缓存填充（取决于初始化路径）
#
# 后续运行：
#   排除已确认的一次性开销后，再测稳态请求时间；仍包含调度与采样
```

---

## 三、全链路学习回顾

从最小例子到服务引擎的变化，是连续请求会使 `B`、每请求可见长度与 Cache 占用不断变化。若每步全量重算，长度为 `L` 的历史投影反复计算；缓存将历史投影保留，但增加 Scheduler、block table、slot mapping 与状态生命周期。一次 Prefill 的输入可记为 `[总 token 数]`，多个请求按 `cu_seqlens` 划段；Decode 通常每活跃请求一个新 token，逻辑 K/V 长度各不相同。物理数据经 HBM 中的权重与分页 KV、片上 tile、计算单元，回到 logits 和采样器；Host 调度与设备执行之间还有同步边界。

```python
# 伪代码：记录每轮真正交付的 token 和耗时，勿把 prefill 算进 decode 平均值
for step in engine_steps:
    batch = scheduler.schedule()                 # 各请求长度、block table
    logits = runner.run(batch)                   # HBM 权重/KV → 片上计算
    token_ids = sampler(logits)                  # [B,V] → [B]
    scheduler.commit(batch, token_ids)           # 更新请求和 Cache 所有权
```

**思考题**：① `B` 增加但每请求 TPOT 变长、整机 tokens/s 上升，如何解释？② Prefill 与 Decode 混批时，为什么单看模型 Kernel 时间不足以说明用户感知延迟？③ 同一 prompt 的第二次调用更快，如何分开证明是权重预热、图捕获还是 prefix Cache 命中？

1. `B` 增大时，设备并行效率和总 tokens/s 可以升高，同时每请求等待更多轮合批、TPOT 变长；吞吐与单用户时延是不同目标。一起报排队时间、TTFT、TPOT、吞吐和批量分布。
2. 用户感知延迟还包括排队、Host tokenizer、KV 分配、组批、拷贝、同步、采样和网络；Prefill/Decode 混批会互相影响调度等待。只看模型 kernel 时间不足以解释完整 TTFT 和每 token 到达间隔。
3. 在相同模型/Prompt、固定采样设置下，分别做冷权重与预热、开/关图捕获、清空/保留 prefix Cache 的 2×2 或 2×2×2 对照；记录权重加载/首核时间、图捕获标志、前缀命中 token 数和实际 Prefill token 数。只有命中时 Prefill 工作量降低，才可归因于 prefix Cache。


```
前面学过的算子、采样与引擎章节，组成一条完整的推理链路：

用户 prompt
  ↓ tokenize (BPE)
  ↓ Sequence WAITING
  ↓
Scheduler.schedule()     ← Continuous Batching
  ↓ 决定 prefill/decode
  ↓
ModelRunner.run()
  ├─ prepare_prefill     ← ModelRunner: cu_seqlens + slot_mapping
  │   input_ids → Embedding (查表)
  │     ↓
  │   N × TransformerBlock    ← RMSNorm + Attention + SwiGLU
  │     ├─ RMSNorm        ← RMSNorm 章节
  │     ├─ QKV Proj → RoPE → Attention    ← Q/K/V、RoPE、Attention 章节
  │     │    └─ Flash Attention / PagedAttention   ← Flash Attention、PagedAttention 章节
  │     └─ SwiGLU         ← SwiGLU 章节
  │     ↓
  │   LM Head → logits
  │     ↓
  │   Sampler             ← Softmax 与采样章节
  │     ↓ next_token
  │
  ├─ prepare_decode       ← ModelRunner: last_token + block_tables
  │    ↓
  │   CUDA Graph replay   ← ModelRunner 中的预录图重放
  │    ↓
  │   ...同上 Block 链路...
  │    ↓
  │   Sampler → next_token
  │
  └─ Scheduler.postprocess()
      ├─ hash_blocks (prefix cache)    ← PagedAttention 章节
      ├─ append_token
      └─ check EOS / max_tokens
  ↓
循环直到 FINISHED → detokenize → 输出文本
```

```
性能观测 (Profiling 章节):
  nsys / torch.profiler / timeit / NVTX
  逐层下钻: 端到端 → 阶段 → 算子 → kernel

Houmo 产线落地 (附录):
  TCIM Runtime → HLIEvLLM → helion NPU kernel
  静态图 vs 动态图 → Software DMA Assembly → 借壳 vLLM
```
