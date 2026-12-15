# 01｜引擎层 — Continuous Batching 调度

![engine 的张量 shape 流转图](../diagrams/engine.svg)


进入调度器前先区分两个阶段：**Prefill** 一次处理提示词，建立历史 K/V；**Decode** 每轮生成新 token，并读取此前保存在 **KV Cache** 中的 K/V，避免重复计算历史 token。下面的 `block_table` 是这份缓存的物理块索引；具体分配与复用由下一篇 PagedAttention 展开。

> 学习路线：阶段3 推理引擎核心（nano-vllm engine/）
> 对应文件：
> - `nano-vllm/nanovllm/engine/sequence.py`（Sequence 状态机）
> - `nano-vllm/nanovllm/engine/scheduler.py`（调度器）
> - `nano-vllm/nanovllm/engine/llm_engine.py`（引擎入口）
> - `nano-vllm/nanovllm/engine/block_manager.py`（PagedAttention — 下节课详讲）

---

## 一、问题：N 个请求不能排队等

### 1.1 传统串行推理

```
请求1: [token_A → token_B → token_C → token_D → 结束]
请求2:                                               [token_X → token_Y → 结束]
请求3:                                                                       [token_P → ...]
        ↑ 一个完全结束后才开始下一个
        ↑ decode 阶段每个 token 计算量极小（访存密集），GPU 空转严重
```

### 1.2 Continuous Batching 的直觉

```
请求1: [A][B][C]──[C1][C2][C3]──结束
请求2:       [X][Y]──[Y1]──[Y2]──结束
请求3:             [P][Q]──[Q1]──[Q2]──[Q3]──结束
         ↑  prefill       ↑  decode
         prefill 错开做      decode 合并到一个 batch
```

**核心收益**：

- 多个请求的 decode 合并计算 → GPU 利用率提升
- 新请求可以随时加入 → 不用等待前面的请求结束
- 短请求不会被长请求阻塞

---

## 二、Sequence — 一个请求的状态机

源码：`nano-vllm/nanovllm/engine/sequence.py`

### 2.1 三种状态

```python
class SequenceStatus(Enum):
    WAITING  = auto()   # 刚提交，prompt token 还没被 prefill 处理
    RUNNING  = auto()   # prompt 已被 prefill 处理完毕，正在 decode
    FINISHED = auto()   # 遇到 EOS 或达到 max_tokens
```

状态迁移：

```
用户提交 prompt
  │
  ▼
WAITING  ──→ prefill 完成 ──→  RUNNING  ──→ EOS/max_tokens ──→  FINISHED
   ↑                               │
   └───────── preempt ─────────────┘  (显存不够，被踢回 waiting)
```

### 2.2 关键属性

```python
class Sequence:
    block_size = 256                        # 每个 KV Cache block 的大小

    def __init__(self, token_ids, sampling_params):
        self.seq_id = next(counter)         # 全局唯一 ID
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)    # 所有 token (prompt + 生成的)
        self.last_token = token_ids[-1]     # 最后一个 token（decode 时用）
        self.num_tokens = len(token_ids)    # 当前总 token 数
        self.num_prompt_tokens = len(token_ids)  # prompt 部分 token 数
        self.num_cached_tokens = 0          # 已被 prefill 处理过的 token 数
        self.num_scheduled_tokens = 0       # 本次 step 排了多少个 token
        self.is_prefill = True              # 当前处于 prefill 阶段
        self.block_table = []               # KV Cache 物理 block 列表
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos
```

**属性关系**：

```
num_tokens = len(token_ids) = num_prompt_tokens + num_completion_tokens

num_cached_tokens:  模型已经看过多少 token（<= num_tokens）
                           每次 step 后 + num_scheduled_tokens

num_blocks = ceil(num_tokens / block_size)
            KV Cache 需要的 block 数 = 总 token 数 ÷ 每 block 容量
```

### 2.3 辅助属性和方法

```python
@property
def num_completion_tokens(self):
    return self.num_tokens - self.num_prompt_tokens

@property
def num_blocks(self):
    return (self.num_tokens + self.block_size - 1) // self.block_size

@property
def last_block_num_tokens(self):
    return self.num_tokens - (self.num_blocks - 1) * self.block_size

def block(self, i):
    """返回第 i 个 block 应该包含的 token_ids"""
    return self.token_ids[i*self.block_size : (i+1)*self.block_size]

def append_token(self, token_id):
    self.token_ids.append(token_id)
    self.last_token = token_id
    self.num_tokens += 1
```

---

## 三、Scheduler — 核心调度逻辑

源码：`nano-vllm/nanovllm/engine/scheduler.py`

### 3.1 数据结构

```python
class Scheduler:
    def __init__(self, config):
        self.max_num_seqs = config.max_num_seqs                # 最大并行请求数
        self.max_num_batched_tokens = config.max_num_batched_tokens  # 每 step 最大 token 处理量
        self.eos = config.eos
        self.block_size = config.kvcache_block_size            # KV Cache block 大小

        self.block_manager = BlockManager(...)  # KV Cache 管理器（下节课详讲）
        self.waiting: deque[Sequence] = deque()  # 待 prefill 的请求队列
        self.running: deque[Sequence] = deque()  # 正在 decode 的请求队列
```

**两个队列**：

```
waiting (deque): [seq_A, seq_B, seq_C]  ← 新请求，prompt 还没处理完
running (deque): [seq_X, seq_Y, seq_Z]  ← 正在 decode，每个 step 生成 1 token
```

### 3.2 schedule() — 一次调度决策

完整代码逻辑：

```python
def schedule(self) -> tuple[list[Sequence], bool]:
    scheduled_seqs = []
    num_batched_tokens = 0

    # ═══════════════════════════════════
    # Phase 1: Prefill
    # ═══════════════════════════════════
    while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
        seq = self.waiting[0]

        # 检查 1: token 预算
        remaining = self.max_num_batched_tokens - num_batched_tokens
        if remaining == 0:
            break

        # 检查 2: KV Cache 显存
        if not seq.block_table:
            num_cached_blocks = self.block_manager.can_allocate(seq)
            if num_cached_blocks == -1:
                break          # 显存不够，等下个 step

            # 需要处理的 token 数 = 总 token - 已缓存的 token
            num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
        else:
            num_tokens = seq.num_tokens - seq.num_cached_tokens

        # Chunked Prefill: 如果剩余预算不够处理所有 token
        # 且已有人被调度 → 等下个 step（只能第一个 seq 做 chunked）
        if remaining < num_tokens and scheduled_seqs:
            break

        # 分配 KV Cache
        if not seq.block_table:
            self.block_manager.allocate(seq, num_cached_blocks)

        # 实际处理多少 token
        seq.num_scheduled_tokens = min(num_tokens, remaining)
        num_batched_tokens += seq.num_scheduled_tokens

        # prefill 完成 → 转到 running
        if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)

        scheduled_seqs.append(seq)

    # 如果有 prefill 任务 → 直接返回
    if scheduled_seqs:
        return scheduled_seqs, True     # is_prefill = True

    # ═══════════════════════════════════
    # Phase 2: Decode
    # ═══════════════════════════════════
    while self.running and len(scheduled_seqs) < self.max_num_seqs:
        seq = self.running.popleft()

        # 检查：当前 block 写满了没？需要新 block 吗？
        while not self.block_manager.can_append(seq):
            if self.running:
                self.preempt(self.running.pop())  # 显存不够 → 踢一个出去
            else:
                self.preempt(seq)                 # 只剩自己 → 踢自己
                break
        else:
            seq.num_scheduled_tokens = 1               # decode: 每次 1 token
            seq.is_prefill = False
            self.block_manager.may_append(seq)          # 需要时分配新 block
            scheduled_seqs.append(seq)

    assert scheduled_seqs
    self.running.extendleft(reversed(scheduled_seqs))  # 保持 deque 顺序
    return scheduled_seqs, False                        # is_prefill = False
```

### 3.3 Token 预算示例

```
max_num_batched_tokens = 16384

seq1: prompt=4000 tokens → 预算: 4000
seq2: prompt=8000 tokens → 预算: 4000+8000 = 12000
seq3: prompt=5000 tokens → 预算: 12000+5000 = 17000 > 16384
                             → seq3 拒绝，留在 waiting

结果: 这个 step prefill seq1 和 seq2，下个 step 再 prefill seq3
```

### 3.4 Chunked Prefill

**问题从哪里来**：一个长 prompt 若在单次迭代中完整 Prefill，正在生成的其他请求要等它结束才能进行下一轮 Decode，流式输出可能出现明显停顿。Chunked Prefill 将同一 prompt 的新 token 分配到多个调度轮次：每轮只计算当前片段，把该片段的 K/V 保存在 Cache；后续片段读到此前全部可见的历史。最后一个片段完成，才从末位置 logits 采样第一个输出 token。它改变执行次序，不改变因果注意力的语义。

![10 个 Chunk 的输入、KV Cache 与 Attention shape](../diagrams/chunked_prefill.svg)

#### 从 shape 推到状态流

设总 prompt 长 `S`，本轮开始前已处理 `P` 个 token，本轮处理 `C` 个。单层的逻辑形状为：

```text
新输入 ids [B,C] → hidden [B,C,H]
Q [B,h_q,C,d]；新 K/V 各 [B,h_kv,C,d]
历史 K/V 各 [B,h_kv,P,d]
当前 Query 可见的 K/V 长度 P+C
概念 scores [B,h_q,C,P+C] → Attention 输出 [B,C,h_q*d]
```

当前块第 `i` 个 Query 只能看见历史 `P` 个位置和当前块中不晚于 `i` 的位置。实际 FlashAttention 可用 tile 在片上计算，不需要把完整 scores 写入 HBM。执行路径是 `HBM 权重与历史 KV → 片上 tile → QKᵀ/softmax/AV → 新 KV 写入设备 Cache → 更新已处理长度`。物理 Cache 可以分页，但逻辑位置、position id 和因果 mask 必须连续。这里以 `h_q*d=H` 的常见形式描述 Attention 输出；若模型的 Q 投影宽度不等于 `H`，应以实际 O 投影输入维为准。

例如 `S=8192,C=2048,B=1`：

| 轮次 | 新输入位置 | 先前已处理 `P` | 本轮 Q | 可见 K/V 长度 |
| --- | --- | ---: | --- | ---: |
| 1 | `0…2047` | 0 | `[1,h_q,2048,d]` | 2048 |
| 2 | `2048…4095` | 2048 | `[1,h_q,2048,d]` | 4096 |
| 3 | `4096…6143` | 4096 | `[1,h_q,2048,d]` | 6144 |
| 4 | `6144…8191` | 6144 | `[1,h_q,2048,d]` | 8192 |

中间块没有可交付的首 token；最后一块完成后才能从 `[B,V]` 的末位置 logits 采样。分块仍要完成因果注意力的全部有效配对：`1+2+…+S = S(S+1)/2`。总配对数不会因切块下降，反而可能多出调度、kernel 启动和历史 KV 重读。FlashAttention 减少 scores 中间矩阵的外存流量，是另一种优化，不能算成切块直接省掉的 FLOPs。

#### nano-vLLM 的具体调度语义

对照 [`scheduler.py`](nano-vllm/nanovllm/engine/scheduler.py) 的 `schedule()` 和 `postprocess()`：

```
seq_X: prompt=20000 tokens, block_size=256

Step 1: num_batched_tokens=0, budget=16384
  → num_scheduled_tokens = min(20000, 16384) = 16384
  → num_cached_tokens = 16384 < num_tokens=20000
  → 留在 waiting，状态不变

Step 2: num_cached_tokens=16384, 剩余 3616
  → num_scheduled_tokens = min(3616, budget) = 3616
  → num_cached_tokens = 20000 == num_tokens
  → 转到 RUNNING
```

`max_num_batched_tokens` 限制单轮计划处理的 token 数，不是 prompt 总长度上限。若某实现**先安排 Decode**，预算为 4096 且 32 条请求各 Decode 一个 token，则理论上最多剩 `4096−32=4064` 个 token 给 Prefill；仍需检查 KV 空间、最大请求数和多模态约束。[vLLM 的调度配置](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/)把这些预算分别列出。

**本仓库 nano-vLLM 与生产 vLLM 的区别**：nano-vLLM 的 `schedule()` 先尝试 waiting 队列中的 Prefill；只要本轮有 Prefill，就 `return scheduled_seqs, True`，不在同一批次加入 Decode。它能切长 Prefill，但不能用上述“32 条 Decode + 剩余 Prefill”直接描述**这份代码**。生产 vLLM 的具体混批和优先级依版本及配置而定，需对照[当前 V1 Scheduler](https://docs.vllm.ai/en/stable/api/vllm/v1/core/sched/scheduler/)；旧版 vLLM 的[性能说明](https://docs.vllm.ai/en/v0.5.0/models/performance.html)展示了 Decode 优先、剩余预算调度 Prefill 的策略。

**为什么此 nano-vLLM 实现只有第一个 seq 可被切块？**

```
if remaining < num_tokens and scheduled_seqs:
    break
# 本轮已有其他 Prefill 时，不再切下一条请求；把它留在 waiting
```

这是一条简化实现的调度约束，不是 Chunked Prefill 的数学要求。`postprocess()` 会增加 `num_cached_tokens`；若 prompt 还没处理完，跳过 `append_token()`，因此中间块不会产生首个输出 token。

**性能取舍**：单轮预算较小通常给其他请求更多调度机会，可能改善 TPOT/ITL 尾延迟，但长 prompt 要经历更多轮，TTFT 及启动开销可能增加；预算较大则可能更快完成 Prefill，同时造成较长的连续占用。方向取决于负载和具体调度器，应同时报告 TTFT、TPOT/ITL P95、整机 tokens/s、KV 占用与抢占次数。

**最小正确性实验**：固定权重、prompt、dtype、position id 与采样参数，比较一次性 Prefill 和分块 Prefill 的末位置 logits，允许合理浮点容差；再检查每轮 `[P,P+C)` 的 KV 写入位置、Cache 长度与因果 mask。仅比较最终文本会把采样随机性混入判断。

**思考题**：① 若 `S=8192` 切成四块，每块的概念 score 形状分别是什么？② 为什么总 QK 配对数不变，但总耗时仍可能增加？③ 若已有 32 条 Decode，本仓库 nano-vLLM 会在同一批次安排它们和新 Prefill 吗？指出源码中的返回位置。

### 3.5 抢占机制 Preempt

```python
def preempt(self, seq):
    seq.status = SequenceStatus.WAITING
    seq.is_prefill = True
    self.block_manager.deallocate(seq)   # 释放 KV Cache
    self.waiting.appendleft(seq)          # 优先级最高：插队到队首
```

**触发条件**：decode 时显存不够分配 KV Cache block → 从 running 队尾踢人。

**为什么从队尾踢？** 队尾的是最早的请求（最接近结束），释放的 KV Cache 最多。而且已经生成了很多 token → 重新 prefill 代价大 → 不优先踢队尾 → 但从队尾踢能释放更多显存。

**实际逻辑**：代码中 `self.running.pop()` 从右侧 pop → 队尾被踢。

---

## 四、LLMEngine — 引擎入口

源码：`nano-vllm/nanovllm/engine/llm_engine.py`

### 4.1 架构

```python
class LLMEngine:
    def __init__(self, model, **kwargs):
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.scheduler = Scheduler(config)        # 调度器
        self.model_runner = ModelRunner(config)   # 模型执行器（下下节课）
        # 多卡时启动额外进程（TP）
```

### 4.2 add_request — 提交请求

```python
def add_request(self, prompt, sampling_params):
    if isinstance(prompt, str):
        prompt = self.tokenizer.encode(prompt)   # tokenize
    seq = Sequence(prompt, sampling_params)       # 创建 Sequence
    self.scheduler.add(seq)                       # 加入 waiting 队列
```

### 4.3 step — 一次推理步

```python
def step(self):
    # 1. 调度：决定这个 step 处理哪些 seq
    seqs, is_prefill = self.scheduler.schedule()

    # 2. 执行：模型 forward
    token_ids = self.model_runner.call("run", seqs, is_prefill)

    # 3. 后处理：更新 Sequence 状态
    self.scheduler.postprocess(seqs, token_ids, is_prefill)

    # 4. 返回已完成的 seq 的 token
    outputs = [(seq.seq_id, seq.completion_token_ids)
               for seq in seqs if seq.is_finished]
    return outputs, num_tokens
```

### 4.4 generate — 完整的生成循环

```python
def generate(self, prompts, sampling_params, use_tqdm=True):
    # 提交所有请求
    for prompt, sp in zip(prompts, sampling_params):
        self.add_request(prompt, sp)

    outputs = {}
    while not self.is_finished():
        t = perf_counter()
        output, num_tokens = self.step()

        # 统计 throughput
        if num_tokens > 0:
            prefill_throughput = num_tokens / (perf_counter() - t)
        else:
            decode_throughput = -num_tokens / (perf_counter() - t)

        # 收集完成的输出
        for seq_id, token_ids in output:
            outputs[seq_id] = token_ids
            pbar.update(1)

    # 按 seq_id 排序返回
    outputs = [outputs[i] for i in sorted(outputs.keys())]
    outputs = [{"text": self.tokenizer.decode(ids), "token_ids": ids}
               for ids in outputs]
    return outputs
```

**`num_tokens > 0` 判断 prefill vs decode**：

```python
# schedule() 返回时:
# prefill: num_tokens = sum(num_scheduled_tokens)  → 正值
# decode:  num_tokens = -len(seqs)                 → 负值

# 用正负号区分阶段：prefill 统计 token throughput，decode 统计 seq throughput
```

---

## 五、白话总结

```
Scheduler = 一个餐厅的排号系统

waiting = 门口排队（prompt 还没处理完）
running = 正在用餐的桌子（正在 decode）

每个 step:
  1. 从 waiting 里叫号 prefill
     → 要算 token 预算 = 厨房每轮最多备多少菜
     → 大菜（长 prompt）可能分两次做（chunked prefill）
     → prefill 完的客人移到 running

  2. waiting 空了 → 给每桌上一个菜（decode 1 token）
     → 每桌只要一个菜 → 可以同时上很多桌（batch 合并）
     → 桌子不够 → 把离吃完最远的客人请回门口（preempt）
     → 吃完了 → 收桌子（deallocate）
```

---

## 六、与推理工具链工作的关联

| 关联方向 | 具体场景 |
|---|---|
| **推理工具链** | Continuous batching 是 vLLM 相比传统推理框架的核心创新。你们的定制版是否实现了调度器？ |
| **TCIM Runtime** | 你们目前 `.hmm` 的 prefill/decode 分开编译 + 固定 shape → 不支持 dynamic batch → 无法做 continuous batching |
| **HAL** | PagedAttention 需要 KV Cache 分页 → BlockManager 管理 → HAL 需要支持非连续的内存访问（block_table 映射） |

---

## 七、思考题

1. **为什么 prefill 优先于 decode？如果反过来会怎样？**
   - 提示：prefill 是新请求的"入场券"，不做 prefill 就没法 decode

**参考解析：** **Prefill 优先的原因与边界。**新请求的首 token 延迟依赖 Prompt 处理，尽早推进 Prefill 可降低 TTFT；但大 Prefill 若独占设备，会推迟在途请求 Decode、拉高 TPOT，因此实践中常配合 chunked prefill、配额和公平调度。若一律 Decode 优先，新请求可能饥饿，TTFT 不受控。


2. **Chunked prefill 的 `first seq only` 限制为什么存在？如果允许多个 seq 同时 chunked，会有什么问题？**

**参考解析：** **多个 chunked seq。**一个批次内同时插入多个长 Prefill chunk 会使 KV 页申请、position 和输出映射更复杂，且有更高峰值内存；`first seq only` 是该实现简化调度/内核元数据的约束，不是 Attention 数学上禁止多序列 Prefill。支持后需验证每条序列的 block table 和预算扣减独立。


3. **preempt 为什么从 running 队尾踢人，而不是队首？**
   - 提示：队首是最新加入的 seq，prompt tokens 少 → KV Cache 少 → 抢占比小

**参考解析：** **尾部 preempt。**Running 队尾通常是最近进入/进度较少的请求，逐出它对已经运行较久请求的完成时间影响较小，也便于保持队首连续执行；但是否最优依赖调度策略，饥饿与公平性要另行处理。


4. **你们的 TCIM Runtime 如果要支持 continuous batching，需要哪些改动？**
   - 提示：动态 shape、KV Cache 分页、prefill/decode 动态切换

**参考解析：** **TCIM 适配。**需要可独立的请求/slot 状态、动态组批元数据、按请求的 KV 分配/回收、Prefill/Decode 混批可执行图或多 profile 路由、取消/抢占与恢复、异步调度和 per-request 输出索引；若图严格固定 batch/上下文，只加 Host 队列并不能实现完整 continuous batching。
