# 03｜KV Cache 管理技术演进：从分页到模型与存储协同

前置：[MHA/MQA/GQA 与 KV Cache](01_MHA_MQA_GQA与KVCache.md) → [连续与分页 KV 的状态契约](02_从全量重算到分页KV_状态契约.md)。本页按**论文首次公开或产品公开发布**的时间排列；论文发表时间不等于开源项目首次出现时间。只讨论推理中的 KV 分配、复用、迁移和选择。

## 1. 时间线

| 时间 | 工作 | 要解决的下一层瓶颈 | 核心办法与适用范围 |
| --- | --- | --- | --- |
| 2023.09 | [PagedAttention / vLLM](https://arxiv.org/abs/2309.06180) | 连续分配导致 KV 显存碎片与浪费 | 逻辑 block 到物理 block 的映射、按需分配；论文已支持请求内及请求间的 block 共享，但尚未将相同 prompt 的自动匹配作为完整功能。 |
| 2023.10 | [CacheGen](https://arxiv.org/abs/2310.07240) | 可复用的长上下文 KV 从存储传输仍然慢 | 压缩、分块编码与流式传输 KV；关注传输字节数与带宽变化，不是 Attention 的 KV 筛选算法。 |
| 2024.03 | [vLLM Automatic Prefix Caching](https://github.com/vllm-project/vllm/issues/3155) | 多请求重复计算相同 prompt 前缀 | 以内容标识可复用的完整前缀 block，跳过重复 Prefill；v0.4.0 的发布追踪将其列为新功能。常规单实例实现的命中仍受本地 KV 容量约束。 |
| 2024.05 | [CacheBlend](https://arxiv.org/abs/2405.16444) | RAG 中多个已缓存文档块并非同一个连续前缀 | 选择性重算部分 token 的 KV，修复直接拼接不同上下文 KV 时缺失的跨块注意力。 |
| 2024.06 | [InfiniGen](https://arxiv.org/abs/2406.19707) | Decode 长上下文从 CPU 回载完整 KV 的 PCIe 开销 | 根据当前 Query 预测并预取需要的 KV；重点是**单请求 Decode 的 CPU offload**，不是磁盘中的跨请求前缀复用。 |
| 2024.06 | [Mooncake](https://arxiv.org/abs/2407.00079) | Prefix KV 需要跨实例复用，Prefill/Decode 资源难以独立调度 | KVCache 中心的分离式服务、跨节点传输和缓存感知调度；论文首次公开在 2024 年 6 月。不能把所有 GPU→CPU→SSD→Remote 层级都当作该论文的固定数据路径。 |
| 2025.02 | [IMPRESS](https://www.usenix.org/system/files/fast25-chen-weijian-impress.pdf) | 前缀 KV 落盘后，完整 SSD 回载可吞掉 TTFT 收益 | GPU/CPU/SSD 三层存储；用 probe heads 找本次 Query 的重要前缀 KV，再以重排和重要性分数降低 I/O 与缓存浪费。 |
| 2025.03 | [NVIDIA Dynamo](https://developer.nvidia.com/blog/introducing-nvidia-dynamo-a-low-latency-distributed-inference-framework-for-scaling-reasoning-ai-models/) | 分离式服务中请求路由与 KV 位置脱节 | KV 感知路由、分布式 KV 管理和 NIXL 传输；面向多实例的部署与调度。 |
| 2025.08 | [Strata](https://arxiv.org/abs/2508.18572) | 长上下文回载时，分页布局造成碎片 I/O，调度未计加载时间 | GPU 辅助 I/O、CPU/GPU 布局解耦和缓存感知调度；侧重加载效率。 |
| 2025.10 | [LMCache 系统论文](https://arxiv.org/abs/2510.09665) | KV 外置、共享与跨引擎集成需要独立缓存层 | 批量搬运、计算与 I/O 流水、连接器和控制接口；**2025.10 是论文公开时间，不是项目诞生日期**。多引擎能力应按实际版本核对。 |
| 2026.02 | [DualPath](https://arxiv.org/abs/2602.21548) | Agent 多轮回载压满 Prefill 节点的存储网络接口 | 在存储→Prefill 外增加存储→Decode→Prefill 路径，利用 Decode 侧的闲置 I/O 带宽。 |
| 2026.05 | [Tutti](https://arxiv.org/abs/2605.03375) | SSD 后备 KV 仍使 GPU 等 I/O | GPU 原生对象、异步直接 I/O 和利用计算空隙的调度，降低加载停顿。 |
| 2026.12 | [MFlashKV](https://arxiv.org/abs/2612.09588) | 稀疏 Attention 的 KV 块选择与 SSD 页读取不匹配 | 模型提前预测块、存储数据布局及 GPU 发起的 SSD 访问协同设计；依赖特定模型和存储路径，不能直接套到任意 dense 模型。 |

> 时间线并非单一路线的版本升级。PagedAttention/Prefix Caching 解决**分配与精确复用**；CacheGen/Strata/Tutti 解决**搬运效率**；Mooncake/Dynamo/DualPath 解决**跨节点位置与调度**；InfiniGen/IMPRESS/MFlashKV 解决**加载或计算哪些 KV**，代价是额外的选择逻辑或模型约束。

## 2. 从字节数看技术为何继续演进

普通 Transformer 的单层、单请求、长度 `L` 的逻辑 KV 大小约为 `2·L·h_kv·d·b` 字节，其中 `b` 是每个元素的字节数。`N` 层、`R` 条互不共享的请求，粗略上界变为 `2·N·R·L·h_kv·d·b`。PagedAttention 减少的是**分配浪费**；Prefix Caching 避免重复前缀的**计算和重复存储**；当工作集超过 GPU 容量，分层存储又引入 `加载字节数 / 有效链路带宽 + I/O 固定延迟`。因此“Cache 命中”不保证 TTFT 更低：若回载比重算还慢，命中也可能不划算。

示例：`N=32,L=4096,h_kv=8,d=128,b=2`，单请求完整 KV 约 `512 MiB`。若在纯教学模型中只保留重要 token 的 25%，理论有效载荷可降到约 `128 MiB`；实际 SSD 读取还取决于 chunk 粒度和重要 KV 是否集中，不能直接声称 I/O 下降 4 倍。CacheGen 是压缩字节，IMPRESS 是选择 token，二者不应混为同一手段。

## 3. 最容易混淆的正确性边界

**完整前缀命中**在模型、token ids、位置、权重、Cache 布局等条件一致时，目标是复用与重算得到同一语义；有浮点执行差异时用 logits 容差验收。**重要 KV 选择**会让部分历史 token 不再参与 Attention，是有意改变可见上下文的近似方法；需要单独评估任务质量。**CacheBlend 的选择性重算**则针对非连续片段拼接带来的上下文依赖问题。三者的“复用”不能用同一个命中率解释。

IMPRESS 尤其要分清：它面向**跨请求共享前缀的 Prefill / TTFT**，在 SSD 上保留前缀 KV，按本次 Query 选择加载；InfiniGen 主要面向**单请求长上下文 Decode 的 CPU→GPU 回载**。论文报告的最高加速比只对其模型、数据集、硬件和保留率设置成立，迁移到 GQA、MLA 或混合注意力模型时要重新验证 head 间重要性相似度与状态 ABI。

## 4. 一张决策表与思考题

| 现场现象 | 先检查 | 对应研究方向 |
| --- | --- | --- |
| GPU KV 空间浪费、并发上不去 | block 利用率、碎片、抢占 | PagedAttention |
| 相同系统提示词仍反复 Prefill | 前缀 hash、命中 block、位置语义 | Prefix Caching |
| 命中了远端 KV，但 TTFT 仍慢 | SSD/网络/PCIe 字节、回载与重算耗时 | CacheGen、IMPRESS、Strata、Tutti |
| 多实例有 KV 却仍重复算 | KV 位置索引、路由、跨实例传输 | Mooncake、Dynamo、LMCache、DualPath |
| 长 Decode 被历史 KV 读取拖慢 | 每步读取字节、选择质量、head 差异 | InfiniGen、稀疏 Attention 类方法 |

**思考题**：① 若 SSD 回载 512 MiB、实际有效带宽 4 GiB/s，忽略固定延迟至少需多久？与重算 Prefill 的时间如何比较？② 为什么 IMPRESS 的 25% token 保留率不能直接推出 SSD I/O 只剩 25%？③ 对同一请求，Prefix Caching、InfiniGen 和 IMPRESS 分别在哪个阶段发挥作用，哪一种可能改变原模型的 Attention 结果？

