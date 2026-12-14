# 11｜Qwen3.8-27B：混合注意力与 MTP 推理

前置：本目录 01～07 的调度、Cache、Runner 与投机验证；另读[连续/分页 KV 的状态契约](../../03_Cache管理专项/02_从全量重算到分页KV_状态契约.md)。本篇把已有的纯 Transformer 推理概念迁移到 Qwen3.8-27B，**不把 nano-vLLM 的 Qwen3 模型代码误认成 Qwen3.8 实现**。

![Qwen3.8 混合 decoder 的 shape 流转图](../diagrams/qwen38.svg)

![Gated DeltaNet 投影和循环状态的概念 shape 流转图](../diagrams/deltanet.svg)

![Gated Attention 的 Q/K/V 与 score shape](../diagrams/attention.svg)

![MTP 候选、验证与提交的 shape 流转图](../diagrams/mtp.svg)

## 1. 先核对模型真实结构

[官方 Qwen3.8-27B 模型卡](https://huggingface.co/Qwen/Qwen3.8-27B)给出的语言模型为 27B 参数、`H=5120`、64 层，层序列是 `16 × (3 × Gated DeltaNet+FFN → 1 × Gated Attention+FFN)`；也就是 48 个线性注意力层和 16 个 gated attention 层。输出词表填充到 `V=248320`，FFN intermediate 为 `I=17408`。模型同时具有视觉编码器和原生 MTP 训练。下表仅表达**语言 decoder**的推理 shape，不含图像 patch 数量的动态变化。

| 阶段 | 输入 → 输出 | 状态/代价重点 |
| --- | --- | --- |
| Token embedding | `ids [B,T] → hidden [B,T,5120]` | Prefill `T=S`；普通 Decode `T=1` |
| Gated DeltaNet 层 | `[B,T,5120] → [B,T,5120]` | 线性注意力使用固定大小的循环状态；不应当按完整 `[T,T]` softmax 矩阵计数 |
| Gated Attention 层 | Q `[B,T,24,256]`，K/V 各 `[B,T,4,256]`，输出回 `[B,T,5120]` | Q 投影宽度 `6144`，K/V 各 `1024`；GQA 的每组 K/V 对应 6 个 Q heads |
| LM Head | `[B,T,5120] → logits [B,T,248320]` | 生成时取最后位置 `[B,248320]` |

Gated attention 的概念 score shape 是 `[B,24,T,L]`；单 token Decode 是 `[B,24,1,L]`。注意 `24×256=6144` **不等于** hidden size 5120，说明不能拿 `H/n_q` 猜 head dim；实际要读配置与投影权重。DeltaNet 的内部状态布局依实现而定，本文只保证对外的 `[B,T,H]` 契约。[LLMs-from-scratch 的 Gated DeltaNet 讲解](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/08_deltanet)可用于学习固定状态与 full attention 的差异，但它不是这个 checkpoint 的逐行实现。

## 2. 两种状态都要跟随已提交前缀

普通 GQA 层保存历史 K/V；DeltaNet 层保存循环状态。两类状态服务同一条 token 前缀。Prefill 后应记录每层的已处理长度、Attention KV 长度、DeltaNet 状态快照或等价的提交边界；Decode 每输入一个 token，状态只前进该 token 对应的位置。

**工程推论**：MTP 验证阶段若计算了后来被拒绝的候选，状态必须回到已接受前缀。对 full attention 要检查 KV 写入/回滚；对 DeltaNet 要检查循环状态提交/恢复。具体 Runtime 可能采用暂存、重算或独立 buffer，不能仅凭张量形状判断它已经正确回滚。用相同前缀的 MTP 开/关 logits 与后续 token 作为验收证据。

## 3. MTP 的一次验证怎么读 shape

[vLLM 的 MTP 说明](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/mtp/)描述了“原生 MTP head 生成候选 → Target 一次验证多个位置”的模式。设 Draft 提出 `K` 个 token：候选 ids 可记为 `[B,K]`；Target 验证输入和 logits 的位置数依框架是否包含 bonus 位置而定，常见记账为 `[B,K+1,V]`。只提交从第一个候选开始**连续接受**的前缀，拒绝位置之后的候选不得残留在状态中。全部接受时还可能从 bonus 位置获得一个额外 token。

应分别记录 `K`、每轮接受数 `a`、Target 验证次数、Draft 耗时、Target 耗时、采样/回滚耗时和真正输出的 token 数。`K` 增大不自动提高吞吐：接受率、验证长度、状态处理和跨设备通信都会改变净收益。[性能记账专题](../../07_性能Debug/04_MTP有效算力与吞吐口径.md)提供四芯 TOPS 的计算口径。

## 4. 对照源码与验收任务

1. 用官方 config/权重清单核对 64 层的顺序、Q/K/V 投影维度、LM head、MTP head 的存在；把**实测版本**记录下来。
2. 分别跑文本 Prefill、普通 Decode、MTP 验证；保存每一阶段输入 token 数、position ids、各类状态长度与 Target logits shape。
3. 构造“全部接受、首个拒绝、中间拒绝”三种情况，比较提交后的下一轮 logits 与从同一已提交前缀重新运行的结果；先定位首个差异层，再定位状态或算子。
4. 多模态输入另列 Vision Encoder 与 projector，最终送入语言 decoder 的 hidden 必须是 `[B,T,5120]`。不要把图像 patch 的计算量直接套入文本 token 的 `2×参数量` 粗估。

## 5. 混合层的计算与存储如何记账

纯 softmax Attention 在单 token Decode 时，对 16 个 gated attention 层的历史读取下界可先按每层 `2×B×L×4×256×b` 字节估算；取 `B=1,L=2048,b=2`，是 **8 MiB/层**，16 层约 **128 MiB/步**的逻辑 K/V 读取。真实流量受分页、片上复用和精度影响。48 个 DeltaNet 层不按此公式算；它们读取和更新各自的循环状态，状态尺寸、门控与 chunk 实现必须从对应 checkpoint 的运行时核实。LM Head 单 token 主矩阵乘加约 `2×5120×248320≈2.54 GFLOPs`，也不能在“27B×2”的 Block 粗估中漏掉。

沿数据流看，文本 hidden `[B,T,5120]` 逐层通过 DeltaNet 状态更新或 Gated Attention 的 KV 读取，再过 FFN；状态常在设备 HBM，kernel 将所需 tile 搬入片上存储。MTP 的候选 `[B,K]` 送 Target 验证后，暂态只在已接受的连续前缀上提交。旧的纯 Transformer 引擎如果只实现 KV 的回滚，即使 16 个 attention 层正确，也可能留下 48 个 DeltaNet 层的错误状态。工程上可用临时 buffer、状态快照或重算，但需用首个拒绝位置后的 Target logits 验证。

```python
def mixed_state_budget(batch, context, kv_heads=4, head_dim=256,
                       gated_layers=16, bytes_per_element=2):
    # 只统计 gated attention 的逻辑历史 K/V；DeltaNet 状态另记
    per_layer = 2 * batch * context * kv_heads * head_dim * bytes_per_element
    return per_layer, gated_layers * per_layer

print(mixed_state_budget(1, 2048))
```

**思考题**：① 为什么 `H=5120` 不能用于把 `24×256` 的 Q 宽度替换掉？② MTP 首候选被拒绝时，除了 K/V，DeltaNet 状态应回到哪个前缀？③ 四芯有效 TOPS 很低时，如何用权重读取、状态读取、芯间通信和采样耗时区分瓶颈？

1. `H=5120` 是 residual stream 的隐藏宽度；`24×256=6144` 是 Q 投影输出宽度，两个轴承担不同角色。Attention 输出经 `o_proj` 才回到 H，不能为方便计算把模型配置中的投影宽度改写为隐藏宽度。
2. 首候选拒绝时应恢复到 Verify 之前已经提交的前缀：不仅回退 K/V，也回退 DeltaNet 的 recurrent/conv 状态、写指针和 position。按接受长度 0 来提交，不能保留被拒 token 的状态。
3. 分别测有效权重读取字节、KV/recurrent 状态读取字节、芯间通信时间和采样/Host 同步时间；按 `字节/实测带宽` 与 kernel/墙钟占比判断。若权重或状态读取占主导，是访存限制；all-reduce/all-to-all 主导是通信限制；若设备空转而采样/同步大，是调度或搬运限制。
