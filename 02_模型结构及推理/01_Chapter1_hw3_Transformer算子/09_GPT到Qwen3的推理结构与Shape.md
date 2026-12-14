# 09｜从教材 GPT 到 Qwen3：推理结构与 shape 对照

先读本目录的 01～08。本篇把 [LLMs-from-scratch 的 GPTModel](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/ch04.py) 与仓库中的 [nano-vLLM Qwen3 实现](../04_Chapter5_hw7_推理引擎/nano-vllm/nanovllm/models/qwen3.py) 放在同一张 shape 表里。它是**结构对照**，不是说两套权重或位置编码可以直接互换。

![Transformer Block 的 shape 流转图](../diagrams/block.svg)

![Q/K/V 的 shape 流转图](../diagrams/qkv.svg)

## 1. 先固定共同的输入输出契约

设 batch 为 `B`、本轮 token 数为 `T`、隐藏宽度为 `H`、词表大小为 `V`。两类自回归模型都把 `input_ids [B,T]` 变成隐藏状态 `[B,T,H]`，堆叠 decoder block，最后得到 `logits [B,T,V]`；生成下一个 token 只取 `logits[:, -1, :] → [B,V]`。带 KV Cache 的 Decode 通常只送入本轮新 token，故 `T=1`；历史信息留在状态中。

| 位置 | 教材 GPTModel | nano-vLLM Qwen3 | shape 核对点 |
| --- | --- | --- | --- |
| Token 表示 | Token embedding + 可学习的绝对位置 embedding | Token embedding；位置信息在 Q/K 上由 RoPE 注入 | 两者进入 Block 前都是 `[B,T,H]` |
| Norm | LayerNorm | RMSNorm，部分结构还对 Q/K 做 Norm | Norm 前后仍是 `[B,T,H]`；Q/K Norm 不改变 head shape |
| 注意力 | 教材 MHA，每个 Q head 对应一个 K/V head | GQA：`n_q` 个 Q head 共享 `n_kv` 组 K/V | Q `[B,T,n_q,d]`，K/V `[B,T,n_kv,d]` |
| MLP | GELU FFN | SwiGLU gate/up/down | 中间宽度分别依模型配置，输出回 `[B,T,H]` |
| 输出 | Final Norm + LM head | Final Norm + LM head | `[B,T,V]` |

这里的 `d` 是 attention head 宽度。不要直接令 `H=n_q×d` 对所有模型都成立：Qwen3 的投影宽度由实现和配置决定，应以实际 `q_size/kv_size`、output projection 的输入维为准。尤其在后续 Qwen3.8 的混合架构中，`H=5120` 而 gated attention 的 Q 投影宽度为 `24×256=6144`。

## 2. 对照一层 Attention，而不是只看类名

教材 MHA 计算 $S=QK^{\mathsf T}/\sqrt{d}$，再经过 mask、softmax 和 $AV$；Qwen3 的 GQA 仍做这个数学操作，只是 `n_kv<n_q`，每组 K/V 被多个 Q head 共享。Prefill 的 scores 是 `[B,n_q,T,T]` 的概念形状；带 Cache 的单 token Decode 则是 `[B,n_q,1,L]`，其中 `L` 是可见历史长度。FlashAttention 可以避免把完整 score 矩阵写到外存，**不会改变 Attention 的输入输出契约**。

这里 $S$ 是缩放后的分数，$Q,K,V$ 分别是查询、键和值，$d$ 是每头的查询宽度。$A$ 表示应用掩码并沿键位置做 softmax 后的权重。

RoPE 只旋转 Q/K，不改张量 shape；位置 id 在 Prefill/Decode 交界必须连续。教材 GPT 的绝对位置 embedding 是加到 token 表示上的，因此不能把两者的 checkpoint 参数仅凭名称对应起来。结构变化涉及权重映射、位置语义和精度验证。

## 3. 用两套源码做同一张检查表

1. 在 GPTModel 与 Qwen3 的模型定义中找 embedding、Block 列表、final norm、LM head，记录实际 `H,V,L_layers`。
2. 找一层 Q/K/V 与 MLP 的权重 shape，分别写出输入 `[B,T,H]` 到输出的变化；标明该实现如何存储权重矩阵（PyTorch `Linear.weight` 常为 `[out,in]`）。
3. 用相同的 `B=1,T=4` 画 Prefill shape；再用 `T=1,L=4` 画缓存 Decode shape。比较的是**shape 与状态语义**，不是两个不同模型的 logits 数值。
4. 加载 checkpoint 时核对键名、转置、tie embedding 与 LM head、Norm 类型和 RoPE 参数；其中任一项不匹配都不能用“能运行”代替精度验收。

下一步读[从全量重算到分页 KV Cache](../../03_Cache管理专项/02_从全量重算到分页KV_状态契约.md)，将这张静态结构图变成逐 token 的状态流。

## 4. 为什么从教材 GPT 走向 GQA 与 RoPE

教材 MHA 让每个 Q head 保存一组 K/V，容易从 `QKᵀ` 公式理解，但长上下文 Decode 每一步要反复读历史 K/V。设每层 `n_q=32,d=128,L=2048`，FP16 缓存 K/V 的逻辑容量为 $2Ln_{\mathrm{kv}}d\,b$；代入 $L=2048$、$n_{\mathrm{kv}}=32$、$d=128$、$b=2$ Byte，得到 **32 MiB**；改为 $n_{\mathrm{kv}}=8$ 的 GQA 时是 **8 MiB**。这只是该层的逻辑缓存量，未计 block 对齐和多请求共享。Q head 仍有 32 个，Attention 的 score 概念形状仍是 `[B,32,1,L]`；省下的是 K/V 存储和相关投影、访存。RoPE 则使位置进入 Q/K 的旋转坐标，要求缓存中旧 K 与新 Q 使用连续的绝对 position id。两种变化解决的问题不同。

容量按单请求、单层计算。因子 2 对应 K 和 V，$L$ 是缓存长度，$n_{\mathrm{kv}}$ 是 KV 头数，$d$ 是每头宽度，$b$ 是每个元素占用的字节数。

沿真实推理数据流看：`token id → embedding [B,T,H] → Q/K/V 投影 → K/V 写入 HBM Cache → Attention kernel 按 block 映射把历史 K/V tile 读入片上存储 → QKᵀ、softmax、AV → O 投影 [B,T,H] → LM head [B,T,V]`。教材的整段重算不跨轮保存 K/V；生产引擎把缓存所有权、请求长度和物理位置交给 Scheduler/Runner 管理。必须用相同前缀的原始 logits 对齐，不能只看生成文本。

```python
def mha_gqa_kv_bytes(batch, length, kv_heads, head_dim, bytes_per_element=2):
    # 一层逻辑缓存；实际分配量还受分页 block 和对齐影响
    return 2 * batch * length * kv_heads * head_dim * bytes_per_element

for kv_heads in (32, 8):
    print(kv_heads, mha_gqa_kv_bytes(1, 2048, kv_heads, 128) / 2**20, "MiB")
```

**思考题**：① 将 `n_kv` 从 32 降至 8 后，为什么不能把 QKᵀ 的 FLOPs 也直接除以 4？② 如果 Decode 第一个位置的 logits 对齐，第二个位置分叉，应先对照哪几个状态量？③ GPT 的绝对位置 embedding 权重能否通过复制变成 RoPE 参数？从计算路径解释。

1. `n_kv:32→8` 降低 KV 投影和 Cache 容量；QKᵀ 仍由全部 Q 头分别与所映射的 K 头做内积。若 Q 头数不变，算术量不按 `n_kv` 直接除以 4，尽管 K 的物理读取可能降低。
2. 首位置 logits 对齐、第二位置分叉时，先比较生成的第一个 token ID、第二步输入 token 与 position、mask、Target/Draft KV 内容及 cache 写指针；再看 RoPE、归一化、采样状态。输入或状态先分叉时，不能直接归因于第二步算子精度。
3. 不能。GPT 的绝对位置 embedding 是加到 hidden 上的可学习向量；RoPE 是依位置对 Q/K 各二维对子空间旋转，使点积带相对位置结构。两个计算路径不同，复制一组参数既不能生成位置旋转矩阵，也不保证注意力 logits 等价。
