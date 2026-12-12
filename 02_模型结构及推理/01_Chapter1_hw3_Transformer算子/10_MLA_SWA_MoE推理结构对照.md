# 10｜MLA、SWA、MoE：三种推理结构变化

前置：[Q/K/V 与 Attention shape](03_QKV与AttentionShape.md)、[标准 Attention](04_Attention.md)、[Transformer Block](08_TransformerBlock.md)。[LLMs-from-scratch 第 4 章扩展](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04)分别提供 [MLA](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/05_mla)、[SWA](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/06_swa)、[MoE](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/07_moe) 的教学实现。本篇只讨论它们如何改变**推理时的张量、状态与算量**，不涉及训练方法。

## 1. MLA：缓存低维 latent，而非完整 K/V

![MLA 的 KV 压缩与恢复 shape 流转图](../diagrams/mla.svg)

标准 MHA/GQA 按 token 缓存 K/V：逻辑形状是 K/V 各 `[B,n_kv,L,d]`。MLA 把某些 K/V 信息先下投影成低维 `c_kv [B,L,r]`，缓存 latent；使用时通过上投影或权重吸收完成注意力。`r` 是 latent 宽度，不能与 `n_kv×d` 混为一谈。具体模型还可能把位置相关的 Key 部分单独存储；**不能仅凭这张概念图推导某 checkpoint 的精确缓存字节数**。

验收要点：记录每 token 实际缓存的 latent/位置分支字节数、投影矩阵 shape、Attention 输出 `[B,T,H]`。把 MLA 的“压缩维度”与 GQA 的“减少 KV head 数”区分开；二者节省内存的机制不同。

## 2. SWA：限制每个 Query 可见的历史范围

![SWA 单 token Decode 的窗口和 score shape 流转图](../diagrams/swa.svg)

设窗口宽 `W`、可见历史长 `L`。单 token Decode 的 Q 是 `[B,n_q,1,d]`，局部 Attention 概念 score 是 `[B,n_q,1,min(L,W)]`；超出窗口的旧 token 对该层不可见。Prefill 时**每个 Query 的窗口位置不同**，不能把整段简单裁成同一个长度 `W` 的 K/V 张量。滑窗层可限制自己保存的 KV 历史，但模型中若同时有全局 Attention 层，该层仍需自己的历史；不要把一个层的裁剪规则应用到所有层。

验收要点：对边界位置 `W-1、W、W+1` 测可见 key 集合、因果 mask 和 position id。窗口影响可见性，position id 仍代表原序列位置。

## 3. MoE：注意力之后，只有部分 FFN 专家被激活

![MoE 路由和专家输出的 shape 流转图](../diagrams/moe.svg)

MoE 改的是 Block 的 FFN 支路，不是把 Attention 的 Q/K/V 换掉。Router 对 hidden `[B,T,H]` 给出 `E` 个专家分数 `[B,T,E]`，每个 token 选 `k` 个专家 `[B,T,k]`，组合后仍输出 `[B,T,H]`。总参数量包含所有专家，但一次请求的主要 FFN 计算量取决于**实际激活的专家**、token 分布和共享专家规则；不要以总参数量乘 2 当作逐 token 精确 FLOPs。

验收要点：记录每 token 的 expert ids、每专家接收的 token 数、dispatch/combine 开销和负载不均衡；批量和跨芯专家分布会改变延迟。MoE 的状态与 Attention KV Cache 分开记账。

## 4. 对照表与练习

| 机制 | 改动位置 | 主要节省/代价 | 输出形状 |
| --- | --- | --- | --- |
| GQA | Q/K/V 的 head 共享 | 减少 KV head 与缓存字节 | Attention 后 `[B,T,H]` |
| MLA | K/V 的低秩表示 | 减少缓存维度，增加投影/重构 | Attention 后 `[B,T,H]` |
| SWA | Attention 可见窗口 | 限制局部层历史与 score 范围 | Attention 后 `[B,T,H]` |
| MoE | FFN 路由 | 每 token 稀疏激活，增加 dispatch | Block 后 `[B,T,H]` |

用 `B=1,T=1,L=2048,n_q=24,n_kv=4,d=128,W=512` 手写 GQA 和 SWA 的概念 score shape；再任选 `r=256` 写出 MLA latent cache `[B,L,r]` 的字节数，但不要遗漏该模型可能单独保存的位置分支。最后用 `E=16,k=2` 写出 Router 与被选专家 id 的 shape，解释为什么 MoE 的“总参数量”不同于“激活计算量”。

## 5. 从内存墙推到三种改造的代价

全局 Attention 的 Decode 要读随 `L` 增长的 KV。MLA 改**每个位置存什么**：若只看 latent，读取字节约为 $BLrb$，再加位置分支和实现所需的投影；与 GQA 的 $2BLn_{\mathrm{kv}}db$ 必须用同一 dtype 比。SWA 改**能读多少位置**：局部层最多读 `min(L,W)` 个位置，但窗口外的信息也不能再由该层直接读取。MoE 不直接缩短 KV：它减少的是每 token 激活 FFN 专家的计算，相应增加 router、token dispatch/combine 和专家权重调入开销。不能把三者的节省相加后称为同一块内存收益。

这里 $B$ 是批大小，$L$ 是历史长度，$r$ 是 latent 宽度，$b$ 是每个元素的字节数。$n_{\mathrm{kv}}$ 是 KV 头数，$d$ 是每头宽度，因子 2 对应 K 和 V。$W$ 是以 token 计的窗口宽度。

数据流中，MLA latent 或 SWA 的窗口 K/V 仍需从 HBM 按 tile 取到片上，再供 Attention 计算；MoE 在 Attention 输出 `[B,T,H]` 后先算 router `[B,T,E]`，按 expert id 把 token 发送给专家，算完再合并到原 token 顺序。跨设备专家使 dispatch 包含通信；当 `B×T` 很小时，专家 GEMM 可能填不满阵列。模型源码要核对 latent 是否真的以压缩形式保存在 Cache，以及是否有独立位置分支；教学实现的名称不足以证明部署布局。

```python
def compare_state_bytes(batch, length, kv_heads, head_dim, latent_dim, window, elem_bytes=2):
    gqa = 2 * batch * length * kv_heads * head_dim * elem_bytes
    mla_latent_only = batch * length * latent_dim * elem_bytes
    swa_local_gqa = 2 * batch * min(length, window) * kv_heads * head_dim * elem_bytes
    return gqa, mla_latent_only, swa_local_gqa
```

这里的 MLA 返回值**故意只包含 latent**，不能直接称为模型总 Cache。**思考题**：① 若 `r` 很小但上投影在每个 Decode step 重做，什么时候访存收益可能被计算代价抵消？② 局部层和全局层交替时，为什么不能统一裁剪全部 KV？③ MoE 仅激活 2/16 专家，为什么低 batch 的端到端延迟仍可能增加？
