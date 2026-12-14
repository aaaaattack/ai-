# 10｜MLA、SWA、MoE 推理结构对照

- [MLA：读取 latent 并恢复各头的 K/V](10a_MLA潜在注意力.md)
- [SWA：按绝对位置构造滑动窗口](10b_SWA滑动窗口注意力.md)
- [MoE：选择专家并累加每个 token 的输出](10c_MoE专家路由.md)

## 对照表与练习

| 机制 | 改动位置 | 主要节省/代价 | 输出形状 |
| --- | --- | --- | --- |
| GQA | Q/K/V 的 head 共享 | 减少 KV head 与缓存字节 | Attention 后 `[B,T,H]` |
| MLA | K/V 的低秩表示 | 减少缓存维度，增加投影/重构 | Attention 后 `[B,T,H]` |
| SWA | Attention 可见窗口 | 限制局部层历史与 score 范围 | Attention 后 `[B,T,H]` |
| MoE | FFN 路由 | 每 token 稀疏激活，增加 dispatch | Block 后 `[B,T,H]` |

用 `B=1,T=1,L=2048,n_q=24,n_kv=4,d=128,W=512` 手写 GQA 和 SWA 的概念 score shape；再任选 `r=256` 写出 MLA latent cache `[B,L,r]` 的字节数，但不要遗漏该模型可能单独保存的位置分支。最后用 `E=16,k=2` 写出 Router 与被选专家 id 的 shape，解释为什么 MoE 的“总参数量”不同于“激活计算量”。

## 从内存墙推到三种改造的代价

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

1. MLA 以较小 latent 减少 KV 外存读取，但每步从 latent 上投影还原 K/V 会增加矩阵计算；短上下文、高 batch、高权重复用或计算受限时，额外计算可能抵消访存收益。用 `新增 FLOPs/可用计算吞吐` 与 `节省字节/实际带宽` 对比，并计 fusion 后的真实路径。
2. 局部 SWA 层只读窗口内 KV，可以裁掉窗口外历史；全局 Attention 层仍可能读到很早的位置，若统一裁剪全部层会改变全局层的可见前缀和后续 logits。应按层的注意力类型分别管理 KV，另计持久 recurrent 状态。
3. 只激活 2/16 专家降低的是数学乘加，不保证端到端时延下降。低 batch 下每个专家得到的 token 很少，矩阵阵列利用率低；路由、权重搬运、跨芯 all-to-all 和同步仍有固定成本，甚至可超过省下的计算。应同时测专家负载分布、驻留命中和通信时间。
