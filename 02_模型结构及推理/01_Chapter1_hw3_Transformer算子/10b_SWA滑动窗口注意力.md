# 10.2｜SWA：滑动窗口如何决定每个查询能看到哪些键

Sliding Window Attention（SWA）沿用点积注意力，只让当前查询读取最近的一段历史。理解实现时，先画出每个查询能看到的位置，再决定哪些 K/V 可以在本轮结束后丢弃。

![SWA 的窗口和局部注意力张量](../diagrams/swa.svg)

## 可见区间与掩码

$$
J_t=\{j:\max(0,t-W+1)\le j\le t\},\qquad
M_{tj}=\begin{cases}0&j\in J_t\\-\infty&j\notin J_t\end{cases}
$$

<i>t</i> 和 <i>j</i> 是从零开始的查询和键的绝对位置，<i>W</i> 是含当前位置在内的窗口宽度，<i>J<sub>t</sub></i> 是可见键集合。加性掩码 <i>M<sub>tj</sub></i> 使不可见位置在 softmax 后得到零权重。源码用布尔条件 diff < 0 或 diff >= W 选出这些位置。

$$
a_{tj}=\mathrm{softmax}_j\!\left(q_t^{\mathsf T}k_j/\sqrt d+M_{tj}\right),
\qquad o_t=\sum_{j\in J_t} a_{tj}v_j
$$

这里省略了头下标。<i>q<sub>t</sub></i> 是当前查询，<i>k<sub>j</sub>,v<sub>j</sub></i> 是位置 <i>j</i> 的键和值，<i>d</i> 是头宽，<i>a<sub>tj</sub></i> 是归一化权重，<i>o<sub>t</sub></i> 是该头的输出。单 token 解码的可见键数最多为 <i>W</i>。上游的整段无缓存 forward 仍先计算稠密分数矩阵再遮盖，因此部署端的实际算量取决于使用的 kernel。

## 为什么分块 Prefill 不能只留下最后 W 个键

取 <i>W=3</i>，历史位置为 0、1、2，本轮一次送入 3、4。查询 3 需要键 **1、2、3**，查询 4 需要键 **2、3、4**。本轮需要的并集是 1 到 4，结束后只需为下一轮保存 2、3、4。

$$
L_{\mathrm{read}}=\min(L_{\mathrm{old}}+T,W+T-1),\qquad
L_{\mathrm{save}}=\min(L_{\mathrm{old}}+T,W)
$$

<i>L<sub>old</sub></i> 是当前缓存中实际保留的 token 数，<i>T</i> 是新块长度。<i>L<sub>read</sub></i> 对应源码 `attn_keep`，<i>L<sub>save</sub></i> 对应 `cache_keep`。截短 K/V 后仍按绝对位置生成掩码。若把最旧的缓存槽重新编号为绝对位置 0，窗口跨过边界后可见集合就会错位。

## 对照源码运行

下面比较同一序列的整段结果与分块结果。第二块包含两个查询，能暴露“提前把本轮键截成三个”的错误。

以下算子类摘自 Sebastian Raschka 的 *Build a Large Language Model (From Scratch)* 第 4 章扩展，保留上游实现。导入和末尾验证例为本笔记添加。两个代码块可在同一 Python 会话中依次执行。[上游源码](https://github.com/rasbt/LLMs-from-scratch/blob/a661ecd21c7fcead2150eedc782cc5430709d3d2/ch04/06_swa/gpt_with_kv_swa.py#L20-L137) · [Apache 2.0 许可](LLMs-from-scratch-LICENSE.txt)

```python
# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
import torch
import torch.nn as nn

class MultiHeadAttentionWithSWA(nn.Module):
    def __init__(self, d_in, d_out, dropout, num_heads, qkv_bias=False, sliding_window_size=None):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads  # Reduce the projection dim to match desired output dim

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)
        self.sliding_window_size = sliding_window_size

        ####################################################
        # KV cache-related code
        self.register_buffer("cache_k", None, persistent=False)
        self.register_buffer("cache_v", None, persistent=False)
        self.ptr_current_pos = 0
        ####################################################

    def forward(self, x, use_cache=False):
        b, num_tokens, d_in = x.shape

        keys_new = self.W_key(x)  # Shape: (b, num_tokens, d_out)
        values_new = self.W_value(x)
        queries = self.W_query(x)

        # We implicitly split the matrix by adding a `num_heads` dimension
        # Unroll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys_new = keys_new.view(b, num_tokens, self.num_heads, self.head_dim)
        values_new = values_new.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        ####################################################
        # KV cache-related
        if use_cache:
            old_cache_k, old_cache_v = self.cache_k, self.cache_v
            old_len = 0 if old_cache_k is None else old_cache_k.size(1)
            if old_cache_k is None:
                combined_k, combined_v = keys_new, values_new
            else:
                combined_k = torch.cat([old_cache_k, keys_new], dim=1)
                combined_v = torch.cat([old_cache_v, values_new], dim=1)

            keys, values = combined_k, combined_v
            if self.sliding_window_size is not None:
                # During chunked prefill we need up to W-1 older keys plus the whole
                # current chunk (so the earliest queries in the chunk keep their full
                # sliding-window context)
                attn_keep = min(keys.size(1), self.sliding_window_size + num_tokens - 1)
                keys = keys[:, -attn_keep:, :, :]
                values = values[:, -attn_keep:, :, :]

                cache_keep = min(combined_k.size(1), self.sliding_window_size)
                self.cache_k = combined_k[:, -cache_keep:, :, :]
                self.cache_v = combined_v[:, -cache_keep:, :, :]
            else:
                self.cache_k, self.cache_v = combined_k, combined_v

            dropped = combined_k.size(1) - keys.size(1)
            k_start_pos_abs = (self.ptr_current_pos - old_len) + dropped
            q_start_pos_abs = self.ptr_current_pos
        else:
            keys, values = keys_new, values_new
        ####################################################

        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute scaled dot-product attention (aka self-attention) with a causal mask
        attn_scores = queries @ keys.transpose(2, 3)  # Dot product for each head

        ####################################################
        # causal + sliding-window mask
        num_tokens_Q = queries.shape[-2]
        num_tokens_K = keys.shape[-2]
        device = queries.device
        # Determine absolute positions for q and k
        if use_cache:
            q_start = q_start_pos_abs
            k_start = k_start_pos_abs
        else:
            q_start = 0
            k_start = 0
        q_positions = torch.arange(q_start, q_start + num_tokens_Q, device=device, dtype=torch.long)
        k_positions = torch.arange(k_start, k_start + num_tokens_K, device=device, dtype=torch.long)
        # Sliding window width
        W = num_tokens_K + 1 if self.sliding_window_size is None else int(self.sliding_window_size)
        diff = q_positions.unsqueeze(-1) - k_positions.unsqueeze(0)
        mask_bool = (diff < 0) | (diff >= W)
        if use_cache:
            self.ptr_current_pos += num_tokens_Q
        else:
            self.ptr_current_pos = 0

        # Use the mask to fill attention scores
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Shape: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)

        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)  # optional projection

        return context_vec

    def reset_cache(self):
        self.cache_k, self.cache_v = None, None
        self.ptr_current_pos = 0
```

### 最小验证

```python
torch.manual_seed(42)
layer = MultiHeadAttentionWithSWA(16, 16, 0.0, 4, sliding_window_size=3).eval()
x = torch.randn(1, 5, 16)
with torch.no_grad():
    reference = layer(x)
    layer.reset_cache()
    layer(x[:, :3], use_cache=True)
    result = layer(x[:, 3:], use_cache=True)
torch.testing.assert_close(result, reference[:, 3:])
assert layer.cache_k.shape == layer.cache_v.shape == (1, 3, 4, 4)
print(result.shape, layer.cache_k.shape)
```
