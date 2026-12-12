# 10.1｜MLA：用一个低维向量保存每个 token 的 K/V 信息

在解码第 100 个 token 时，当前查询仍要访问前面的位置。普通多头注意力已经存好了每个位置、每个头的 K 和 V。这里的 Multi-Head Latent Attention（MLA）为每个位置存一个各头共享的向量。阅读代码时，沿着 **写入什么 → 下次如何读取 → 哪一步仍随历史增长** 追踪一次 forward。

![MLA 压缩、缓存和展开的数据流](../diagrams/mla.svg)

## 从隐藏状态到每头的 K/V

$$
c_t=W_D x_t,\qquad q_t=W_Q x_t,\qquad
k_{t,h}=W_{K,h}c_t,\qquad v_{t,h}=W_{V,h}c_t
$$

<i>x<sub>t</sub></i> 是位置 <i>t</i> 的输入隐藏向量，<i>c<sub>t</sub></i> 是宽度为 <i>r</i> 的 latent。<i>W<sub>D</sub></i> 压缩输入，<i>W<sub>Q</sub></i> 生成所有查询头，<i>W<sub>K,h</sub></i> 和 <i>W<sub>V,h</sub></i> 是恢复第 <i>h</i> 个头的投影。这里用列向量表示单个 token，并采用代码默认的无偏置 Q/K/V 投影。源码的 `W_UK`、`W_UV` 各做一次覆盖所有头的线性变换，再 reshape 拆头。

$$
a_{t,j,h}=\frac{\exp(q_{t,h}^{\mathsf T}k_{j,h}/\sqrt d)}
{\sum_{\ell=0}^{t}\exp(q_{t,h}^{\mathsf T}k_{\ell,h}/\sqrt d)},
\qquad o_{t,h}=\sum_{j=0}^{t}a_{t,j,h}v_{j,h}
$$

<i>d</i> 是每头宽度，<i>q<sub>t,h</sub></i> 是当前查询的第 <i>h</i> 个头。<i>j</i> 和 <i>ℓ</i> 遍历因果可见的位置。权重 <i>a<sub>t,j,h</sub></i> 沿键位置归一化，各头输出 <i>o<sub>t,h</sub></i> 拼接后进入 `out_proj`。分块输入时，第一个新查询的绝对位置等于已处理长度，源码用 `ptr_current_pos` 构造对应的因果掩码。

## 常驻缓存与本轮临时张量

$$
M_{\mathrm{latent}}=BLrb,\qquad M_{\mathrm{KV}}=2BLHdb
$$

<i>B</i> 是批大小，<i>L</i> 是已存序列长度，<i>H</i> 是普通 MHA 的头数，<i>b</i> 是每元素字节数，<i>M</i> 的单位为字节。取 <i>B=1,L=2048,H=32,d=128,r=512,b=2</i>，单层常驻缓存分别为 **2 MiB** 和 **32 MiB**。这是逻辑张量大小。源码的 `latent_total` 仍会展开成形状为 <i>(B,H,L,d)</i> 的键和值，两个上投影的工作量随 <i>L</i> 增长。部署时应分别测常驻缓存、临时显存和单步延迟。带独立位置键分支的模型还须另计该分支。

## 对照源码运行

下面先输入三个 token，再输入一个。比较最后一个输出，能同时检查历史 latent 的追加顺序和因果掩码的位置偏移。

以下算子类摘自 Sebastian Raschka 的 *Build a Large Language Model (From Scratch)* 第 4 章扩展，保留上游实现。导入和末尾验证例为本笔记添加。两个代码块可在同一 Python 会话中依次执行。[上游源码](https://github.com/rasbt/LLMs-from-scratch/blob/a661ecd21c7fcead2150eedc782cc5430709d3d2/ch04/05_mla/gpt_with_kv_mla.py#L24-L121) · [Apache 2.0 许可](LLMs-from-scratch-LICENSE.txt)

```python
# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
import torch
import torch.nn as nn

class MultiHeadLatentAttention(nn.Module):
    def __init__(self, d_in, d_out, dropout, num_heads,
                 qkv_bias=False, latent_dim=None):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.latent_dim = latent_dim if latent_dim is not None else max(16, d_out // 8)

        # Projections
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)              # per-head Q
        self.W_DKV = nn.Linear(d_in, self.latent_dim, bias=qkv_bias)    # down to latent C
        self.W_UK = nn.Linear(self.latent_dim, d_out, bias=qkv_bias)   # latent -> per-head K
        self.W_UV = nn.Linear(self.latent_dim, d_out, bias=qkv_bias)   # latent -> per-head V

        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

        ####################################################
        # Latent-KV cache
        self.register_buffer("cache_c_kv", None, persistent=False)
        self.ptr_current_pos = 0
        ####################################################

    def reset_cache(self):
        self.cache_c_kv = None
        self.ptr_current_pos = 0

    @staticmethod
    def _reshape_to_heads(x, num_heads, head_dim):
        # (b, T, d_out) -> (b, num_heads, T, head_dim)
        bsz, num_tokens, _ = x.shape
        return x.view(bsz, num_tokens, num_heads, head_dim).transpose(1, 2).contiguous()

    def forward(self, x, use_cache=False):
        b, num_tokens, _ = x.shape
        num_heads = self.num_heads
        head_dim = self.head_dim

        # 1) Project to queries (per-token, per-head) and new latent chunk
        queries_all = self.W_query(x)  # (b, T, d_out)
        latent_new = self.W_DKV(x)  # (b, T, latent_dim)

        # 2) Update latent cache and choose latent sequence to up-project
        if use_cache:
            if self.cache_c_kv is None:
                latent_total = latent_new
            else:
                latent_total = torch.cat([self.cache_c_kv, latent_new], dim=1)
            self.cache_c_kv = latent_total
        else:
            latent_total = latent_new

        # 3) Up-project latent to per-head keys/values (then split into heads)
        keys_all = self.W_UK(latent_total)   # (b, T_k_total, d_out)
        values_all = self.W_UV(latent_total)   # (b, T_k_total, d_out)

        # 4) Reshape to heads
        queries = self._reshape_to_heads(queries_all, num_heads, head_dim)
        keys = self._reshape_to_heads(keys_all, num_heads, head_dim)
        values = self._reshape_to_heads(values_all, num_heads, head_dim)

        # 5) Scaled dot-product attention with causal mask
        attn_scores = torch.matmul(queries, keys.transpose(-2, -1))

        num_tokens_Q = queries.shape[-2]
        num_tokens_K = keys.shape[-2]
        device = queries.device
        if use_cache:
            q_positions = torch.arange(
                self.ptr_current_pos,
                self.ptr_current_pos + num_tokens_Q,
                device=device,
                dtype=torch.long,
            )
            self.ptr_current_pos += num_tokens_Q
        else:
            q_positions = torch.arange(num_tokens_Q, device=device, dtype=torch.long)
            self.ptr_current_pos = 0
        k_positions = torch.arange(num_tokens_K, device=device, dtype=torch.long)
        mask_bool = q_positions.unsqueeze(-1) < k_positions.unsqueeze(0)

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
```

### 最小验证

```python
torch.manual_seed(42)
layer = MultiHeadLatentAttention(16, 16, 0.0, 4, latent_dim=4).eval()
x = torch.randn(1, 4, 16)
with torch.no_grad():
    reference = layer(x)
    layer.reset_cache()
    layer(x[:, :3], use_cache=True)
    result = layer(x[:, 3:], use_cache=True)
torch.testing.assert_close(result, reference[:, 3:])
assert layer.cache_c_kv.shape == (1, 4, 4)
print(result.shape, layer.cache_c_kv.shape)
```
