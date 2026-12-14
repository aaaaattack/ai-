# 02｜一个 Transformer Block 的计算量

![block 的张量 shape 流转图](../02_模型结构及推理/diagrams/block.svg)


前置：[计算量统计口径](01_计算量统计口径.md)。对照本地 [nano-vLLM Qwen3 代码](../02_模型结构及推理/04_Chapter5_hw7_推理引擎/nano-vllm/nanovllm/models/qwen3.py)：`Qwen3Attention` 的 QKV/O、`Qwen3MLP` 的 gate/up/down、`Qwen3DecoderLayer` 的两次 Norm 与残差。此处只算主要浮点乘加，真实模型尺寸应从目标模型 config 读取。

## 1. 符号与形状

`B` 为 batch，`S` 为本轮 Query token 数，`L` 为可见 Key/Value 长度，`H` 为 hidden size，`I` 为 MLP intermediate size，`n_q`、`n_kv` 为 Query/KV head 数，`d=H/n_q`，`Hkv=n_kv*d`，`M=B*S`。GQA 时 `Hkv < H`。源码把 QKV 合并成一个 Linear、把 gate/up 合并成一个 Linear；合并不改变各输出列的乘加总数。

## 2. Linear 工作量（每层）

| 投影 | 输入→输出 | 近似 FLOPs |
| --- | --- | ---: |
| Q | `H→H` | `2MH²` |
| K、V | 各 `H→Hkv` | 合计 `4MHHkv` |
| O | `H→H` | `2MH²` |
| gate、up、down | `H→I`、`H→I`、`I→H` | 合计 `6MHI` |

所以 `F_linear ≈ 4MH² + 4MHHkv + 6MHI`。若模型还有 QK Norm、bias、额外 head 或不同 MLP 结构，另列，不要套这个式子。

以 nano-vLLM 的 `F.linear(x, weight, bias)` 为例，`weight` 形状是 `[N,K]`，输入的 batch/token 维展平为 `M`，因此该层是 `M×K×N` MAC，按乘法和加法各一次计为约 `2MKN` FLOPs。取 `M=256,K=N=5120` 得约 `6.71 GMAC / 13.42 GFLOPs`；`M=1` 时约 `26.21 MMAC / 52.43 MFLOPs`。工作量相差 256 倍不表示延迟相差 256 倍：大批量更容易复用权重并填满矩阵阵列。

张量并行时，`ColumnParallelLinear` 将输出维 `N` 分给各设备。单设备的 GEMM 工作量大约除以 TP 数，整模型总工作量并未因此减少，还需单列跨设备通信；报告中须区分每卡与全模型 FLOPs。

## 3. Attention 矩阵工作量

`QKᵀ` 的乘加约 `B×S×L×H`，`AV` 同量级；合计约 `4BSLH` FLOPs。GQA 减少 K/V 投影与 KV 存储，但每个 Query head 仍与其对应的 Key/Value 交互，不能把该矩阵计算直接乘 `n_kv/n_q`。

- **Prefill**：整段长度 `S` 且 `L=S`，按完整矩阵上界是 `4BS²H`。因果 mask 的有效元素约一半；实际 Kernel 的计数取决于是否跳过上三角 tile，报告须注明是“完整矩阵估算”还是“有效因果元素估算”。
- **单 token Decode**：`S=1`，历史长度为 `L`，约 `4BLH` FLOPs。此时矩阵乘加通常小于权重投影，但 KV 读取会随 `L` 增大。
- **多 token Decode / Verify**：直接带入真实 Query 数 `S` 和可见长度 `L`，不要套单 token 或完整 Prefill 的简式。

## 4. 完整手算示例

以下为**练习参数，不代表某个 Qwen3 checkpoint**：`B=1,H=4096,I=11008,n_q=32,n_kv=8,d=128,Hkv=1024`。

单 token 的投影：

```text
Q+O      = 4 × 4096²             = 67.11 MFLOPs
K+V      = 4 × 4096 × 1024       = 16.78 MFLOPs
MLP      = 6 × 4096 × 11008      = 270.53 MFLOPs
合计                              ≈ 354.42 MFLOPs / layer / token
```

一次 `S=128` 的 Prefill：投影约 `128×354.42M = 45.37 GFLOPs`；完整矩阵 Attention 上界约 `4×128²×4096 = 0.268 GFLOPs`，合计约 `45.64 GFLOPs/层`，尚未算非矩阵运算。单 token Decode 看到 `L=128` 时，Attention 约 `2.10 MFLOPs`，合计约 `356.52 MFLOPs/层`。

若有 `N_layers` 层，主要 Block 工作量乘层数，再加输出 LM Head、视觉分支和实际激活专家。共享 Embedding 权重不意味着输出 LM Head 的计算免费。对生成 128 token 的请求，不能简单用一次 Prefill FLOPs 加一次 Decode FLOPs；需按每轮增长的 `L` 累加。

## 5. 代码练习与验收

从目标模型 config 抄下 `H,I,n_q,n_kv,N_layers,vocab_size`，再在 Qwen3 代码中对应 QKV、O、gate/up、down 和 LM Head。做表：`Prefill S=128/2048`、`Decode L=128/2048`、`Verify S=4,L=2048`。每行给出投影、Attention、总 FLOPs、权重与 KV 读取字节数。最后解释：为什么 Decode FLOPs 增长很少时，延迟仍可能随上下文变长。

**参考解析：** 从真实 config 读取 `H,I,n_q,n_kv,d,N_layers,V`，先计算 `Q=n_q d`、`KV=n_kv d`。一层投影与 MLP 约为 `2BS[H(Q+2KV)+QH+3HI] FLOPs`；Attention 的矩形上界为 `4BSLQ FLOPs`，Prefill 因果遮挡的有效乘加低于完整矩形，具体取决于内核。Decode 的历史 KV 逻辑读取为 `2BLKV×elem_bytes`，还需加写入、权重与中间张量。

把 `S,L` 分别替换为 `Prefill 128/2048`、`Decode (1,128)/(1,2048)`、`Verify (4,2048)`，按每层与全模型列投影、Attention、KV、权重字节。不能在尚未抄出真实 config 时写出具体模型 GFLOPs。Decode 在 `S=1` 时投影 FLOPs 几乎不随历史 L 变化，但 Attention 历史 KV 读量随 L 增长，因此延迟可能上升。

## 6. 将 Attention 计算与 Cache 字节对齐

上面的 `4BSLH` 是数学工作量，不是访存量。对一层 GQA，Decode 每次至少要读取历史 K/V 的逻辑元素 `2BLn_kv d`，若每元素 `b` 字节，则为 `2BLHkv b` 字节；还要写本轮的 `2B Hkv b` 字节。以练习参数 `B=1,L=2048,Hkv=1024,b=2`，历史 K/V 读量约 **8 MiB/层/步**。真实 HBM 读取可能因片上缓存、分页布局、重复载入而不同。Prefill 的 FlashAttention 通过 tile 在片上 SRAM 重用 K/V，避免将完整 `[B,n_q,S,S]` score 写到 HBM；这降低中间流量，不删除 `QKᵀ` 和 `AV` 的数学乘加。

```python
def block_budget(b, s, l, h, intermediate, q_heads, kv_heads, head_dim, elem_bytes=2):
    q_width, kv_width = q_heads * head_dim, kv_heads * head_dim
    linear = 2*b*s*(h*(q_width + 2*kv_width) + q_width*h + 3*h*intermediate)
    attention_upper = 4*b*s*l*q_width
    kv_read = 2*b*l*kv_width*elem_bytes
    return linear, attention_upper, kv_read
```

这里不假定 `q_width=H`；有些模型的 Q 投影宽度不同。`attention_upper` 是矩形上界，Prefill 因果有效元素与 kernel 实际 tile 数另记。对照实际源码的投影 shape 校准参数后，才能用于模型报告。

**思考题**：① 当 `L` 加倍而 `S=1`，哪两项随 `L` 增长？哪一项不变？② 若 GQA 将 `n_kv` 减半，Attention 算术量和 KV 逻辑读取量分别如何变化？③ 某 kernel 的 HBM 计数小于 8 MiB，能否断言漏读 Cache？还需要检查哪种缓存层？

1. Decode `S=1` 时，投影/MLP 的每 token 权重矩阵计算量主要随隐藏宽度不随历史 `L` 增长；QKᵀ 和 `P@V` 两项沿历史序列维增加，KV 读取量也随 `L` 增长。若使用固定滑窗，增长只到窗口上限。
2. 减半 `n_kv` 主要让 K/V 投影输出、KV 容量与逻辑读取量约减半。若 query 头数及每头维度保持不变，QKᵀ 与 P@V 的算术工作量通常仍按 query 头数计，不能简单减半；实际带宽可受共享加载和缓存影响。
3. 不能。KV 可能命中片上 SRAM/L2、被内核分块重用或采用压缩/量化存储；还应查片上缓存计数、逻辑读字节与下层 HBM 计数的对应关系，以及 profiler 是否只统计部分核。
