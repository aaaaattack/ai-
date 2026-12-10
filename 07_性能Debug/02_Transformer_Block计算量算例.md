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
