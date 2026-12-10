# 计算量与性能 Debug 学习顺序

1. [MAC、FLOPs 与峰值算力](../01_数值与计算基础/03_MAC_FLOPs_OPS与峰值算力.md)：工作量、吞吐和精度口径。
2. [带宽、算术强度与 Roofline](../01_数值与计算基础/04_带宽算术强度与Roofline.md)：计算与访存的理论上限。
3. [01_计算量统计口径](01_计算量统计口径.md)：FMA、融合、量化、稀疏和 profiler 口径。
4. [02_Transformer Block 算例](02_Transformer_Block计算量算例.md)：由 Qwen3 代码计算 Prefill 与 Decode。
5. [03_有效算力与耗时拆解](03_有效算力与耗时拆解.md)：用 profiler 验证理论估算，定位延迟。
6. [Logits 后处理与采样](../02_模型结构及推理/02_Chapter1_hw6_hw7_推理与Tokenizer/02_Logits后处理与采样.md) → [采样受控实验](../02_模型结构及推理/02_Chapter1_hw6_hw7_推理与Tokenizer/03_采样受控实验.md)：分析每 token 的 Host/Device 后处理。
7. [四芯 MTP 有效算力与吞吐口径](04_MTP有效算力与吞吐口径.md)：有了模型结构、Cache 和阶段耗时后，再比较 TOPS、tokens/s 与接受率。

每节都先手算、再追代码、最后与实测对照。计算量速查页中的 Linear 例子和张量并行说明已并入第 4 项。
