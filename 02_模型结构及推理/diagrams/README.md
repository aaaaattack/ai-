# 推理 shape 图索引

本目录的 SVG 由 `build_diagrams.py` 生成；在笔记中用相对路径引用。修改图的文字或节点时，先改生成脚本，再运行 `python build_diagrams.py`。`attach_diagrams.py` 用于给既有笔记添加引用，可重复执行。

通用符号：`B` 是 batch，`T` 是本轮 Query token 数，`L` 是当前可见的 Key/Value 长度，`H` 是 hidden size，`I` 是 MLP intermediate size，`V` 是词表大小，`nq/nkv` 是 Q/KV head 数，`d` 是每个 head 的宽度。具体模型的 shape 以 config、权重和运行时日志核对；图是学习用的逻辑形状，不承诺某个 kernel 的物理内存布局。

| 主题 | 图 |
| --- | --- |
| 基础算子 | [RMSNorm](rmsnorm.svg)、[Softmax](softmax.svg)、[SwiGLU](swiglu.svg) |
| 模型结构 | [Q/K/V](qkv.svg)、[RoPE](rope.svg)、[Decoder Block](block.svg)、[多模态融合](multimodal.svg)、[LoRA](lora.svg) |
| 注意力机制 | [Causal Attention](attention.svg)、[FlashAttention](flash.svg)、[Gated DeltaNet](deltanet.svg)、[MLA](mla.svg)、[SWA](swa.svg) |
| 推理状态与流程 | [生成循环](generation.svg)、[KV Cache](cache.svg)、[引擎](engine.svg)、[MTP](mtp.svg)、[Qwen3.8 混合层](qwen38.svg)、[MoE 路由](moe.svg) |
