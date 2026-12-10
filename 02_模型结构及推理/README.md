# 模型结构及推理：CS336 学习顺序

依据[针对推理工具链工程师的学习路径](../00_学习路线与索引/02_推理工具链工程师_CS336学习路径.md)排列。每个章节目录放相应代码和学习笔记，课程总览见[00_课程总览](00_课程总览.md)。

1. [Chapter 1 hw3：Transformer 算子](01_Chapter1_hw3_Transformer算子/)：RMSNorm → Softmax → Q/K/V 与 shape → Attention → RoPE → RoPE 工程练习 → SwiGLU → Block → [教材 GPT 到 Qwen3 的结构对照](01_Chapter1_hw3_Transformer算子/09_GPT到Qwen3的推理结构与Shape.md) → [MLA/SWA/MoE 变体](01_Chapter1_hw3_Transformer算子/10_MLA_SWA_MoE推理结构对照.md)。`代码_hw3/` 保留该练习的完整代码。跨模型的结构阅读和图验证见[模型结构到静态图](../05_编译器与静态图/静态图与XH2工具链/01_模型结构到静态图_学习笔记.md)。
2. [Chapter 1 hw6/hw7：推理与 Tokenizer](02_Chapter1_hw6_hw7_推理与Tokenizer/)：采样、自回归生成、完整模型组装以及 hw1/hw2 Tokenizer。接着读 [logits 后处理与采样](02_Chapter1_hw6_hw7_推理与Tokenizer/02_Logits后处理与采样.md)→[采样受控实验](02_Chapter1_hw6_hw7_推理与Tokenizer/03_采样受控实验.md)→[上下文窗口与终止条件](02_Chapter1_hw6_hw7_推理与Tokenizer/04_上下文窗口终止条件与Cache.md)；`代码_hw7/transformer_no_weight_block.py` 也是第一阶段 Block 的参考实现。
3. [Chapter 2 hw1：Flash Attention](03_Chapter2_hw1_FlashAttention/)：Triton 前向、反向参考实现及 Profiling 笔记。
4. [Chapter 5 hw7：推理引擎](04_Chapter5_hw7_推理引擎/)：Continuous Batching → PagedAttention → ModelRunner → 端到端链路 → HLIEvLLM 架构 → 两种引擎对比；投机解码、多后端、LoRA、多模态和[Qwen3.8 混合注意力/MTP](04_Chapter5_hw7_推理引擎/11_Qwen3_8混合注意力与MTP推理.md)是后续专题。`代码_hw7/` 是 GRPO 练习，学习路径仅要求阅读其中的 vLLM 推理调用。
5. [Chapter 3：Scaling Law（选学）](05_Chapter3_ScalingLaw_选学/)：`代码_hw/isoflop.py`。

原 CS336 工程中未列入这条路径的训练和数据处理章节仍位于 `../llm_learning/cs336_note_and_hw-main/`。跨章节代码可能沿用原工程的导入路径；这里的主要用途是按章节阅读。
