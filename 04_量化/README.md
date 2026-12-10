# 量化：阅读顺序

前置：[FP16 与舍入](../01_数值与计算基础/02_溢出下溢舍入与特殊值.md)、[Linear 与 Transformer Block](../02_模型结构及推理/01_Chapter1_hw3_Transformer算子/08_TransformerBlock.md)。

1. [对称 INT8 量化](01_对称INT8量化.md)：scale、clipping、反量化和误差。
2. [量化教材与 Roadmap](02_量化学习笔记与Roadmap.md)：按文内目录依次学习对称/非对称、粒度、累加、Q/DQ、PTQ 校准、Transformer 敏感点，再进入 SmoothQuant/GPTQ/AWQ 等专题。
3. [LoRA 与 QLoRA](03_LoRA与QLoRA.md)：有了量化与 Linear 基础后再学适配器及低比特训练。

具体图产物、PTQ Dump 和四路对比放在[静态图工程案例](../05_编译器与静态图/静态图与XH2工具链/02_PTQ_Dump工程案例.md)。
