# 编译器与静态图

1. [Compiler、Runtime 与 LUT 的职责边界](01_Compiler_Runtime与LUT职责边界.md)：先建立算子、编译和运行的分工。
2. [模型结构到静态图的工程验证](静态图与XH2工具链/01_模型结构到静态图_学习笔记.md)：从模型调用链进入 Wrapper、FX 图、Golden 与问题定位；前半部分的模型结构内容可结合[Transformer 算子章节](../02_模型结构及推理/01_Chapter1_hw3_Transformer算子/)阅读。
3. [PTQ Dump 工程案例](静态图与XH2工具链/02_PTQ_Dump工程案例.md)：在理解图导出、量化与 Golden 后，再追 dummy 输入、Native aligned 输入及四路比较。

静态图导出、编译和运行的 XH2 工程案例统一放在[静态图与 XH2 工具链](静态图与XH2工具链/)下。
