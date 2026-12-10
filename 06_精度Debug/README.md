# 精度 Debug：阅读顺序

前置：[数值误差](../01_数值与计算基础/02_溢出下溢舍入与特殊值.md)、[量化基础](../04_量化/01_对称INT8量化.md)、[静态图与 Golden](../05_编译器与静态图/静态图与XH2工具链/01_模型结构到静态图_学习笔记.md)。

1. [双案例资源清单](01_GR00T双案例_资源清单.md)：了解证据、脚本与实验条件；这是索引，不要求先理解后面案例的全部细节。
2. [Visual 精度 Debug](02_GR00T_Visual精度Debug.md)：先补 native、wrap、FX、converter 和 ONNX，再按权重生命周期定位首个分叉。
3. [Prefill 精度 Debug](03_GR00T_Prefill精度Debug.md)：在 Visual 的四路对比方法上，进一步做 Softmax/LUT 消融、校准与混精验证。
