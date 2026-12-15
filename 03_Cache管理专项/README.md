# Cache 管理专项：阅读顺序

先掌握[Q/K/V 与 Attention shape](../02_模型结构及推理/01_Chapter1_hw3_Transformer算子/03_QKV与AttentionShape.md)和[自回归推理](../02_模型结构及推理/02_Chapter1_hw6_hw7_推理与Tokenizer/01_推理采样与自回归.md)，再读[MHA、MQA、GQA 与 KV Cache](01_MHA_MQA_GQA与KVCache.md)。本文内部按 head 共享关系 → 最小 shape → 源码验证 → 完整 shape 练习 → KV Cache → Prefill/Decode → block table/slot mapping 展开。接着读[从全量重算到分页 KV 的状态契约](02_从全量重算到分页KV_状态契约.md)，并运行[无依赖练习](experiments/tiny_cache_contract.py)。

需要理解引擎中的块分配与前缀复用时，再回到[PagedAttention](../02_模型结构及推理/04_Chapter5_hw7_推理引擎/02_PagedAttention.md)核对实现。

完成状态契约后，读[KV Cache 管理技术演进](03_KVCache管理技术演进.md)：按时间线比较分页分配、精确前缀复用、跨实例分层存储、I/O 优化和重要 KV 选择，并注意各方法针对 Prefill 还是 Decode、是否改变 Attention 结果。

