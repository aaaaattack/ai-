# 04｜四芯 MTP：有效算力、吞吐与接受率

前置：[计算量统计口径](01_计算量统计口径.md)、[Transformer Block 算例](02_Transformer_Block计算量算例.md)、[有效算力与耗时拆解](03_有效算力与耗时拆解.md)、[Qwen3.8 混合结构与 MTP](../02_模型结构及推理/04_Chapter5_hw7_推理引擎/11_Qwen3_8混合注意力与MTP推理.md)。

![MTP Draft、Target 验证和状态提交的 shape 流转图](../02_模型结构及推理/diagrams/mtp.svg)

## 1. 先问“28 TOPS”怎么算出来

若 28 TOPS 是**四芯合计**，按平均值是每芯 7 TOPS；这不是单芯性能上限，也不是可直接转换的输出 tokens/s。必须同时记录分子和分母：

```text
有效 TOPS = 按约定统计的总 Ops / 同一范围的 wall time / 10^12
芯片利用率近似值 = 28 / (4 × 单芯同精度、同稀疏口径的峰值 TOPS)
```

| “28”的来源 | 它包含什么 | 不能直接推出什么 |
| --- | --- | --- |
| 模型公式估算 / 全请求耗时 | 约定的逻辑运算与调度、访存、通信等全部时间 | 硬件计算单元真实忙碌率 |
| Profiler 指令计数 / Kernel 时间 | 计数器支持的设备运算和 Kernel 时间 | 整个服务请求的有效吞吐 |
| 厂商统计面板 | 取决于精度、稀疏、FMA/MAC 计数规则 | 与另一平台“TOPS”天然可比 |

浮点运算应明确写 `TFLOP/s` 与输入/累加精度；整数 `Ops/TOPS` 也需说明是否把 MAC 当 1 或 2 Ops。四芯的峰值只有在**相同 dtype 和统计规则**下才能作为分母。

## 2. Qwen3.8-27B 不能用一个 `2×27B` 包办全部步骤

官方模型是 48 个 Gated DeltaNet 层与 16 个 Gated Attention 层的混合结构，并有 MTP 额外计算。`2×参数量`只能粗估某些 dense 线性层的单 token 乘加，不能代表不同长度 Prefill、DeltaNet 状态更新、Attention KV 读取、MTP Draft 与多 token Target 验证的总运算。[模型结构](../02_模型结构及推理/04_Chapter5_hw7_推理引擎/11_Qwen3_8混合注意力与MTP推理.md)里列出了 Q/K/V 的实际宽度。

建议把每轮计数分为 `Target GEMM / DeltaNet / full attention / MTP head / LM head / 非矩阵算子`，再分别记 `HBM Bytes、芯间通信 Bytes、Host 时间、Kernel 时间`。低并发 Decode 往往受读取权重和状态、短 Kernel 启动或跨芯通信限制；“TOPS 低”本身不指出哪一项是瓶颈。

## 3. MTP 要同时算“做了多少”和“交付多少”

一轮 MTP 记 `K` 个 draft、`a` 个连续接受、是否有 bonus token、Draft 时间 `t_d`、Target 验证时间 `t_v`、采样/回滚/通信时间 `t_o`。本轮输出 token 数 `n_out` 依拒绝和 bonus 规则决定；记录实际值，不用 `K` 代替。

```text
输出吞吐 = Σ n_out / Σ(t_d + t_v + t_o)
MTP 收益 = 相同负载的无 MTP TPOT / 有 MTP TPOT
```

MTP 可能**提高输出 tokens/s，同时增加总计算量**；也可能因接受率低、验证/回滚开销大而变慢。因此有效 TOPS、输出吞吐、TPOT 和接受率要并排报告。比较 MTP 开/关时固定 batch、输入长度分布、输出长度、采样参数、精度和四芯映射。

## 4. 最小排障表

| 现象 | 首先核对 |
| --- | --- |
| Prefill 高、Decode 低 | Decode batch、权重/状态读取带宽、短 Kernel、跨芯通信 |
| Target 验证 TOPS 高，输出吞吐不升 | 接受率、每轮输出数、Draft/采样/回滚占比 |
| 四芯总 TOPS 低且芯间差异大 | TP/PP 切分、同步等待、某芯 fallback 或串行步骤 |
| 同精度同 batch 下 MTP 比普通 Decode 慢 | 先拆 `t_d/t_v/t_o`，再变更 `K`；不要只看总耗时 |

报告模板：`模型版本/量化方案/芯片型号×4/峰值口径/TP与PP/batch/prompt长度分布/输出长度/K/接受率/TTFT/TPOT/输出tokens/s/Target与Draft Ops/四芯分别的 TOPS/带宽/通信/采样耗时`。缺任何一项，结论需标为待验证。

## 5. 按接受前缀核算一轮收益

传统 Decode 一次 Target forward 通常交付一个 token；MTP 额外执行 Draft，然后一次 Target 验证多个候选。瓶颈从重复读取 Target 权重，转成 `Draft 计算 + 验证更宽的矩阵 + 状态暂存/回滚`。设每轮真实交付 `n_out` 个 token、耗时 `t_d+t_v+t_o`。若普通 Decode 的稳态每 token 时间是 `t_base`，则 MTP 当且仅当 `(t_d+t_v+t_o)/n_out < t_base` 才在此负载下缩短平均每 token 时间。这里的 `n_out` 必须按连续接受前缀与 bonus 规则计算，不能拿独立 token 的平均接受率直接替代。

形状路径参见上图：候选 ids `[B,K] → Target 验证 logits [B,K(+1),V] → 连续接受数 [B] → 已提交前缀长度 [B]`。验证时 K/V 或循环状态可能暂时写入未接受位置；引擎必须在下一轮读状态前完成提交或回滚。性能计数也应分清“已计算的候选”与“交付的 token”，否则回滚计算被错误当成有效产出。

```python
def mtp_round(delivered_tokens, draft_s, verify_s, overhead_s, base_s_per_token):
    elapsed = draft_s + verify_s + overhead_s
    return {"seconds_per_output_token": elapsed / delivered_tokens,
            "speedup_vs_base": base_s_per_token * delivered_tokens / elapsed}
```

**思考题**：① `K` 从 2 增至 4 后验证 FLOPs 增长、接受数不变，什么条件下仍能提速？② 28 TOPS 若以 wall time 为分母，而峰值使用四芯 FP16 dense 口径，量化模型是否能直接比较？③ 若最终输出吞吐上升而 Target kernel 利用率下降，如何用 `t_d/t_v/t_o` 和接受数定位原因？

1. `K` 增至 4 而接受数不变时，只有其他成本下降得更多才可能提速，例如 Draft 批量化、Verify 多位置并行减少轮次等待或固定调度成本下降；如果每轮输出数与轮数均不变、额外 Verify/Draft 成本增加，则不会加速。用 `t_round/(accepted+bonus)` 实测判断。
2. 不能直接比较。wall time 包含 host 调度、搬运和同步，峰值只指特定 dtype 的理想算力；量化图实际 INT8/混精度操作还与 FP16 dense 峰值不同。应先统一 dtype、设备数、分子工作量、时间窗口，分别报 kernel 与端到端有效算力。
3. 将每轮耗时拆为 Draft `t_d`、Verify `t_v`、其余提交/调度 `t_o`，计算 `TPS=(accepted+bonus)/(t_d+t_v+t_o)`。若 Target kernel 利用率降但 `t_v` 占比降、接受数升或 `t_o` 降，输出吞吐可上升；逐轮对比可以定位是哪一项驱动。
