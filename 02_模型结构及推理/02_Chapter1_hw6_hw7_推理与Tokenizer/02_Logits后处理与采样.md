# 02｜Logits 后处理与采样

![generation 的张量 shape 流转图](../diagrams/generation.svg)


先读 [07_Inference](01_推理采样与自回归.md) 中的自回归循环、temperature 和 top-p。本页补普通生成时 `model forward → logits → token` 的工程链路，不涉及投机解码的验证/残差采样。

## 1. 从哪个位置取 logits

模型一次前向可能输出 `[B, S, V]`，每个位置都有词表分数。普通生成下一 token 只使用本轮末位置的 `[B, V]`；Prefill 结束与逐 token Decode 都遵守这个语义。先核对 position、batch/slot 和词表维，再查采样器。

## 2. 处理顺序与输出

典型链路是：

```text
原始 logits
  → logit bias / 禁用 token / 语法约束
  → 重复、频率、存在惩罚（依赖已生成历史）
  → 温度缩放
  → top-k、top-p 或 min-p 等候选截断（按实际配置）
  → 归一化并抽样 / greedy argmax
  → token_id、EOS 判断、回写下一轮输入
```

这是学习用流程图，**具体顺序以运行时 sampler chain 为准**；改变顺序通常会改变概率分布。`temperature=0` 通常走 greedy 分支，不能直接做 `logits / 0`。

[llama.cpp 的 sampler chain](../../speculative-decoding-study/repos/llama.cpp/common/sampling.cpp) 展示了 top-k、top-p、min-p、temperature、penalties 与最后的 distribution sampler 如何组合。阅读时从 `common_sampler_init` 的 chain 组装，追到 `common_sampler_sample`，记录每步输入是否仍是 logits、是否已经归一化，以及历史 token 在何时进入惩罚器。

[nano-vLLM 的 Sampler](../04_Chapter5_hw7_推理引擎/nano-vllm/nanovllm/layers/sampler.py) 则是更小的对照：它先把 logits 转 FP32，按 temperature 缩放并 softmax，随后用指数噪声的等价加权抽样形式取 argmax。它没有展示完整的 top-k/top-p/惩罚链，不能据此推断生产配置也没有这些步骤。

## 3. 对照 CS336 练习里的 top-p

[hw6 的 `top_p_sampling`](代码_hw6/inference.py) 先排序、累加、截断，再用 `torch.multinomial` 抽样。阅读重点是 top-p 应保留**累计概率首次越过阈值的 token**，至少保留一个候选。练习实现直接用 `cumsum > top_p` 清零，会把越界的那个 token 一并删掉；极端情况下候选全被删掉，归一化得到无效值。因此它适合用来识别边界条件，不宜原样作为生产采样器。原 [07_Inference](01_推理采样与自回归.md) 已有相关 bug 分析。

## 4. 与性能优化的关系

采样处理的是 `[B,V]` 而非模型的大矩阵；它的 FLOPs 通常不是主干算子的主要部分，但排序、全词表扫描、Host/Device 数据搬运及同步可能显著影响每 token 延迟。诊断时把 `model forward`、logits 传输、sampler chain、token 回写分段计时。尤其要比较 `B=1` 与批量生成、`top-k` 与 `top-p`、greedy 与随机采样，固定模型和输入长度。

采样结果也受数值精度影响：检查 logits 是否含 NaN/Inf，temperature 是否有效，截断后概率和是否大于 0。不要只凭最终文本不同就认定模型精度异常；先固定随机种子和采样参数，再比较原始 logits 与采样后分布。

## 5. 小练习

给定 logits `[2.0, 1.0, 0.0]`，手算 `temperature=1` 和 `0.5` 时的 softmax 分布，再分别做 `top-k=2`、`top-p=0.8`。记录候选集合、归一化概率和最终抽样输入；用 hw6 实现检查“首次越过阈值的 token”是否被保留。最后在 nano-vLLM 和 llama.cpp 中标出采样计算所在设备及 token 回传路径。

**参考解析：** `T=1` 时 softmax 约为 `[0.66524,0.24473,0.09003]`。top-k=2 保留前两项，重新归一化为 `[0.73106,0.26894]`；top-p=0.8 时首项 0.66524 未达阈值，前两项累计 0.90997，故也保留前两项并得到相同的归一化概率。

`T=0.5` 时 logits 变为 `[4,2,0]`，softmax 约为 `[0.86681,0.11731,0.01588]`。top-k=2 仍保留前两项，归一化为 `[0.88080,0.11920]`；top-p=0.8 时第一项已过阈值，只留首项，抽样输入为 `[1,0,0]`。检查 hw6 的实现时，应确认第一个使累计概率越过阈值的 token 没被 mask 掉。nano-vLLM/llama.cpp 的设备放置与 ID 回传路径以实际运行版本源码和 profiler 为准，不凭算法形式推断。

## 6. 从概率定义推导边界行为

原始 logits `z_i` 经温度 `τ>0` 后，`p_i=exp((z_i-m)/τ)/Σ_j exp((z_j-m)/τ)`，其中 `m=max(z)` 用于避免指数溢出。top-p 先按概率降序排列，再选最小的 `k` 使 `Σ_{i≤k}p_(i)≥p`；因此越过阈值的第 `k` 个必须保留。top-k 则直接保留排序前 `k` 个。过滤后再次归一化，才能用 multinomial 抽样。`τ→0` 的极限趋近 argmax，但工程上应显式走 greedy 分支，避免除零和并列最大值的实现歧义。

采样前模型输出 `[B,V]` 的 logits 常留在设备内存；若在 Host 上做排序，需要传回 `B×V×b` 字节，还可能强制同步。设备端融合 sampler 可只把 `[B]` token id 回传。无论放哪边，FP32 转换、logsumexp、排序或扫描的时间都应从模型 forward 分开量，尤其在单 token Decode 时。

```python
import torch

def sample_top_p(logits, temperature=1.0, top_p=0.9, generator=None):
    assert logits.ndim == 1 and temperature > 0 and 0 < top_p <= 1
    z = logits.float() / temperature
    probs = torch.softmax(z, dim=-1)
    ordered, ids = torch.sort(probs, descending=True)
    keep = torch.cumsum(ordered, 0) - ordered < top_p  # 保留首次越阈值项
    filtered = ordered * keep
    filtered = filtered / filtered.sum()
    local_id = torch.multinomial(filtered, 1, generator=generator)
    return ids[local_id]
```

**思考题**：① 若先 top-k 再 top-p，与反过来执行会总得到同一分布吗？构造三项概率反例。② 当所有 logits 都是 `-inf` 时上面代码会怎样？生产 sampler 应如何处理？③ 如果只有最终文本不同，如何判断差异来自模型 logits、后处理还是随机抽样？

1. **先 top-k 与先 top-p 一般不交换。**关键是截断后是否重新归一化。设原概率为 `[0.6,0.25,0.15]`、`k=2`、`p=0.7`，top-p 的规则是保留累计概率首次达到阈值的最短前缀。先 top-k 后，前两项归一化为 `[0.6/0.85,0.25/0.85]≈[0.706,0.294]`，再 top-p 只留第一项；先 top-p 时原首项 `0.6<0.7`，需保留前两项，再 top-k 仍保留两项。顺序改变了最终采样分布；若某实现不在中间归一化，则应按其具体定义重算。
2. 全为 `-inf` 时稳定 softmax 的 `max=-inf`，执行 `-inf-(-inf)` 得 NaN；Sampler 必须显式处理空候选集，例如报请求配置错误或回退至允许的 EOS/fallback token。不能将 NaN 概率传给 multinomial。
3. 固定 Prompt/模型输入，逐步 dump 原始 logits 与 top 候选；若 logits 已不同，查模型与 KV；若相同而过滤后概率不同，查温度、惩罚、top-k/p、dtype 与顺序；若概率相同但 ID 不同，固定 RNG 算法、seed 和随机流，再做多次分布检验。
