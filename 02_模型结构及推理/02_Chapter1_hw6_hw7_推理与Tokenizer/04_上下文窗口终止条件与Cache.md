# 04｜上下文窗口、终止条件与 Cache 的一致性

前置：本目录 01～03 的自回归、logits 后处理与受控实验。本篇对照 [LLMs-from-scratch 第 5 章 `generate`](https://github.com/rasbt/LLMs-from-scratch/blob/main/pkg/llms_from_scratch/ch05.py) 与 [nano-vLLM 的 Sequence/Scheduler](../04_Chapter5_hw7_推理引擎/nano-vllm/nanovllm/engine/sequence.py)，补齐生成循环的边界条件。

![从输入 ids 到下一个 token 的 shape 流转图](../diagrams/generation.svg)

## 1. 区分三个长度

| 量 | 含义 | 例子 |
| --- | --- | --- |
| `prompt_len` | 用户输入 token 数 | 128 |
| `processed_len` | 已参与模型计算、状态已写入的位置数 | 首次 Prefill 后为 128 |
| `generated_len` | 已输出的新 token 数 | 第一次采样后为 1 |

第一次采样后，`generated_len=1`，但刚采样得到的新 token 还未必写入 KV Cache；下一轮 Decode 送入这个 token 才会写。`position_id` 应与**本轮输入 token 的真实位置**一致，不能简单用 `generated_len` 代替。Batch 中各请求的长度也可能不同。

## 2. 教材重算与缓存路径

教材的简单生成器将增长的 ids 截到 `context_size` 内，再整段前向，最后取 `logits[:, -1, :] [B,V]`。这让循环易懂，却重复计算历史 token。缓存路径先对 prompt 做 Prefill，随后通常每轮只送 `[B,1]` 的新 token，历史 K/V 从状态读取。两条路径使用相同的 prompt、权重、位置和采样前 logits 时，结果应在浮点容差内一致。

若输入超过上下文上限，**裁剪 ids、裁剪/重建 Cache、更新 position id 与 attention mask 必须一起设计**。不能只做 `idx[:, -context_size:]` 而让缓存继续保留旧前缀。模型的 RoPE 扩展能力、滑动窗口策略与绝对位置 embedding 也不能互相套用。

## 3. 停止条件发生在采样之后

一轮处理通常是 `模型 → 最后位置 logits → 温度/过滤 → 采样 token → 判断 EOS/停止词/长度 → 提交状态`。贪心与随机采样都必须处理 EOS。`max_new_tokens` 限制的是新生成 token 数，`max_model_len` 限制的是模型可见总长度；二者不是同一个值。多请求服务还要逐请求更新 `FINISHED`，避免一个请求结束导致整个 batch 停止。

## 4. 练习：同前缀对照

用固定输入分别跑全量重算和缓存 Decode，记录每轮 `input_ids.shape、position_ids、processed_len、cache_len、logits.shape、sampled_token`。先固定贪心以排除采样随机性；出现分叉时比较**首次不一致的 logits**，再查位置、mask、Cache 写入和采样配置。随后把 `context_size` 调小，明确你的实现是报错、停止还是重建状态，并验证行为可复现。

**参考解析：** 固定贪心，逐轮记录两条实现的输入 shape、position、Cache 长度和原始 logits；只要首次分叉就先查 Prompt/tokenization、mask 和 KV，再查采样。缩小上下文时明确是停止、报错还是重建窗口，不允许静默保留被裁掉的历史状态。

## 5. 为何长度边界是状态问题

全量重算在第 `t` 轮重新处理 `S+t` 个位置，线性投影的累计工作量随输出长度近似二次增长；Cache 让历史 K/V 只算一次，但 Decode 仍须读取长为 `L` 的历史。单层 GQA 的逻辑历史读取量约 `2 B L n_kv d b` 字节。若只裁剪输入 ids 而不调整 Cache，Attention 仍看得到被裁掉的 token，产生语义不一致。绝对位置 embedding 的重算裁剪可能重编号；RoPE 的窗口策略通常还要保留原位置语义，不能把两者混成一条规则。

生成时的状态流是 `本轮 ids/position → 模型投影 → 本轮 K/V 写入 HBM Cache → Attention 读取逻辑可见前缀 → logits → 采样 → EOS/长度检查 → 调度下一轮`。在多请求引擎中，`generated_len` 与 `processed_len` 分别存储，Scheduler 按请求更新，不能使用一个全局循环计数。接近 `max_model_len` 时，应由明确策略决定拒绝、停止或重建；静默越界会使 mask、position 与物理 Cache 表不一致。

```python
def next_step(processed_len, generated_len, max_model_len, max_new_tokens, sampled_id, eos_id):
    # sampled_id 已被交付，但它的 KV 尚未必写入
    generated_len += 1
    stop = (sampled_id == eos_id or generated_len >= max_new_tokens
            or processed_len >= max_model_len)
    return generated_len, stop
```

这段只表示停止判定，真实实现还需校验**下一轮将送入的 token**是否有合法 position。**思考题**：① `processed_len=prompt_len`、`generated_len=1` 时，Cache 中是否已经有首个输出 token？② 因果窗口裁剪与普通最大长度停止，对后续 logits 的语义有何不同？③ 某批次一条请求 EOS、另一条未结束，调度器应如何更新各自的 Cache 所有权？

1. **已采样但尚未处理。**`processed_len=prompt_len`、`generated_len=1` 表示第一枚输出 token 已选出并交付，但它尚未作为输入执行下一次 Decode，因此通常尚未写入 KV Cache。下一步要送入它，使用的 position 是 `prompt_len`；同时检查该位置是否小于 `max_model_len`。
2. **窗口裁剪与停止不同。**裁剪窗口后仍可生成，但后续 logits 只应依赖新窗口可见的历史；必须一起更新 Cache、mask、position/滑窗映射。达到普通最大长度而停止则不再生成下一个 token，不存在新的条件分布。只裁剪输入 ids 而保留旧 KV 会让两条路径语义不一致。
3. **各请求独立完成。**EOS 请求标记 `FINISHED`，不再提交新 token、申请 KV 或参与下一轮 Decode；若允许会话复用，可按策略保留其已提交 KV，否则释放其物理块并更新引用计数。另一条尚未结束的请求继续调度，不受此请求 EOS 影响。多请求 Cache 所有权和计数必须逐请求更新。
