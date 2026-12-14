# 03｜Transformer、Q/K/V 与 Attention Tensor Shape

![qkv 的张量 shape 流转图](../diagrams/qkv.svg)

https://www.zhihu.com/question/445556653/answer/3254012065
https://zhuanlan.zhihu.com/p/647130255
## 一、学习目标

完成本课后，你应能：

1. 说明 Transformer Attention 中 Q、K、V 的作用；
2. 使用 `batch_size、sequence_length、hidden_size、num_heads、head_dim` 表示常见 Tensor shape；
3. 推导 Q/K/V、attention score 和 attention output 的 shape；
4. 理解为什么 Attention 的 score 矩阵会随序列长度平方增长；
5. 为后续 MHA、MQA、GQA、KV Cache 和长上下文优化打基础。

---

## 二、五个必须记住的英文全称

| 英文全称 | 含义 | 示例 |
|---|---|---|
| batch_size | batch size，一次处理多少条序列 | 2 |
| sequence_length | sequence length，序列中 token 数 | 128 |
| hidden_size | hidden size，总隐藏维度 | 768 |
| num_heads | attention head 数 | 12 |
| head_dim | 每个 head 的维度 | 64 |

通常：

$$
d_{\mathrm{model}}=n_{\mathrm{heads}}\,d_{\mathrm{head}}
$$

$d_{\mathrm{model}}$ 是隐藏宽度，$n_{\mathrm{heads}}$ 是头数，$d_{\mathrm{head}}$ 是每个头的宽度。这里采用将隐藏维度均分给各头的配置。

例如 `768 = 12 × 64`。

---

## 三、先看完整网络：Decoder-only Transformer 在做什么

对应 nano-vLLM 实际代码的结构图：

![nano-vLLM Qwen3 网络与 KV Cache 结构](09_nano-vllm网络结构.svg)

图中蓝色部分是 `models/qwen3.py` 的模型前向，绿色部分是 `engine/llm_engine.py`、`scheduler.py` 和 `model_runner.py` 的请求路径，橙色部分是 `layers/attention.py` 与 `block_manager.py` 的 KV Cache/block 管理。

在进入 Q/K/V 之前，先把一层语言模型放回完整数据流中。以常见的 decoder-only LLM 为例：

```text
文本
  │
  ▼
Tokenizer
  │  token ids: [batch_size, sequence_length]
  ▼
Token Embedding + Position Information（RoPE 通常在 Attention 内注入）
  │  hidden states X: [batch_size, sequence_length, hidden_size]
  ▼
┌──────────────── Transformer Block × num_layers ───────────────┐
│                                                               │
│  RMSNorm → QKV 投影 → 拆分 Attention Heads → RoPE              │
│                              │                                │
│                              ▼                                │
│                   QKᵀ / √head_dim → Causal Mask                     │
│                              │                                │
│                         Softmax → ×V                          │
│                              │                                │
│               输出投影 → Residual Add                         │
│                              │                                │
│                    RMSNorm → SwiGLU/MLP                       │
│                              │                                │
│                        Residual Add                            │
└───────────────────────────────────────────────────────────────┘
  │  hidden states: [batch_size, sequence_length, hidden_size]
  ▼
Final RMSNorm → LM Head（映射到词表）
  │  logits: [batch_size, sequence_length, vocabulary_size]
  ▼
取最后位置 logits[:, -1, :] → 采样/贪心 → 下一个 token
```

这里的 `num_layers` 是 Transformer block 层数，`vocabulary_size` 是词表大小。**本课只放大其中的 Attention 子图**；RMSNorm、SwiGLU、残差和 LM Head 先建立位置感，后续再分别展开。

### 3.1 一层 Transformer Block 的两条残差支路

可以把一层理解成“先混合 token 之间的信息，再独立加工每个 token 的通道”：

```text
X [batch_size, sequence_length, hidden_size]
 │
 ├── RMSNorm → Self-Attention → (+ X) ──► Y [batch_size, sequence_length, hidden_size]
 │                                      │
 │                                      └── RMSNorm → SwiGLU/MLP → (+ Y)
 │                                                               │
 └───────────────────────────────────────────────────────────────► Z [batch_size, sequence_length, hidden_size]
```

- Self-Attention 沿着 `sequence_length` 维度让当前位置读取上下文中的其他 token；
- SwiGLU/MLP 对每个 `[hidden_size]` 向量独立做通道变换，不直接混合不同 token；
- 两次 Residual Add 保持输入输出都是 `[batch_size, sequence_length, hidden_size]`，使很多层可以稳定堆叠。

### 3.2 Attention 子图：`hidden_size` 如何变成 `num_heads×head_dim`

```text
X [batch_size, sequence_length, hidden_size]
 │
 ├─ Wq ─► Q [batch_size, sequence_length, hidden_size] ─► reshape/transpose ─► [batch_size, num_heads, sequence_length, head_dim]
 ├─ Wk ─► K [batch_size, sequence_length, hidden_size] ─► reshape/transpose ─► [batch_size, num_heads, sequence_length, head_dim]
 └─ Wv ─► V [batch_size, sequence_length, hidden_size] ─► reshape/transpose ─► [batch_size, num_heads, sequence_length, head_dim]

Q [batch_size, num_heads, sequence_length, head_dim] × Kᵀ [batch_size, num_heads, head_dim, sequence_length]
                 │
                 ▼
          scores [batch_size, num_heads, sequence_length, sequence_length]
                 │ causal mask + softmax
                 ▼
          weights [batch_size, num_heads, sequence_length, sequence_length] × V [batch_size, num_heads, sequence_length, head_dim]
                 │
                 ▼
          head output [batch_size, num_heads, sequence_length, head_dim]
                 │ merge num_heads×head_dim
                 ▼
          [batch_size, sequence_length, hidden_size] → Wo → Attention output [batch_size, sequence_length, hidden_size]
```

因此 `hidden_size=num_heads×head_dim` 不是孤立的记忆公式，而是“一个 hidden vector 被切成 num_heads 个 head，每个 head 取 head_dim 个通道”的网络结构约束。

### 3.3 训练、Prefill 与 Decode 看到的网络有什么不同

网络结构相同，输入的 token 范围不同：

```text
训练：   一次输入整段序列，所有位置并行计算，使用 causal mask
Prefill：一次输入完整 prompt，建立整段 K/V Cache
Decode： 每步通常只输入 1 个新 token，读取历史 K/V Cache，生成下一个 token
```

```text
Prefill:
  prompt [batch_size, sequence_length] → Embedding → 多层 Block → logits [batch_size, sequence_length, vocabulary_size]
                                      └→ 保存 K/V Cache

Decode 第 t 步:
  new token [batch_size, 1] + position t
      → Embedding → 多层 Block
                    ├→ 新 Q 与历史 K/V 做 Attention
                    └→ 追加新的 K/V Cache
      → logits [batch_size, 1, vocabulary_size] → 下一个 token
```

这解释了后面会反复出现的两个工程事实：Prefill 更接近大矩阵计算，Decode 更频繁地读取 KV Cache；`scores` 的理论 shape 仍可用 `[batch_size, num_heads, sequence_length, sequence_length]` 理解，但工程实现会用 Flash Attention 和 Cache 专用路径避免显式保存完整矩阵。

---

## 四、Q、K、V 是什么

输入 hidden state 的 shape 通常是：

```text
X: [batch_size, sequence_length, hidden_size]
```

经过三组线性投影得到：

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

$X$ 的每一行对应一个 token。$W_Q,W_K,W_V$ 是按右乘约定书写的投影矩阵，输出 $Q,K,V$ 分别是查询、键和值。

投影后初始 shape 仍可写成：

```text
Q, K, V: [batch_size, sequence_length, hidden_size]
```

再拆成多个 attention head：

```text
[batch_size, sequence_length, hidden_size]
→ [batch_size, sequence_length, num_heads, head_dim]
→ transpose
→ [batch_size, num_heads, sequence_length, head_dim]
```

直观上：

- Q（Query）表示当前 token 想查询什么；
- K（Key）表示每个 token 可被匹配的特征；
- V（Value）表示被关注后实际取回的信息。

---

## 五、Attention 的 shape 推导

每个 head 内计算：

$$
S=\frac{QK^{\mathsf T}}{\sqrt{d_{\mathrm{head}}}}
$$

$Q$ 和 $K$ 是单个头的查询与键，$\mathsf T$ 表示转置，$d_{\mathrm{head}}$ 是每个头的特征数。$S_{ij}$ 表示查询位置 $i$ 与键位置 $j$ 的缩放点积分数。

Q 是 `[batch_size, num_heads, sequence_length, head_dim]`，K 转置后最后两维是 `[head_dim, sequence_length]`，因此：

```text
scores: [batch_size, num_heads, sequence_length, sequence_length]
```

最后两个 `sequence_length` 的含义分别是：

```text
query token 位置 × key token 位置
```

对 score 做 softmax 后，shape 不变：

$$
P=\mathrm{softmax}(S,\mathrm{dim}=-1),\qquad P\in\mathbb{R}^{B\times N_h\times T\times T}
$$

$P$ 是将分数 $S$ 沿最后一维归一化得到的权重。$B$ 是批大小，$N_h$ 是头数，两个 $T$ 依次表示查询长度和键长度（本例都是整段序列长度）。

再与 V 相乘：

$$
O=PV,\qquad (B,N_h,T,T)\times(B,N_h,T,d_h)\longrightarrow(B,N_h,T,d_h)
$$

$O$ 是各头的输出，$P$ 是权重，$V$ 是值。每个批次、每个头独立做矩阵乘法，沿键位置求和；$B,N_h,T,d_h$ 依次是批大小、头数、序列长度和每头特征数。

将 head 合并后：

```text
[batch_size, num_heads, sequence_length, head_dim]
→ transpose → [batch_size, sequence_length, num_heads, head_dim]
→ reshape → [batch_size, sequence_length, hidden_size]
```

---

## 六、为什么长序列 Attention 很贵

score 的 shape 是 `[batch_size, num_heads, sequence_length, sequence_length]`。当序列长度从 `sequence_length` 变成 `2×sequence_length` 时，score 元素数量从 `sequence_length²` 变为 `(2S)²=4S²`。

这也是长上下文训练和 Prefill 阶段的主要计算/显存挑战之一。后续会学习 KV Cache、GQA 和 PagedAttention 如何缓解其中一部分成本。

---

## 七、带做例题

设：

```text
batch_size = 2
sequence_length = 128
hidden_size = 768
num_heads = 12
head_dim = 64
```

则：

```text
X:      [2, 128, 768]
Q/K/V:  [2, 128, 768]
split:  [2, 128, 12, 64]
Q/K/V:  [2, 12, 128, 64]
scores: [2, 12, 128, 128]
output: [2, 12, 128, 64]
merge:  [2, 128, 768]
```

---

## 八、常见 shape 错误

| 现象 | 常见原因 |
|---|---|
| `hidden_size` 无法拆为 `num_heads×head_dim` | head 数与 head dim 配置不匹配 |
| Q 与 K 矩阵乘法报错 | 转置维度错误，最后两维不是 `[sequence_length, head_dim] × [head_dim, sequence_length]` |
| attention mask 广播失败 | mask 的 `[batch_size, 1, sequence_length, sequence_length]` 与 score 的 `[batch_size, num_heads, sequence_length, sequence_length]` 不兼容 |
| 显存突然增大 | score `[batch_size, num_heads, sequence_length, sequence_length]` 随 sequence_length 的平方增长 |

---

## 九、本课练习

### 第 1 题｜维度关系

若 `hidden_size=1024`、`num_heads=16`，每个 head 的维度 `head_dim` 是多少？

**我的回答：**
head_dim=64

**批改：正确。**

$$
d_{\mathrm{head}}=\frac{d_{\mathrm{model}}}{n_{\mathrm{heads}}}=\frac{1024}{16}=64
$$

$d_{\mathrm{model}}=1024$ 是隐藏宽度，$n_{\mathrm{heads}}=16$ 是等宽头的数量，$d_{\mathrm{head}}=64$ 是分给每个头的特征数。

**参考解析：** **维度。**`1024/16=64`；必须同时保证隐藏宽度能被 head 数整除。若是 GQA，Q 头数与 KV 头数可不同，不能把 KV 头数误代入此式。

### 第 2 题｜Q/K/V shape

`batch_size=4`、`sequence_length=64`、`hidden_size=512`、`num_heads=8`。拆分并转置后，Q 的 shape 是什么？

**我的回答：**
题目条件不清楚，直接帮我作答

**批改：未完成。** 条件已经足够，需要先拆分再转置：

```text
Q 投影后：       [4, 64, 512]
拆成 8 个 head： [4, 64, 8, 64]
transpose(1,2)：  [4, 8, 64, 64]
```

**参考解析：** **Q shape。**`[B,S,D]=[4,64,512]` 投影后，拆成 `[4,64,8,64]`，再转为 `[B,H,S,Dh]=[4,8,64,64]`。

### 第 3 题｜score shape

沿用第 2 题，attention score 的 shape 是什么？

**我的回答：**
和输入 hidden state 的形状一样 `batch_size sequence_length hidden_size`？

**批改：错误。** score 表示每个 query 位置和每个 key 位置之间的分数，不再保留 `hidden_size=512`，正确 shape 是：

```text
Q:       [4, 8, 64, 64]
Kᵀ:      [4, 8, 64, 64]  # 最后两维理解为 [head_dim, sequence_length] 后参与矩阵乘法
scores:  [4, 8, 64, 64]
```

最后两个 `64` 分别是 query token 位置和 key token 位置。

**参考解析：** **score shape。**`Q@Kᵀ` 把 head_dim 约掉，得到 `[4,8,64,64]`；后两维分别表示 query 位置、key 位置，不是隐藏宽度。

### 第 4 题｜长序列

若 sequence_length 从 256 增至 512，score 矩阵元素数量变为原来的几倍？为什么？

**我的回答：**
4倍，Q乘K的转置过程中sequence_length*sequence_length

**批改：正确。** `sequence_length` 变为 2 倍时，score 的两个序列维度都变为 2 倍，所以元素数量变为 `2×2=4` 倍。

**参考解析：** **长度翻倍。**全注意力 score 有 `B×H×S×S` 个元素，`S:256→512` 使元素数变为四倍；滑窗/块稀疏注意力的实际存储不一定遵循完整矩阵公式。

## 十、通过标准

- 能从 `hidden_size=num_heads×head_dim` 推导 head dim；
- 能写出 Q/K/V 和 score 的 shape；
- 能解释 score 随 sequence_length² 增长的原因。

完成后先做章节评估；未达标时只在本文追加夯实内容。接着学习 Attention、RoPE、SwiGLU 与 Block；完成本章后再进入 MHA、MQA、GQA 与 KV Cache 专项。

---

## 十一、代码结合练习（不运行模型）

本节的代码路线和后续工具映射见 `AI_NPU代码结合学习地图.md`。完成前面四道 shape 题后，再用下面的观察卡把公式连接到实现；只需阅读，不修改或执行任何外部项目。

阅读顺序：

1. CS336 笔记：`llm_learning/cs336_note_and_hw-main/课后笔记/05_Attention.md`；
2. nano-vLLM：`02_模型结构及推理/04_Chapter5_hw7_推理引擎/nano-vllm/nanovllm/models/qwen3.py` 与 `02_模型结构及推理/04_Chapter5_hw7_推理引擎/nano-vllm/nanovllm/layers/attention.py`；
3. ModelZoo：`llm_learning/houmo-examples-xh2/apis/inferences/qwen3/README.MD`。

### L2.1 代码观察卡

```markdown
- QKV 在 nano-vLLM 中的切分位置：不知，这里补充上建议代码实现并讲解
- RoPE 应用于：不知道  给出建议代码实现并讲解
- Prefill 与 decode 的 Attention 路径分别是：不知道  给出建议代码实现并讲解
- `scores [batch_size, num_heads, sequence_length, sequence_length]` 在工程实现中为什么不显式长期保存在 HBM：因为会更新吖
```

提示：先找 `qkv.split(...)`、RoPE 调用和 `context.is_prefill` 分支。最后一题的关键词是 Flash Attention 的分块计算与避免把完整 score 矩阵写回高带宽内存。

**参考解析：** **代码观察卡。**投影结果沿最后一维按 `q_size,kv_size,kv_size` 拆分；RoPE 仅作用于 Q/K。Prefill 处理多个 query 位置并写入新 KV，Decode 通常每序列少量 query 读取历史 KV；Flash/Paged 内核分块计算局部 score，维护在线 softmax 累积量，避免将完整 `[B,H,S,S]` 写回 HBM。具体分支以当前 backend 源码为准。

### 逐行注释版：QKV 到 Attention

来源：`02_模型结构及推理/04_Chapter5_hw7_推理引擎/nano-vllm/nanovllm/models/qwen3.py`。

```python
qkv = self.qkv_proj(hidden_states)                            # [..., q_size + kv_size + kv_size]
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)  # 沿 hidden 维拆成 Q/K/V
q = q.view(-1, self.num_heads, self.head_dim)                  # Q: [token, Q_heads, head_dim]
k = k.view(-1, self.num_kv_heads, self.head_dim)              # K: [token, KV_heads, head_dim]
v = v.view(-1, self.num_kv_heads, self.head_dim)              # V: [token, KV_heads, head_dim]
q, k = self.rotary_emb(positions, q, k)                       # 只给 Q/K 注入位置信息
o = self.attn(q, k, v)                                        # 计算 Attention，不把 V 送进 RoPE
output = self.o_proj(o.flatten(1, -1))                        # 合并 head 维，再做输出投影
```

注意 `-1` 代表把前面的 token 维自动推断出来；真正排查 shape 时，必须把它还原成具体的 `batch、sequence_length` 或扁平 token 数。

---

## 十二、本轮批改与夯实

本轮核心题独立完成情况为 2/4；第 2、3 题都集中在“拆头后最后两维”和“score 的两个 sequence_length”上，所以本节暂不通过，先做下面的夯实。

### 12.1 用一个最小例子固定三种 shape

设 `batch_size=1、sequence_length=3、hidden_size=8、num_heads=2、head_dim=4`：

```text
X                         [1, 3, 8]
Q/K/V 投影后               [1, 3, 8]
view 成 head               [1, 3, 2, 4]
transpose(1, 2)            [1, 2, 3, 4]
Q × Kᵀ                     [1, 2, 3, 3]
softmax 后                 [1, 2, 3, 3]
attention weights × V      [1, 2, 3, 4] # V=[1, 2, 3, 4]
merge heads                [1, 3, 8]
```

记忆方法：

```text
[batch_size, sequence_length, hidden_size]       是 token 表示；
[batch_size, num_heads, sequence_length, head_dim]     是按 head 排列的 Q/K/V；
[batch_size, num_heads, sequence_length, sequence_length]     是 token 位置对 token 位置的关系，不是 hidden 表示。
```

### 12.2 代码观察卡标准答案

#### QKV 在哪里切分

文件：`02_模型结构及推理/04_Chapter5_hw7_推理引擎/nano-vllm/nanovllm/models/qwen3.py`，`Qwen3Attention.forward`：

```python
qkv = self.qkv_proj(hidden_states)
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
q = q.view(-1, self.num_heads, self.head_dim)
k = k.view(-1, self.num_kv_heads, self.head_dim)
v = v.view(-1, self.num_kv_heads, self.head_dim)
```

注意这里是 GQA：`num_heads` 可以大于 `num_kv_heads`。因此不能机械地认为 Q、K、V 的 head 数一定相同。

#### RoPE 应用在哪里

同一个 `forward` 中：

```python
q, k = self.rotary_emb(positions, q, k)
```

RoPE 作用于 Q 和 K，不作用于 V。它用 `positions` 将位置信息旋转进 Q/K，使注意力分数携带相对位置信息。

#### Prefill 与 Decode 的实际路径

文件：`02_模型结构及推理/04_Chapter5_hw7_推理引擎/nano-vllm/nanovllm/layers/attention.py`：

```python
if context.is_prefill:
    o = flash_attn_varlen_func(...)
else:
    o = flash_attn_with_kvcache(...)
```

其中 `ModelRunner.run` 在 `model_runner.py` 中通过：

```python
input_ids, positions = (
    self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
)
```

选择输入准备路径。Prefill 处理 prompt 的一段或多段 token；Decode 通常每条序列只处理最新的一个 token，并读取历史 KV Cache。

#### 为什么不长期保存完整 `scores [batch_size, num_heads, sequence_length, sequence_length]`

“因为会更新”不是主要原因。正确原因是：完整 score 矩阵的大小随 `sequence_length²` 增长，若写回 HBM，会产生很大的显存占用和读写流量。Flash Attention 使用分块计算，在片上存储中逐块完成 `QKᵀ → softmax → V`，只保留必要的中间结果和输出，避免长期保存完整 score 矩阵。

### 12.3 第一次复测

1. `batch_size=2、sequence_length=16、hidden_size=256、num_heads=8` 时，`head_dim` 是多少？
答：46

**批改：错误。** `head_dim=hidden_size/num_heads=256/8=32`。这里不需要使用 `batch_size` 和 `sequence_length`；它们不会参与 head dim 的计算。

2. 同一组参数，Q/K/V transpose 后的 shape 是什么？
答：`batch_size head_dim sequence_length num_heads`

**批改：错误。** 固定顺序是 `[batch_size, num_heads, sequence_length, head_dim]`，代入数值为 `[2,8,16,32]`。`head_dim` 在最后，不是第二维。

3. score 的 shape 是什么？最后两个维度分别表示什么？
答：`batch_size head_dim sequence_length num_heads`，序列长度、头数

**批改：错误。** 固定顺序是 `[batch_size, num_heads, sequence_length, sequence_length]`，代入数值为 `[2,8,16,16]`。最后两个维度分别表示 query token 位置和 key token 位置；head 数是第二维 `num_heads`。

4. 在 nano-vLLM 中，哪一个分支调用 `flash_attn_with_kvcache`？
答：decode

**批改：正确。** Decode 每次处理新 token，并通过 `flash_attn_with_kvcache` 读取历史 KV Cache。

四题达到至少 3 题正确，并能说出第 2、3 题的 shape 推导后，才进入 MHA、MQA、GQA 与 KV Cache 的正式学习。

本轮结果为 1/4，未达到通过标准，暂不进入下一段。

### 12.4 第二轮夯实：只固定两个模板

先只记下面两行，不要重新排列字母：

```text
Q/K/V 拆头并转置后： [batch_size, num_heads, sequence_length, head_dim]
Attention score：     [batch_size, num_heads, sequence_length, sequence_length]
```

推导时按以下顺序填空：

```text
第 1 步：head_dim = hidden_size / num_heads
第 2 步：把 batch_size、num_heads、sequence_length、head_dim 填入 [batch_size, num_heads, sequence_length, head_dim]
第 3 步：score 保留 batch_size、num_heads，把最后的 head_dim 换成所有 key 位置 sequence_length
```

#### 第二轮复测

给定 `batch_size=3、sequence_length=10、hidden_size=128、num_heads=4`：

1. `head_dim` 是多少？

**我的回答：**
32

**批改：正确。** `head_dim=hidden_size/num_heads=128/4=32`。

2. Q/K/V 拆头并转置后的 shape 是什么？

**我的回答：**
3 4 10 32

**批改：正确。** 按 `[batch_size, num_heads, sequence_length, head_dim]` 排列即 `[3,4,10,32]`。

3. Attention score 的 shape 是什么？最后两个维度分别表示什么？

**我的回答：**
3 4 10 10

**批改：shape 正确，解释未完成。** `[3,4,10,10]` 正确；还需要说明最后两个 `10` 各自表示什么。

**请补答：** `sequence_length_query=10` 表示________；`sequence_length_key=10` 表示________。

**我的补答：** 序列长度 Q；序列长度 K。

**批改：正确。** 更完整地说：

- `sequence_length_query` 表示发起查询的 query token 位置，对应 score 矩阵的行；
- `sequence_length_key` 表示被查询、被比较的 key token 位置，对应 score 矩阵的列；
- `score[..., query_position, key_position]` 表示该 query token 对该 key token 的注意力分数。

例如 `score [3,4,10,10]` 中，对每个 batch、每个 head，都有一张 `10×10` 的位置关系表：10 个 query 位置分别与 10 个 key 位置计算分数。

### 12.5 本专题最终评估

第二轮复测为 **3/3 完整正确**：

- `head_dim=32`；
- Q/K/V shape 为 `[3,4,10,32]`；
- score shape 为 `[3,4,10,10]`，并能区分 query 位置与 key 位置。

**结论：本专题通过。** 接着学习 Attention、RoPE、SwiGLU 与 Block；完成本章后再进入 MHA、MQA、GQA 与 KV Cache 专项。后续仍会在新 shape 中间隔复习 query/key 两个序列维度的语义。
