# 03｜MAC、FLOPs、Ops 与理论峰值算力

## 一、学习目标

完成本课后，你应能：

1. 区分 MAC、FLOP、FLOPs、FLOP/s、Ops、TOPS；
2. 根据核心数、每周期 MAC 数和时钟频率计算理论峰值；
3. 识别厂商“1 MAC = 2 Ops”的统计口径；
4. 用实测吞吐计算算力利用率；
5. 理解峰值算力不等于端到端实际性能。

---

## 二、先统一单位

### 1. 什么是 MAC

MAC 是 **Multiply-Accumulate**，即一次乘法加一次累加：

```text
acc = acc + a × b
```

矩阵乘法、卷积和全连接层的大量核心工作都是 MAC。

### 2. MAC 与 Ops

很多芯片厂商按以下口径统计：

```text
1 MAC = 1 次乘法 + 1 次加法 = 2 Ops
```

因此同一硬件的数字可能写成两种形式：

```text
8 TMAC/s = 16 TOPS（若 1 MAC 按 2 Ops 统计）
```

看性能资料时必须先确认口径，否则数字会相差 2 倍。

### 3. FLOPs 是计算量，FLOP/s 是速度

**FLOP** 是一次浮点运算（floating-point operation）。在模型性能讨论中，**FLOPs** 常用来表示一次推理或一个算子的浮点运算总量，例如 `80 GFLOPs`。**FLOP/s** 则表示每秒能完成多少浮点运算，例如 `20 TFLOP/s`。后者也常写作 `TFLOPS`，但在公式中用 `/s` 更不易混淆。

对浮点矩阵乘法，若把一次乘法和一次加法分别计数，约定 `1 MAC ≈ 2 FLOPs`。例如 `[M,K] @ [K,N]`：

```text
MACs = M × K × N
FLOPs ≈ 2 × M × K × N
```

以 `M=256, K=N=5120` 为例，计算量约 `6.71 GMAC = 13.42 GFLOPs`。若设备对此类运算的**持续**吞吐是 `2 TFLOP/s`，仅计算部分的理想时间下限约为 `13.42 GFLOPs / 2 TFLOP/s = 6.71 ms`；还需另算访存、启动和同步时间。

**INT8 MAC 是整数运算**：按两次运算计可写为 `2 Ops`，不能称为 `2 FLOPs`。比较芯片指标时，FP16 的 TFLOP/s 与 INT8 的 TOPS 要分开，并核对稀疏与乘加计数口径。Bias、Norm、Softmax 等也有运算量，上面的矩阵公式只覆盖主要乘加。

### 4. 常用数量级

| 单位 | 含义 |
|---|---|
| MHz | 每秒百万个时钟周期 |
| GHz | 每秒十亿个时钟周期 |
| GMAC/s | 每秒十亿次 MAC |
| TMAC/s | 每秒万亿次 MAC |
| GFLOPs | 十亿次浮点运算，表示工作量 |
| TFLOP/s | 每秒万亿次浮点运算，表示吞吐 |
| TOPS | 每秒万亿次运算 |

```text
1 GHz = 10⁹ cycle/s
1 GFLOPs = 10⁹ 次浮点运算
1 TFLOP/s = 10¹² 次浮点运算/秒
1 TOPS = 10¹² Ops/s
```

---

## 三、峰值算力公式

若 NPU 有：

- `C` 个计算核心；
- 每个核心每周期完成 `M` 个 MAC；
- 主频为 `f` Hz；

则：

```text
MAC/s = C × M × f
Ops/s = MAC/s × 2       （仅当厂商采用 1 MAC = 2 Ops）
TOPS = Ops/s / 10¹²
```

### 带做例题

某 NPU 有 16 个计算核心，每个核心每周期完成 512 个 INT8 MAC，主频 1 GHz。

```text
MAC/s = 16 × 512 × 1×10⁹
      = 8.192×10¹² MAC/s
      = 8.192 TMAC/s

Ops/s = 8.192×10¹² × 2
      = 16.384×10¹² Ops/s
      = 16.384 TOPS
```

若实测 INT8 吞吐是 8 TOPS：

```text
利用率 = 实测 TOPS / 理论 TOPS
       = 8 / 16.384
       ≈ 48.8%
```

---

## 四、为什么实测通常低于峰值

理论峰值假设所有计算核心每个周期都在执行目标精度的有效 MAC。真实模型经常做不到，因为还会受到以下因素限制：

- 内存带宽不足，计算核心在等数据；
- 小算子、分支、同步和 launch 开销；
- layout conversion、reshape 或 CPU fallback；
- 非目标精度算子，或无法融合的图结构；
- batch 太小、shape 不规则，导致阵列利用率低。

因此 TOPS 是硬件上限，不是任何模型都能达到的保证值。

---

## 五、精度口径必须匹配

芯片常分别给出 INT8、FP16、BF16 或稀疏模式的峰值。比较时至少确认：

```text
精度是否一致
MAC/OPS 统计口径是否一致
是否使用稀疏、结构化稀疏或特殊加速模式
频率与功耗模式是否一致
```

例如 INT8 的 16 TOPS 不能直接当作 FP16 的 16 TOPS，也不能直接推断某个端到端模型延迟。

---

## 五点五、nano-vLLM 代码观察：Linear 的理论 MAC 估算入口

来源：[nano-vLLM 的 linear.py](../02_模型结构及推理/04_Chapter5_hw7_推理引擎/nano-vllm/nanovllm/layers/linear.py)。nano-vLLM 通过 `F.linear` 调用底层 GEMM；课程中可用输入输出 shape 估算它的理论工作量。完整模型的估算练习见[模型计算量与实测延迟](../07_性能Debug/02_Transformer_Block计算量算例.md)。

```python
def forward(self, x: torch.Tensor) -> torch.Tensor:                # x[..., input_size]
    return F.linear(x, self.weight, self.bias)                     # 输出 [..., output_size]
```

若 `x` 展平后有 `M` 个 token、输入维度为 `K`、输出维度为 `N`：

```python
macs = M * K * N                                                   # 每个输出元素完成 K 次乘加
ops = 2 * macs                                                     # 约定一次乘法和一次加法算 2 Ops
```

这里的 `ops` 只是理论工作量；若 `F.linear` 实际执行的是浮点乘加，可按同一约定把它称作近似 FLOPs。它不是实测吞吐，还要受到 dtype、带宽、kernel 利用率和并行度影响。这正是峰值 TOPS/TFLOP/s 不能直接换算为模型 tokens/s 的代码入口。

---

## 六、本课练习

### FLOPs 补充题｜工作量与吞吐

一个 FP16 Linear 的输入展平后为 `[128,4096]`，权重为 `[4096,8192]`。按 `1 MAC≈2 FLOPs` 计算该层的 GMAC 与 GFLOPs。若持续吞吐为 `4 TFLOP/s`，仅计算部分的理想时间下限是多少？如果相同 shape 改为 INT8，为什么不能再把结果称为 FLOPs？

### 第 1 题｜口径换算

若芯片吞吐为 `6 TMAC/s`，厂商采用 `1 MAC = 2 Ops`，它应标为多少 TOPS？

**我的回答：**


### 第 2 题｜峰值计算

某加速器有 8 个核心，每个核心每周期完成 256 个 INT8 MAC，频率为 1.2 GHz。请计算：

1. 每秒 MAC 数；
2. TMAC/s；
3. 若 1 MAC = 2 Ops，对应 TOPS。

**我的回答：**


### 第 3 题｜利用率

第 2 题加速器实测为 3 TOPS。按相同口径计算利用率。

**我的回答：**


### 第 4 题｜工程判断

某芯片宣传 INT8 32 TOPS，但一个模型实测只有 5 TOPS。请列出两个不能直接认定“硬件性能虚标”的原因。

**我的回答：**


## 七、通过标准

- 能独立完成 MAC、FLOPs、Ops 和 TOPS 换算，并区分工作量与每秒吞吐；
- 能正确计算峰值与利用率；
- 能解释理论峰值和实际性能之间的差异。

完成后先评估；未达标时只在本文追加夯实内容。下一节学习内存带宽、Arithmetic Intensity 与 Roofline。

---

## 八、自学补充：理解峰值算力时还应知道什么

### 1. 计算阵列如何提高 MAC 吞吐

NPU、GPU Tensor Core 或 AI ASIC 通常不是逐个执行标量乘法，而是同时处理成批的矩阵元素。常见实现包括 SIMD/SIMT 向量单元、矩阵乘法单元和 systolic array（脉动阵列）。它们的共同目标是在一个周期内并行完成大量 MAC。

峰值 TOPS 的本质就是：并行单元数量 × 每个单元每周期 MAC 数 × 频率。实际模型必须有足够规则的矩阵/卷积形状，才能让这些单元保持忙碌。

### 2. batch、shape 与利用率

小 batch、小矩阵、动态 shape 或大量细碎算子，常使矩阵单元未被填满。即使峰值算力很高，利用率也可能很低。

```text
大而规则的 GEMM / Conv → 通常更接近峰值
小而零碎的算子序列 → 常受调度、同步、访存影响
```

### 3. 频率、功耗与温度

峰值公式中的频率并不总是固定。不同功耗模式、温度限制、DVFS（动态调压调频）和多租户竞争都可能降低实际频率。因此性能测试应记录精度、频率/功耗模式、batch、shape 和测量窗口。

### 4. 稀疏峰值

部分芯片会给出“结构化稀疏”下的更高 TOPS。只有模型权重或激活满足指定稀疏模式、编译器也启用对应路径时，才可能接近该数字。与普通 dense INT8 TOPS 比较时必须分开记录。

### 5. 读 profiler 时的常用字段

| 字段 | 含义 |
|---|---|
| latency | 单次执行耗时 |
| throughput | 单位时间完成的任务数或 token 数 |
| achieved TOPS | 实测计算吞吐 |
| utilization | 实测吞吐 / 理论峰值 |
| memory bandwidth | 实测数据搬运吞吐 |
| occupancy / array utilization | 计算阵列的忙碌程度 |

不要只看一个 TOPS 数字。端到端性能还要结合 CPU 预处理、H2D/D2H、图执行、fallback 与后处理。

### 6. 自学结论

峰值算力是硬件上限，描述“最多能做多少计算”；它本身不说明一个模型为何慢。下一课通过带宽和 Roofline 补齐这个判断。
