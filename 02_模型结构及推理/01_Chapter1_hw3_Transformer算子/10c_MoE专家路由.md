# 10.3｜MoE：从路由分数到专家输出

Mixture of Experts（MoE）在 Transformer 的前馈支路为每个 token 选择专家。一个 token 可以交给多个专家，一个专家也可以接收来自同一批次不同位置的 token。实现需要保留原始 token 下标，才能把各专家的结果加回正确位置。

![MoE 路由、专家分发和输出合并](../diagrams/moe.svg)

## Router 对每个 token 独立选择专家

$$
s_t=W_R x_t,\qquad I_t=\mathrm{TopKIndices}(s_t,k),\qquad
p_{t,e}=\frac{\exp(s_{t,e})}{\sum_{j\in I_t}\exp(s_{t,j})}\quad(e\in I_t)
$$

<i>x<sub>t</sub></i> 是 token <i>t</i> 的隐藏向量，<i>W<sub>R</sub></i> 是路由权重，<i>s<sub>t</sub></i> 包含全部 <i>E</i> 个专家的分数。<i>I<sub>t</sub></i> 保存这次选中的 <i>k</i> 个专家编号，<i>p<sub>t,e</sub></i> 是专家 <i>e</i> 的混合权重，<i>j</i> 遍历入选专家。源码先对 scores 做 topk，再对 topk_scores 做 softmax。例如分数为 <i>(2,1,0)</i> 且 <i>k=2</i> 时，前两位专家的权重约为 0.731 和 0.269。

## 专家计算与合并

$$
f_e(x)=W_{3,e}\big[\mathrm{SiLU}(W_{1,e}x)\odot(W_{2,e}x)\big],
\qquad y_t=\sum_{e\in I_t}p_{t,e}f_e(x_t)
$$

<i>W<sub>1,e</sub></i>、<i>W<sub>2,e</sub></i> 将隐藏宽度 <i>D</i> 投影到专家中间宽度 <i>F</i>，<i>W<sub>3,e</sub></i> 投影回 <i>D</i>。<i>⊙</i> 是逐元素乘法。<i>f<sub>e</sub></i> 是专家输出，<i>y<sub>t</sub></i> 是同一 token 的加权和。源码把批次和序列维展平，用 `index_select` 取某专家收到的 token，再用 `index_add_` 累加到原行。若直接覆盖输出，一个 token 只会留下最后一位专家的贡献。

$$
N_{\mathrm{weights}}=DE+3EDF,\qquad
C_{\mathrm{linear/token}}\approx 2DE+6kDF
$$

<i>N</i> 统计本例无偏置 router 和所有专家的权重个数。<i>C</i> 按一次乘加计两个 FLOP，仅估算每 token 的线性层运算。第一项对应 router 对全部专家打分，第二项对应入选专家的三个投影。实际延迟还受 gather、加权合并以及每个专家收到多少 token 影响。该教学实现逐专家循环，在多芯部署中还需对照实际 dispatch/combine 通信。

## 对照源码运行

下面用逐 token 的参考实现检查批量分发和加权合并。三个 token、四个专家、每次选两个，输出应与参考计算逐元素对齐。

以下算子类摘自 Sebastian Raschka 的 *Build a Large Language Model (From Scratch)* 第 4 章扩展，保留上游实现。导入和末尾验证例为本笔记添加。两个代码块可在同一 Python 会话中依次执行。[上游源码](https://github.com/rasbt/LLMs-from-scratch/blob/a661ecd21c7fcead2150eedc782cc5430709d3d2/ch04/07_moe/gpt_with_kv_moe.py#L159-L227) · [Apache 2.0 许可](LLMs-from-scratch-LICENSE.txt)

```python
# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
import torch
import torch.nn as nn

class MoEFeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_experts_per_tok = cfg["num_experts_per_tok"]
        self.num_experts = cfg["num_experts"]
        self.emb_dim = cfg["emb_dim"]

        self.gate = nn.Linear(cfg["emb_dim"], cfg["num_experts"], bias=False)
        self.fc1 = nn.ModuleList(
            [
                nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False)
                for _ in range(self.num_experts)
            ]
        )
        self.fc2 = nn.ModuleList(
            [
                nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False)
                for _ in range(self.num_experts)
            ]
        )
        self.fc3 = nn.ModuleList(
            [
                nn.Linear(cfg["hidden_dim"], cfg["emb_dim"], bias=False)
                for _ in range(self.num_experts)
            ]
        )

    def forward(self, x):
        # x: (batch, seq_len, emb_dim)
        scores = self.gate(x)  # (b, seq_len, num_experts)
        topk_scores, topk_indices = torch.topk(scores, self.num_experts_per_tok, dim=-1)
        topk_probs = torch.softmax(topk_scores, dim=-1)

        batch, seq_len, _ = x.shape
        x_flat = x.reshape(batch * seq_len, -1)
        out_flat = torch.zeros(batch * seq_len, self.emb_dim, device=x.device, dtype=x.dtype)

        topk_indices_flat = topk_indices.reshape(-1, self.num_experts_per_tok)
        topk_probs_flat = topk_probs.reshape(-1, self.num_experts_per_tok)

        unique_experts = torch.unique(topk_indices_flat)

        for expert_id_tensor in unique_experts:
            expert_id = int(expert_id_tensor.item())

            mask = topk_indices_flat == expert_id
            if not mask.any():
                continue

            token_mask = mask.any(dim=-1)
            selected_idx = token_mask.nonzero(as_tuple=False).squeeze(-1)
            if selected_idx.numel() == 0:
                continue

            expert_input = x_flat.index_select(0, selected_idx)
            hidden = torch.nn.functional.silu(self.fc1[expert_id](expert_input)) * self.fc2[
                expert_id
            ](expert_input)
            expert_out = self.fc3[expert_id](hidden)

            mask_selected = mask[selected_idx]
            slot_indices = mask_selected.int().argmax(dim=-1, keepdim=True)
            selected_probs = torch.gather(
                topk_probs_flat.index_select(0, selected_idx), dim=-1, index=slot_indices
            ).squeeze(-1)

            out_flat.index_add_(0, selected_idx, expert_out * selected_probs.unsqueeze(-1))

        return out_flat.reshape(batch, seq_len, self.emb_dim)
```

### 最小验证

```python
torch.manual_seed(42)
layer = MoEFeedForward(dict(emb_dim=8, hidden_dim=12, num_experts=4,
                            num_experts_per_tok=2)).eval()
x = torch.randn(1, 3, 8)
with torch.no_grad():
    result = layer(x)
    rows = []
    for token in x[0]:
        scores, ids = layer.gate(token).topk(2)
        terms = []
        for weight, e in zip(scores.softmax(-1), ids.tolist()):
            hidden = torch.nn.functional.silu(layer.fc1[e](token)) * layer.fc2[e](token)
            terms.append(weight * layer.fc3[e](hidden))
        rows.append(sum(terms))
    torch.testing.assert_close(result, torch.stack(rows)[None])
print(result.shape)
```
