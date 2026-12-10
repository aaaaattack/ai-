"""Build the inference study diagrams. Run with: python build_diagrams.py"""

from html import escape
from pathlib import Path


HERE = Path(__file__).resolve().parent

# Each tuple is (stage, tensor shape, interpretation). B=batch, T=query tokens,
# L=visible key/value tokens, H=hidden width, I=MLP width, V=vocab size.
FLOWS = {
    "rmsnorm": ("RMSNorm: shape stays constant", "B=batch  T=tokens  H=hidden", [
        ("Input x", "[B,T,H]", "One hidden vector per token"),
        ("Mean of x² over H", "[B,T,1]", "Reduce the last dimension only"),
        ("Scale and multiply gamma", "[B,T,H]", "Broadcast scalar; output width stays H"),
    ]),
    "softmax": ("Attention Softmax: normalize the key axis", "nq=query heads  T=query positions  L=visible keys", [
        ("Attention scores", "[B,nq,T,L]", "For every query, one score per key"),
        ("Subtract row maximum", "[B,nq,T,L]", "Stable exponentiation"),
        ("Sum exp over L", "[B,nq,T,1]", "One denominator per query row"),
        ("Probabilities", "[B,nq,T,L]", "Each row over L sums to one"),
    ]),
    "qkv": ("Q/K/V projections and head split", "H=hidden  d=head width  nq=Q heads  nkv=KV heads", [
        ("Hidden states", "[B,T,H]", "Decoder layer input"),
        ("Q projection", "[B,T,nq,d]", "Q width = nq × d"),
        ("K and V projections", "each [B,T,nkv,d]", "GQA has nkv < nq"),
        ("Head-axis attention", "[B,nq,T,L]", "KV heads are shared across Q groups"),
        ("Merge heads / output", "[B,T,H]", "Project back to hidden width"),
    ]),
    "attention": ("Causal attention: score to context", "T=query tokens  L=visible keys  d=head width", [
        ("Q; K; V", "Q [B,nq,T,d]  K/V [B,nkv,L,d]", "Group KV heads to match Q heads logically"),
        ("Q × Kᵀ / √d", "[B,nq,T,L]", "One score for each visible key"),
        ("Causal mask + Softmax", "[B,nq,T,L]", "Future positions have zero probability"),
        ("Probabilities × V", "[B,nq,T,d]", "Weighted context per Q head"),
        ("Merge + output projection", "[B,T,H]", "Return to residual-stream width"),
    ]),
    "rope": ("RoPE: rotate Q/K without changing shape", "T=positions  d=head width  r=rotary width ≤ d", [
        ("Q and K before RoPE", "Q [B,T,nq,d]  K [B,T,nkv,d]", "V is not rotated"),
        ("Position ids", "[B,T] or [T]", "Decode ids continue after prefill"),
        ("cos / sin lookup", "[B,T,r/2]", "Angles for paired rotary dimensions"),
        ("Rotated Q and K", "same shapes as input", "Only first r dimensions are rotated"),
    ]),
    "swiglu": ("SwiGLU MLP: expand, gate, contract", "H=hidden width  I=intermediate width", [
        ("Hidden states", "[B,T,H]", "One vector per token"),
        ("Gate and up projections", "two × [B,T,I]", "Often fused in implementation"),
        ("SiLU(gate) × up", "[B,T,I]", "Elementwise gated activation"),
        ("Down projection", "[B,T,H]", "Return to residual-stream width"),
    ]),
    "block": ("Decoder block: residual-stream shape contract", "H is unchanged across one decoder layer", [
        ("Input hidden x", "[B,T,H]", "Residual stream"),
        ("Norm → QKV → attention → O", "[B,T,H]", "Attention mixes token information"),
        ("Residual add", "[B,T,H]", "x + attention output"),
        ("Norm → gated MLP", "[B,T,H]", "Channel mixing per token"),
        ("Residual add / next layer", "[B,T,H]", "Same interface for stacked layers"),
    ]),
    "generation": ("Autoregressive inference: one output token", "V=vocabulary size  T=current input length", [
        ("Token ids", "[B,T]", "Prompt or growing sequence"),
        ("Embedding + decoder layers", "[B,T,H]", "Cached decode may use T=1"),
        ("LM-head logits", "[B,T,V]", "One distribution per input position"),
        ("Last-position logits", "[B,V]", "Temperature, filtering, sampling"),
        ("Next token + append", "[B,1] → ids [B,T+1]", "Stop on EOS or length limit"),
    ]),
    "flash": ("FlashAttention: tiled exact attention", "T=query length  L=key length  d=head width", [
        ("Q; K; V", "Q [B,nq,T,d]  K/V [B,nkv,L,d]", "Same mathematical attention inputs"),
        ("Tile QKᵀ", "tile [Br,Bc]", "No full [T,L] matrix in HBM"),
        ("Online row max and sum", "each [B,nq,T,1]", "Stable blockwise Softmax statistics"),
        ("Accumulate weighted V", "[B,nq,T,d]", "Exact result up to floating-point order"),
    ]),
    "cache": ("KV Cache: prefill, append, read", "S=prompt length  L=visible cache length", [
        ("Prefill input and K/V", "ids [B,S] → K/V [B,nkv,S,d]", "Store K/V for every layer"),
        ("Decode one new token", "ids [B,1] → new K/V [B,nkv,1,d]", "Position id continues from prompt"),
        ("Append / block mapping", "logical K/V [B,nkv,S+1,d]", "Paged cache stores physical blocks"),
        ("Read with one query", "Q [B,nq,1,d] → score [B,nq,1,S+1]", "Query only the visible prefix"),
    ]),
    "engine": ("Inference engine: scheduler to next token", "N=active sequences  T=scheduled tokens", [
        ("Requests / sequences", "N prompts + generation states", "Each sequence has its own visible prefix"),
        ("Scheduler + block manager", "N × block tables", "Choose prefill/decode and reserve KV slots"),
        ("ModelRunner input", "flat ids [T], positions [T]", "slot_mapping [T]; decode uses block tables"),
        ("Model + LM head", "last logits [N,V]", "One next-token distribution per sequence"),
        ("Sampler + commit", "next ids [N,1]", "Update sequence and cache state"),
    ]),
    "mtp": ("MTP: draft, verify, commit", "K=draft length  a=accepted prefix length", [
        ("Committed prefix", "ids [B,L]", "Cache/state correspond exactly to committed ids"),
        ("MTP draft", "candidate ids [B,K]", "K speculative positions"),
        ("Target verification", "query positions [B,K+1]", "Logits [B,K+1,V] including bonus position"),
        ("Acceptance / rejection", "accepted ids [B,a], 0≤a≤K", "Only a contiguous accepted prefix is kept"),
        ("Commit next state", "ids [B,L+a+1] (typical)", "Rollback rejected speculative state"),
    ]),
    "lora": ("LoRA inference: base plus low-rank branch", "r ≪ H, d_out  |  adapter can vary by request", [
        ("Input activation", "X [B,T,H]", "Shared base-model input"),
        ("Base projection", "W₀X [B,T,d_out]", "Frozen matrix"),
        ("Adapter path", "A: [H,r] → [B,T,r]", "Low-rank down projection"),
        ("Adapter up + scale", "B: [r,d_out] → [B,T,d_out]", "Multiply by α/r"),
        ("Add branches", "Y [B,T,d_out]", "Same output interface as base Linear"),
    ]),
    "multimodal": ("Vision-language inference: merge token streams", "P=image patch tokens  T=text tokens", [
        ("Image encoder", "pixels → patches [B,P,Dv]", "Vision features"),
        ("Projector", "[B,P,Dv] → [B,P,H]", "Match LLM hidden width"),
        ("Text embedding", "ids [B,T] → [B,T,H]", "Text features"),
        ("Interleave / concatenate", "[B,T+P,H]", "Position and mask contract must match"),
        ("Decoder + LM head", "logits [B,T+P,V]", "Sample from final text position"),
    ]),
    "qwen38": ("Qwen3.8-27B: hybrid decoder cycle", "H=5120  I=17408  16 cycles × 4 layers = 64", [
        ("Text/vision token features", "[B,T,5120]", "Vision projector output must match H"),
        ("3 × Gated DeltaNet + FFN", "[B,T,5120]", "Fixed-size recurrent state per linear-attention layer"),
        ("1 × Gated Attention + FFN", "[B,T,5120]", "Q [B,T,24,256]; K/V [B,T,4,256]"),
        ("Repeat cycle 16 times", "[B,T,5120]", "48 DeltaNet and 16 gated-attention layers"),
        ("LM head / MTP branch", "logits [B,T,248320]", "MTP drafts then target verifies"),
    ]),
    "deltanet": ("Gated DeltaNet: token stream to recurrent state", "Conceptual shapes; actual state layout must be checked in the target kernel", [
        ("Layer input", "[B,T,H]", "Qwen3.8-27B uses H=5120"),
        ("Q/K and V projections", "Q/K [B,T,16,128]; V [B,T,48,128]", "Q/K groups are shared by V heads"),
        ("Update fixed-size state", "S [B,h_state,d_k,d_v]", "State length does not grow with T"),
        ("Read state + output projection", "[B,T,H]", "Same decoder-layer interface as full attention"),
    ]),
    "mla": ("MLA: compressed latent KV cache", "r=latent KV width; actual RoPE split and absorption depend on the model", [
        ("Hidden token", "[B,T,H]", "Query and KV paths start here"),
        ("KV down projection", "c_KV [B,T,r]", "Cache a latent vector per token"),
        ("Latent cache", "[B,L,r]", "Smaller than full multi-head K/V when r is small"),
        ("Reconstruct or absorb KV projections", "logical K/V [B,n,L,d]", "Kernel may avoid materializing full tensors"),
        ("Attention output", "[B,T,H]", "Same external decoder-layer shape"),
    ]),
    "swa": ("Sliding-window attention: local visible keys", "Single-token Decode shown; W=window size; global layers may coexist", [
        ("Query token", "Q [B,nq,1,d]", "Position ids remain global"),
        ("Select visible local K/V", "K/V [B,nkv,min(L,W),d]", "Only a bounded recent window is visible"),
        ("Masked local scores", "[B,nq,1,min(L,W)]", "Causal mask still applies inside the window"),
        ("Output projection", "[B,1,H]", "Same block interface as global attention"),
    ]),
    "moe": ("MoE FFN: route tokens to selected experts", "E=number of experts  k=activated experts per token", [
        ("Block hidden states", "[B,T,H]", "Attention has already mixed token information"),
        ("Router logits", "[B,T,E]", "Score experts for each token"),
        ("Top-k expert ids and weights", "[B,T,k]", "Dispatch only selected expert paths"),
        ("Selected FFN outputs", "[B,T,k,H]", "Combine weighted expert outputs"),
        ("MoE output", "[B,T,H]", "Return to the residual stream"),
    ]),
}


def diagram(name, title, legend, steps):
    width, block_h, gap = 1080, 100, 28
    height = 118 + len(steps) * (block_h + gap)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
           '<defs><marker id="arrow" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#475569"/></marker></defs>',
           '<rect width="100%" height="100%" fill="#f8fafc"/>',
           f'<text x="38" y="42" font-size="25" font-weight="700" fill="#0f172a">{escape(title)}</text>',
           f'<text x="38" y="72" font-size="16" fill="#475569">{escape(legend)}</text>']
    for i, (stage, shape, detail) in enumerate(steps):
        y = 90 + i * (block_h + gap)
        fill = "#e0f2fe" if i % 2 == 0 else "#dcfce7"
        out.extend([f'<rect x="38" y="{y}" width="1000" height="{block_h}" rx="12" fill="{fill}" stroke="#94a3b8"/>',
                    f'<text x="58" y="{y+27}" font-size="20" font-weight="700" fill="#0f172a">{i+1}. {escape(stage)}</text>',
                    f'<text x="58" y="{y+56}" font-size="17" font-family="Consolas, monospace" fill="#1d4ed8">{escape(shape)}</text>',
                    f'<text x="58" y="{y+82}" font-size="16" fill="#334155">{escape(detail)}</text>'])
        if i < len(steps) - 1:
            out.append(f'<line x1="538" y1="{y+block_h+3}" x2="538" y2="{y+block_h+gap-6}" stroke="#475569" stroke-width="2" marker-end="url(#arrow)"/>')
    out.append('</svg>')
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    for name, (title, legend, steps) in FLOWS.items():
        (HERE / f"{name}.svg").write_text(diagram(name, title, legend, steps), encoding="utf-8")
    print(f"Wrote {len(FLOWS)} SVGs to {HERE}")
