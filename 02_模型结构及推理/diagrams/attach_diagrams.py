"""Attach shape-flow SVGs to the inference notes; safe to rerun."""

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
DIAGRAMS = Path(__file__).resolve().parent
BASE = Path("02_模型结构及推理")
C1 = BASE / "01_Chapter1_hw3_Transformer算子"
C2 = BASE / "02_Chapter1_hw6_hw7_推理与Tokenizer"
C3 = BASE / "03_Chapter2_hw1_FlashAttention"
C4 = BASE / "04_Chapter5_hw7_推理引擎"

NOTES = {
    C1 / "01_RMSNorm.md": ["rmsnorm"],
    C1 / "02_Softmax.md": ["softmax"],
    C1 / "03_QKV与AttentionShape.md": ["qkv"],
    C1 / "04_Attention.md": ["attention"],
    C1 / "05_RoPE.md": ["rope"],
    C1 / "06_RoPE工程检查与练习.md": ["rope"],
    C1 / "07_SwiGLU.md": ["swiglu"],
    C1 / "08_TransformerBlock.md": ["block"],
    C2 / "01_推理采样与自回归.md": ["generation"],
    C2 / "02_Logits后处理与采样.md": ["generation"],
    C2 / "03_采样受控实验.md": ["generation"],
    C3 / "01_FlashAttention.md": ["flash"],
    C4 / "01_ContinuousBatching.md": ["engine"],
    C4 / "02_PagedAttention.md": ["cache"],
    C4 / "03_ModelRunner.md": ["engine"],
    C4 / "04_EndToEnd.md": ["engine"],
    C4 / "05_HLIEvLLM引擎层分析.md": ["engine"],
    C4 / "06_nano-vllm与HLIEvLLM对比.md": ["engine"],
    C4 / "07_投机解码_生产实践.md": ["mtp"],
    C4 / "08_多硬件后端架构.md": ["engine"],
    C4 / "09_LoRA推理.md": ["lora"],
    C4 / "10_多模态推理.md": ["multimodal"],
    Path("03_Cache管理专项/01_MHA_MQA_GQA与KVCache.md"): ["qkv", "cache"],
    Path("04_量化/03_LoRA与QLoRA.md"): ["lora"],
    Path("05_编译器与静态图/01_Compiler_Runtime与LUT职责边界.md"): ["softmax"],
    Path("05_编译器与静态图/静态图与XH2工具链/01_模型结构到静态图_学习笔记.md"): ["block", "multimodal"],
    Path("06_精度Debug/02_GR00T_Visual精度Debug.md"): ["multimodal"],
    Path("06_精度Debug/03_GR00T_Prefill精度Debug.md"): ["attention"],
    Path("07_性能Debug/02_Transformer_Block计算量算例.md"): ["block"],
}


def image_line(note, name):
    target = DIAGRAMS / f"{name}.svg"
    assert target.is_file(), target
    rel = Path(os.path.relpath(target, note.parent)).as_posix()
    return f"![{name} 的张量 shape 流转图]({rel})"


def attach(note, names):
    data = note.read_text(encoding="utf-8")
    assert data.startswith("# "), note
    lines = [image_line(note, name) for name in names]
    missing = [line for line in lines if line not in data]
    if not missing:
        return False
    first, rest = data.split("\n", 1)
    note.write_text(first + "\n\n" + "\n\n".join(missing) + "\n\n" + rest, encoding="utf-8")
    return True


if __name__ == "__main__":
    count = 0
    for rel, names in NOTES.items():
        count += attach(ROOT / rel, names)
    textbook = ROOT / "04_量化/02_量化学习笔记与Roadmap.md"
    data = textbook.read_text(encoding="utf-8")
    for heading, name in [
        ("# 7. Transformer Block 为什么难量化", "block"),
        ("# 36. Attention Quantization：Q/K 双边误差、Softmax 敏感性与 Temperature Drift", "attention"),
    ]:
        image = image_line(textbook, name)
        if image not in data:
            assert heading in data, heading
            data = data.replace(heading, heading + "\n\n" + image, 1)
    textbook.write_text(data, encoding="utf-8")
    print(f"Attached SVGs to {count} notes; checked textbook attention sections.")
