"""Allow Step3VL to use a BF16 patch convolution on ggml-cpu."""
from pathlib import Path
import sys

BEFORE = """    ggml_tensor * inp = ggml_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1);"""
AFTER = """    ggml_tensor * patch_weight = model.patch_embeddings_0;
    if (proj_type == PROJECTOR_TYPE_STEP3VL && patch_weight->type == GGML_TYPE_BF16) {
        // The CPU convolution takes F16 or F32. BF16 to F32 preserves the stored weights.
        patch_weight = ggml_cast(ctx0, patch_weight, GGML_TYPE_F32);
    }
    ggml_tensor * inp = ggml_conv_2d(ctx0, patch_weight, inp_raw, patch_size, patch_size, 0, 0, 1, 1);"""


def apply(llama: Path) -> None:
    p = llama / "tools/mtmd/clip.cpp"
    source = p.read_text(encoding="utf-8")
    if AFTER in source:
        return
    if source.count(BEFORE) != 1:
        raise ValueError(f"{p}: missing Step3VL patch-convolution anchor")
    p.write_text(source.replace(BEFORE, AFTER), encoding="utf-8")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
