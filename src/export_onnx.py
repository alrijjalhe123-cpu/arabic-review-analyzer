"""Convert the fine-tuned model to ONNX for the browser (Transformers.js).

Output layout (what Transformers.js expects in a Hub model repo):
    config.json, tokenizer.json, tokenizer_config.json, ...
    onnx/model.onnx             full precision
    onnx/model_quantized.onnx   8-bit weights, loaded with dtype "q8"

Plain 8-bit quantization changed 24% of the fine-tuned model's test labels. Per-channel scales, with
the classifier head and the 12 feed-forward output projections kept in full precision (they carry the
largest activation outliers), keep 97.6% of labels and the same macro-F1 (0.606) at 211 MB instead of 516 MB.
"""
import shutil
from pathlib import Path

import numpy as np


def export(model_dir: str, out_dir: str, opset: int = 17) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    out = Path(out_dir)
    (out / "onnx").mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()

    class Logits(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.m(input_ids=input_ids, attention_mask=attention_mask,
                          token_type_ids=token_type_ids).logits

    enc = tokenizer(["المنتج ممتاز والتوصيل سريع", "سيئ"], padding=True, return_tensors="pt")
    if "token_type_ids" not in enc:
        enc["token_type_ids"] = torch.zeros_like(enc["input_ids"])
    args = (enc["input_ids"], enc["attention_mask"], enc["token_type_ids"])
    axes = {0: "batch", 1: "sequence"}
    full = out / "onnx" / "model.onnx"
    torch.onnx.export(Logits(model), args, str(full),
                      input_names=["input_ids", "attention_mask", "token_type_ids"],
                      output_names=["logits"],
                      dynamic_axes={"input_ids": axes, "attention_mask": axes, "token_type_ids": axes,
                                    "logits": {0: "batch"}},
                      opset_version=opset, dynamo=False)
    quantize(str(full), str(out / "onnx" / "model_quantized.onnx"))

    tokenizer.save_pretrained(out)
    model.config.save_pretrained(out)
    return {"full_mb": round(full.stat().st_size / 2**20, 1),
            "quantized_mb": round((out / "onnx" / "model_quantized.onnx").stat().st_size / 2**20, 1)}


def sensitive_nodes(onnx_path: str) -> list:
    """MatMul/Gemm nodes kept in full precision: classifier head and feed-forward output projections."""
    import re

    import onnx

    graph = onnx.load(onnx_path, load_external_data=False).graph
    keep = re.compile(r"pooler|classifier|layer\.\d+/output/dense")
    return [n.name for n in graph.node if n.op_type in ("MatMul", "Gemm") and keep.search(n.name)
            and "attention" not in n.name]


def quantize(full_path: str, out_path: str):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(full_path, out_path, weight_type=QuantType.QInt8, per_channel=True,
                     nodes_to_exclude=sensitive_nodes(full_path))


def onnx_predict_proba(onnx_path: str, tokenizer, texts, max_len: int = 128, batch_size: int = 32):
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(list(texts[i:i + batch_size]), truncation=True, max_length=max_len,
                        padding=True, return_tensors="np")
        feed = {"input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
                "token_type_ids": enc.get("token_type_ids", np.zeros_like(enc["input_ids"])).astype(np.int64)}
        logits = session.run(["logits"], feed)[0]
        e = np.exp(logits - logits.max(1, keepdims=True))
        out.append(e / e.sum(1, keepdims=True))
    return np.concatenate(out)


def copy_tree(src: str, dst: str):
    shutil.copytree(src, dst, dirs_exist_ok=True)
