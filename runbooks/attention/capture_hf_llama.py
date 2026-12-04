"""Capture one unpadded decoder position with transformers 4.51.3's Llama eager attention."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re


def write_row(file, values):
    file.write(" ".join(format(float(value), ".9g") for value in values) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Hugging Face Llama model ID")
    parser.add_argument("revision", help="full 40-hex model repository commit")
    parser.add_argument("prompt", type=Path, help="UTF-8 prompt document")
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--layer", required=True, type=int)
    parser.add_argument("--head", required=True, type=int)
    parser.add_argument("--tokens", type=int, default=512, help="use the initial N tokens")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.revision) or args.tokens < 2:
        parser.error("supply a full model commit and at least two tokens")

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.llama import modeling_llama
    if transformers.__version__ != "4.51.3":
        parser.error("this adapter targets transformers==4.51.3")

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, attn_implementation="eager", torch_dtype=torch.float32,
    ).eval().to(args.device)
    if model.config.model_type != "llama":
        parser.error("this capture adapter targets the Llama attention convention")
    if not 0 <= args.layer < model.config.num_hidden_layers:
        parser.error("layer is outside model")
    if not 0 <= args.head < model.config.num_attention_heads:
        parser.error("query head is outside model")
    prompt = args.prompt.read_bytes()
    ids = tokenizer(prompt.decode("utf-8"), return_tensors="pt")["input_ids"][:, :args.tokens]
    if ids.shape[1] < 2:
        parser.error("input encodes fewer than two tokens")
    attention = modeling_llama.eager_attention_forward
    captured = {}

    def capture(module, query, key, value, attention_mask, **kwargs):
        out, weights = attention(module, query, key, value, attention_mask, **kwargs)
        if module.layer_idx == args.layer:
            if not math.isclose(kwargs["scaling"], query.shape[-1]**-0.5):
                raise ValueError("replay requires standard dot-product scaling")
            if attention_mask is not None and (attention_mask[0, 0, -1, :key.shape[2]] != 0).any():
                raise ValueError("selected key rows include a masked position")
            group = query.shape[1] // key.shape[1]
            h = args.head // group
            captured.update(q=query[0, args.head, -1].cpu(), k=key[0, h].cpu(), v=value[0, h].cpu(),
                            weights=weights[0, args.head, -1].cpu(), kv_head=h)
        return out, weights

    modeling_llama.eager_attention_forward = capture
    try:
        with torch.inference_mode():
            model.model(input_ids=ids.to(args.device), use_cache=False)
    finally:
        modeling_llama.eager_attention_forward = attention
    if not captured:
        raise RuntimeError("capture hook was never called")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "qkv.txt").open("w") as f:
        f.write(f"QOZQKV1 {captured['k'].shape[0]} {captured['k'].shape[1]}\n")
        write_row(f, captured["q"])
        for array in [captured["k"], captured["v"]]:
            for row in array.tolist():
                write_row(f, row)
    with (args.output / "upstream-weights.txt").open("w") as f:
        write_row(f, captured["weights"])
    metadata = dict(model=args.model, revision=args.revision, prompt_sha256=hashlib.sha256(prompt).hexdigest(),
                    ids=ids[0].tolist(), position=ids.shape[1]-1, layer=args.layer,
                    query_head=args.head, kv_head=captured["kv_head"], device=args.device,
                    torch=torch.__version__, transformers=transformers.__version__, dtype="float32")
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
