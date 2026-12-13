#!/usr/bin/env python3
"""Generate deterministic local Qwen3 logits and greedy IDs for CUDA parity."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import tokenizers
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("max_new_tokens", type=int)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("logits_binary", type=Path)
    args = parser.parse_args()
    if args.max_new_tokens < 0:
        parser.error("max_new_tokens must be nonnegative")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the local Qwen3 reference")
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    prompt_ids = tokenizer.encode(args.prompt, add_special_tokens=False)
    if not prompt_ids:
        parser.error("reference prompt encoded to no token IDs")
    eos = [151645, 151643]
    if len(prompt_ids) + args.max_new_tokens > 2048:
        parser.error("prompt plus generation budget exceeds engine context")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="eager").to("cuda").eval()
    generated = []
    top1_margins = []
    binary = bytearray()
    prefix = list(prompt_ids)
    with torch.inference_mode():
        for _ in range(args.max_new_tokens):
            input_ids = torch.tensor([prefix], device="cuda", dtype=torch.long)
            logits = model(input_ids=input_ids, use_cache=False).logits[0, -1].float().cpu().contiguous()
            binary.extend(logits.numpy().astype("<f4", copy=False).tobytes())
            token = int(torch.argmax(logits).item())  # argmax returns the lowest ID on ties.
            top2 = torch.topk(logits, k=2).values
            top1_margins.append(float(top2[0] - top2[1]))
            generated.append(token)
            if token in eos:
                break
            prefix.append(token)
    args.logits_binary.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    args.logits_binary.write_bytes(binary)
    metadata = {
        "format": 1,
        "prompt": args.prompt,
        "prompt_ids": prompt_ids,
        "generated_ids": generated,
        "top1_margins": top1_margins,
        "eos_ids": eos,
        "vocab_size": int(model.config.vocab_size),
        "steps": len(generated),
        "logits_dtype": "little_endian_f32",
        "logits_sha256": hashlib.sha256(binary).hexdigest(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "tokenizers_version": tokenizers.__version__,
        "model_type": model.config.model_type,
    }
    args.metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    del model
    torch.cuda.synchronize()
    print(f"prompt_ids={prompt_ids}")
    print(f"generated_ids={generated}")
    print(f"logits_bytes={len(binary)} sha256={metadata['logits_sha256']}")


if __name__ == "__main__":
    main()
