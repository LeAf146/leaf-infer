#!/usr/bin/env python3
"""Generate a full-context, one-step Qwen3 prefill reference fixture."""
import argparse
import hashlib
import json
from pathlib import Path

import tokenizers
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("token_count", type=int)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("logits_binary", type=Path)
    parser.add_argument("--seed-text", default="Hello.")
    args = parser.parse_args()
    if args.token_count <= 0 or args.token_count > 2048:
        parser.error("token_count must be within 1..2048")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the local Qwen3 reference")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    seed_ids = tokenizer.encode(args.seed_text, add_special_tokens=False)
    if not seed_ids:
        parser.error("seed phrase encoded to no IDs")
    ids = (seed_ids * ((args.token_count + len(seed_ids) - 1) // len(seed_ids)))[:args.token_count]
    prompt = f"fixture:repeat-{args.token_count}-{args.seed_text}-token-ids"

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="eager").to("cuda").eval()
    with torch.inference_mode():
        input_ids = torch.tensor([ids], device="cuda", dtype=torch.long)
        hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state[:, -1, :]
        logits = model.lm_head(hidden)[0].float().cpu().contiguous()
        token = int(torch.argmax(logits).item())
        top2 = torch.topk(logits, k=2).values
        margin = float(top2[0] - top2[1])
        binary = logits.numpy().astype("<f4", copy=False).tobytes()
    args.logits_binary.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    args.logits_binary.write_bytes(binary)
    metadata = {
        "format": 1,
        "fixture_type": "full_context_prefill_logits_only" if args.token_count == 2048 else "prefill_logits_only",
        "prompt": prompt,
        "input_ids_pattern": f"repeat token IDs from encode({args.seed_text!r}) to exactly {args.token_count}; IDs are authoritative, not decoded text",
        "prompt_ids": ids,
        "generated_ids": [],
        "expected_next_token": token,
        "top1_margins": [margin],
        "eos_ids": [151645, 151643],
        "vocab_size": int(model.config.vocab_size),
        "steps": 1,
        "logits_dtype": "little_endian_f32",
        "logits_sha256": hashlib.sha256(binary).hexdigest(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "tokenizers_version": tokenizers.__version__,
        "model_type": model.config.model_type,
    }
    args.metadata.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    torch.cuda.synchronize()
    print(f"prompt_tokens={len(ids)} prompt_chars={len(prompt)}")
    print(f"next_token={token} top1_margin={margin}")
    print(f"logits_bytes={len(binary)} sha256={metadata['logits_sha256']}")


if __name__ == "__main__":
    main()
