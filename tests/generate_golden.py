import hashlib
import json
import os
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model" / "Qwen3-0.6B"
OUT = ROOT / "tests" / "data" / "golden" / "qwen3-0.6b-greedy.json"
REVISION = os.environ.get("MODEL_REVISION", "")

if not re.fullmatch(r"[0-9a-f]{40}", REVISION):
    raise SystemExit("请设置 MODEL_REVISION 为已确认的 40 位模型 commit SHA")
if not MODEL_DIR.is_dir():
    raise SystemExit(f"模型目录不存在：{MODEL_DIR}")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR, local_files_only=True, use_fast=True
)
config = tokenizer  # 实际模型配置由加载后的 model.config 校验

model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    local_files_only=True,
    dtype=torch.bfloat16,
).to("cuda").eval()

if model.config.model_type != "qwen3":
    raise SystemExit(f"非预期模型架构：{model.config.model_type}")

cases = [
    ("basic", "The capital of France is", 16),
    ("math", "2 + 2 =", 16),
    ("length_one", "Write one concise word:", 1),
    ("longer", "An inference engine should manage memory carefully because", 32),
]

results = []
with torch.inference_mode():
    for case_id, text, max_new_tokens in cases:
        input_ids = tokenizer(text, return_tensors="pt")["input_ids"].to("cuda")
        output_ids = model.generate(
            input_ids,
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )[0].tolist()

        prompt_ids = input_ids[0].tolist()
        generated = output_ids[len(prompt_ids):]
        eos_seen = tokenizer.eos_token_id in generated

        results.append({
            "case_id": case_id,
            "input_text": text,
            "input_token_ids": prompt_ids,
            "expected_output_token_ids": generated,
            "expected_output_count": len(generated),
            "max_new_tokens": max_new_tokens,
            "eos_token_id": tokenizer.eos_token_id,
            "eos_seen": eos_seen,
            "stop_reason": "eos" if eos_seen else "length",
        })

OUT.parent.mkdir(parents=True, exist_ok=True)
data = {
    "model": "Qwen/Qwen3-0.6B",
    "revision": REVISION,
    "model_type": model.config.model_type,
    "dtype": "bfloat16",
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "transformers": __import__("transformers").__version__,
    "gpu": torch.cuda.get_device_name(),
    "sampling": {"do_sample": False, "num_beams": 1, "use_cache": True},
    "cases": results,
}
OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
print(f"Saved: {OUT}")
for case in results:
    print(case["case_id"], "input=", len(case["input_token_ids"]),
          "output=", case["expected_output_count"],
          "eos_seen=", case["eos_seen"])