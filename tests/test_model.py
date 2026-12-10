"""Verify the pinned local Qwen3 model and replay the Transformers golden cases."""

import argparse
import hashlib
import json
from itertools import zip_longest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "data" / "golden" / "qwen3-0.6b-greedy.json"
MODEL_REPO = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"

# From the Hugging Face repository tree at MODEL_REVISION. Regular files use
# Git blob hashes, while LFS files use SHA-256 of the downloaded contents.
MODEL_FILES = {
    "config.json": ("git", "f5c3703b78ae2a478ae15b247e9f855e0ce2107b"),
    "generation_config.json": ("git", "20a8a9156fc8c3f25295ca067f61fdf120d517c5"),
    "merges.txt": ("git", "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7"),
    "tokenizer_config.json": ("git", "417d038a63fa3de29cfde265caedae14d1a58d92"),
    "vocab.json": ("git", "4783fe10ac3adce15ac8f358ef5462739852c569"),
    "tokenizer.json": ("sha256", "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    "model.safetensors": ("sha256", "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"),
}


def require_equal(label, expected, actual):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")


def verify_assets(model_dir):
    for name, (kind, expected) in MODEL_FILES.items():
        path = model_dir / name
        digest = hashlib.sha256() if kind == "sha256" else hashlib.sha1()
        if kind == "git":
            digest.update(f"blob {path.stat().st_size}\0".encode("ascii"))
        with path.open("rb") as asset:
            for chunk in iter(lambda: asset.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        require_equal(f"{name} digest for {MODEL_REVISION}", expected, digest.hexdigest())

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    expected_config = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 1024,
        "head_dim": 128,
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "max_position_embeddings": 40960,
        "vocab_size": 151936,
        "torch_dtype": "bfloat16",
    }
    for name, expected in expected_config.items():
        require_equal(f"config.{name}", expected, config[name])


def replay_cases(model_dir, golden):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    require_equal("PyTorch version", golden["torch"], torch.__version__)
    require_equal("PyTorch CUDA version", golden["torch_cuda"], torch.version.cuda)
    require_equal("Transformers version", golden["transformers"], transformers.__version__)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("golden replay requires a CUDA device with BF16 support")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16
    ).to("cuda").eval()
    require_equal("loaded model type", golden["model_type"], model.config.model_type)
    require_equal("loaded model dtype", torch.bfloat16, model.dtype)

    with torch.inference_mode():
        for case in golden["cases"]:
            case_id = case["case_id"]
            prompt = case["input_token_ids"]
            require_equal(f"{case_id} input tokens", prompt, tokenizer(case["input_text"])["input_ids"])
            eos_id = case["eos_token_id"]
            require_equal(f"{case_id} tokenizer EOS", eos_id, tokenizer.eos_token_id)

            input_ids = torch.tensor([prompt], dtype=torch.long, device="cuda")
            generated = model.generate(
                input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=case["max_new_tokens"],
                eos_token_id=eos_id,
                pad_token_id=eos_id,
                **golden["sampling"],
            )[0, len(prompt):].tolist()

            for index, (expected, actual) in enumerate(zip_longest(case["expected_output_token_ids"], generated)):
                require_equal(f"{case_id} output token {index} (zero-based)", expected, actual)
            require_equal(f"{case_id} output count", case["expected_output_count"], len(generated))
            eos_seen = bool(generated and generated[-1] == eos_id)
            require_equal(f"{case_id} EOS seen", case["eos_seen"], eos_seen)
            require_equal(f"{case_id} stop reason", case["stop_reason"], "eos" if eos_seen else "length")
            print(f"PASS {case_id}: {len(generated)} output tokens")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "model" / "Qwen3-0.6B")
    parser.add_argument("--assets-only", action="store_true", help="Verify model files without loading CUDA")
    args = parser.parse_args()

    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    require_equal("golden model", MODEL_REPO, golden["model"])
    require_equal("golden revision", MODEL_REVISION, golden["revision"])
    require_equal("golden dtype", "bfloat16", golden["dtype"])
    require_equal("golden sampling", {"do_sample": False, "num_beams": 1, "use_cache": True}, golden["sampling"])
    if not golden["cases"]:
        raise ValueError("golden contains no cases")

    print(f"Verifying local model files for {MODEL_REVISION}...", flush=True)
    verify_assets(args.model_dir)
    print("PASS pinned assets and model configuration")
    if not args.assets_only:
        replay_cases(args.model_dir, golden)


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, ValueError, KeyError, RuntimeError) as error:
        raise SystemExit(f"FAIL: {error}") from error
