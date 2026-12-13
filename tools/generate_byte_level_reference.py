#!/usr/bin/env python3
"""Export development-reference fixtures for the Qwen3 ByteLevel stage."""

import argparse
import json
from pathlib import Path

import tokenizers
from tokenizers import pre_tokenizers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if tokenizers.__version__ != "0.21.1":
        parser.error("requires the development reference tokenizers==0.21.1")
    reference = pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)
    samples = ["", " A\tB\nC\r\n\0", "你好世界", "é\u0301 ≠ Ⅱ", "👩‍💻", "مرحبا",
               "".join(map(chr, range(256))),
               "".join(chr(cp) for cp in range(0x800, 0x10000, 0x100) if not 0xd800 <= cp < 0xe000),
               "".join(chr(cp) for cp in range(0x10000, 0x110000, 0x1000))]
    cases = [[text, "".join(piece for piece, _ in reference.pre_tokenize_str(text))] for text in samples]
    args.output.write_text(json.dumps({"alphabet": sorted(reference.alphabet()), "cases": cases},
                                      ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
