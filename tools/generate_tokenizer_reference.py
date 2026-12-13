#!/usr/bin/env python3
"""Generate end-to-end Qwen3 tokenizer fixtures."""
import argparse
import json
from pathlib import Path
import random

import tokenizers
from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer_json", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if tokenizers.__version__ != "0.21.1":
        parser.error("requires tokenizers==0.21.1")
    reference = Tokenizer.from_file(str(args.tokenizer_json))
    added = [token.content for token in reference.get_added_tokens_decoder().values()]
    atoms = ["a", "你好", " e\u0301", " 👩‍💻", " \r\n", "Ⅻ１２", "\0", "'LL", "<think", *added]
    rng = random.Random(0x1EAF)
    texts = ["", *atoms, *["x" + s + "\t" + s + "y" for s in added]]
    texts.extend("".join(rng.choices(atoms, k=rng.randrange(1, 15))) for _ in range(2000))
    cases = []
    for text in texts:
        ids = reference.encode(text, add_special_tokens=False).ids
        cases.append([text, ids, reference.decode(ids, False), reference.decode(ids, True), True])
    alphabet = {byte: byte for byte in [*range(33, 127), *range(161, 173), *range(174, 256)]}
    for i, byte in enumerate(b for b in range(256) if b not in alphabet):
        alphabet[byte] = 256 + i
    for fragment in (b"\xe6\xb1\x89", b"\xe6\xb1", b"\xed\xa0\x80", b"\x80", b"\xf0\x9fA"):
        ids = [reference.token_to_id(chr(alphabet[b])) for b in fragment]
        cases.append(["", ids, reference.decode(ids, False), reference.decode(ids, True), None])
    args.output.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
