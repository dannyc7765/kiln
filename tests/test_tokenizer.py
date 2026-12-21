"""The C++ tokenizer must agree with the Hugging Face tokenizers library."""
import json
import random
import unicodedata

from tokenizers import Tokenizer

from reference import PROMPTS

HAND_PICKED = [
    "", " ", "  ", "\n", " \n \n  x", "a  b   c", "tabs\t\tand\r\nCRLF \r\n\r\n end ",
    "It's we'RE they'll I'D 'tis 'S", "x = 12345.678e-9;  // 100%", "½ Ⅷ ٣ 12",
    "e\u0301 \u1112\u1161\u11ab \u00c5 \u212b", "👩‍👩‍👧 flags 🇫🇷", "日本語のテキスト。漢字",
    "<|im_start|>user\nhi<|im_end|>\n", "<|im_start", "a<|endoftext|>b", "a" * 5000, " " * 300 + "x",
    "مرحبا بالعالم", "नमस्ते दुनिया", "\u00a0nbsp\u3000wide",
]


def fuzz(n: int) -> list[str]:
    rng = random.Random(0)
    pools = [
        "abcXYZ", "  \t\n\r", "0123", "'\".,!?<|>_-", "éàüñßſ", "\u0301\u0327\u0323\u0345",
        "中文字かな한글", "\u1100\u1161\u11a8", "👍🏽\u200d", "\u00a0\u2003\u3000\u0085", "½²٣",
    ]
    words = ["'s", "'LL", " the", "<|im_end|>", "\r\n", " don't", "ing"]
    out = []
    for _ in range(n):
        parts = []
        for _ in range(rng.randint(1, 25)):
            if rng.random() < 0.2:
                parts.append(rng.choice(words))
            elif rng.random() < 0.1:
                c = chr(rng.randrange(0x20, 0x30000))
                # Skip code points whose category depends on the Unicode version.
                parts.append(c if unicodedata.category(c) not in ("Cn", "Cs") else "?")
            else:
                parts.append(rng.choice(rng.choice(pools)))
        out.append("".join(parts))
    return out


def test_matches_reference(kiln, model_dir):
    ref = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    texts = HAND_PICKED + list(PROMPTS.values()) + fuzz(5000)
    got = json.loads(kiln("tokenize", "--model", model_dir, stdin=json.dumps(texts).encode()))
    bad = [(t, g["ids"], ref.encode(t, add_special_tokens=False).ids)
           for t, g in zip(texts, got, strict=True)
           if g["ids"] != ref.encode(t, add_special_tokens=False).ids]
    assert not bad, f"{len(bad)} of {len(texts)} differ, first: {bad[0]!r}"
