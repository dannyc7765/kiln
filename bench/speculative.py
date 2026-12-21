"""Speculative decoding: Qwen2.5-1.5B (int8) drafted by Qwen2.5-0.5B. About two minutes.

    ./build/kiln quantize --model models/qwen2.5-1.5b --bits 8
    python bench/speculative.py
"""
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXE = next(p for p in (ROOT / "build/kiln.exe", ROOT / "build/kiln") if p.exists())
TARGET, DRAFT = ROOT / "models/qwen2.5-1.5b", ROOT / "models/qwen2.5-0.5b"
N = 96
PROMPTS = {
    "code": "Write a Python function that checks whether a string is a palindrome, with a docstring.",
    "prose": "Explain how a refrigerator works to a ten-year-old.",
}
CONFIGS = [  # (label, extra flags)
    ("no draft", []),
    ("0.5B int4, k=4", ["--draft", DRAFT, "--draft-quant", "int4", "--k", "4"]),
    ("0.5B int8, k=2", ["--draft", DRAFT, "--draft-quant", "int8", "--k", "2"]),
    ("0.5B int8, k=4", ["--draft", DRAFT, "--draft-quant", "int8", "--k", "4"]),
    ("0.5B int8, k=6", ["--draft", DRAFT, "--draft-quant", "int8", "--k", "6"]),
]


def run(prompt, flags):
    cmd = [EXE, "generate", "--model", TARGET, "--quant", "int8", "--chat", "--prompt", prompt,
           "--n", str(N), "--ignore-eos", "--json", *flags]
    return json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)


run(PROMPTS["code"], ["--n", "4"])  # fault the weights in (the later --n wins)
reference = {}  # the target's own greedy output, which every draft must reproduce
rows = []
for label, flags in CONFIGS:
    total = tokens = drafted = accepted = 0
    for name, prompt in PROMPTS.items():
        r = run(prompt, flags)
        if name not in reference:
            reference[name] = r["ids"]
        assert r["ids"] == reference[name], f"{label} changed the output for {name}"
        # Timed from the first output token, so the prefill, identical everywhere, is excluded.
        total += r["at_s"][-1] - r["at_s"][0]
        tokens += len(r["ids"]) - 1
        drafted += r.get("drafted", 0)
        accepted += r.get("accepted", 0)
    row = {"config": label, "tok_s": tokens / total,
           "acceptance": accepted / drafted if drafted else None}
    rows.append(row)
    acc = f", {100 * row['acceptance']:.0f}% of drafted tokens accepted" if drafted else ""
    print(f"{label:16s}: {row['tok_s']:5.1f} tok/s ({row['tok_s'] / rows[0]['tok_s']:.2f}x){acc}",
          flush=True)
(ROOT / "bench/results/speculative.json").write_text(
    json.dumps({"n": N, "prompts": PROMPTS, "rows": rows}, indent=1) + "\n", newline="\n")
