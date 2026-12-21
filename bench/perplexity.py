"""Perplexity of each weight format on the start of the WikiText-2 test set.

    python scripts/fetch_wikitext.py && python bench/perplexity.py   # 1 to 2 minutes per format
    python bench/perplexity.py int4            # redo one, keeping the others
"""
import json
import math
import pathlib
import statistics
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXE = next(p for p in (ROOT / "build/kiln.exe", ROOT / "build/kiln") if p.exists())
WINDOWS = 32

OUT = ROOT / "bench/results/perplexity.json"
result = json.loads(OUT.read_text()) if len(sys.argv) > 1 else {}
for name in sys.argv[1:] or ("bf16", "int8", "int4"):
    flags = [] if name == "bf16" else ["--quant", name]
    r = result[name] = json.loads(subprocess.run(
        [EXE, "perplexity", "--model", ROOT / "models/qwen2.5-0.5b", "--file",
         ROOT / "data/wikitext2-test.txt", "--windows", str(WINDOWS), *flags],
        check=True, capture_output=True, text=True).stdout)
    # Every format scores the same text, so the paired difference per window is far less
    # noisy than either perplexity on its own.
    per_token = WINDOWS / r["tokens"]
    delta = [(a - b) * per_token for a, b in zip(r["window_nll"], result["bf16"]["window_nll"])]
    r["delta_nll"] = statistics.mean(delta)
    r["delta_nll_stderr"] = statistics.stdev(delta) / math.sqrt(len(delta))
    print(f"{name}: perplexity {r['perplexity']:.3f} ({100 * (math.exp(r['delta_nll']) - 1):+.2f}%), "
          f"delta nll {r['delta_nll']:+.5f} +- {r['delta_nll_stderr']:.5f}, "
          f"{r['tokens']} tokens in {r['seconds']:.0f} s", flush=True)
OUT.write_text(json.dumps(result) + "\n", newline="\n")
