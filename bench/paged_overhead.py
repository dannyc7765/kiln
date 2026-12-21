"""Speed of the paged cache relative to the contiguous one. Takes about a minute.

    python bench/paged_overhead.py
"""
import json
import pathlib
import statistics
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXE = next(p for p in (ROOT / "build/kiln.exe", ROOT / "build/kiln") if p.exists())


def run(*flags):
    out = subprocess.run([EXE, "bench", "--model", ROOT / "models/qwen2.5-0.5b", "--batch", "4",
                          "--prompt-len", "256", "--n", "33", "--repeat", "1", *flags],
                         check=True, capture_output=True, text=True).stdout
    r = json.loads(out)
    return r["prefill_s"], statistics.median(r["steps_s"])


contiguous, paged = [], []
for _ in range(4):  # interleaved, so drifting background load hits both alike
    contiguous.append(run())
    paged.append(run("--paged"))
result = {"batch": 4, "prompt": 256, "block_tokens": 16}
for i, what in enumerate(("prefill_s", "step_s")):
    c, p = (statistics.median(r[i] for r in rows) for rows in (contiguous, paged))
    result[what] = {"contiguous": c, "paged": p, "all": [[r[i] for r in contiguous],
                                                         [r[i] for r in paged]]}
    print(f"{what}: contiguous {c:.4f}, paged {p:.4f} ({100 * (p / c - 1):+.1f}%)  "
          f"spread {min(r[i] for r in contiguous):.4f}-{max(r[i] for r in contiguous):.4f}, "
          f"{min(r[i] for r in paged):.4f}-{max(r[i] for r in paged):.4f}")
(ROOT / "bench/results/paged_overhead.json").write_text(json.dumps(result) + "\n", newline="\n")
