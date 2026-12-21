"""End-to-end effect of the fused attention kernel at long context. About a minute.

    python bench/fused_attention.py
"""
import json
import pathlib
import statistics
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXE = next(p for p in (ROOT / "build/kiln.exe", ROOT / "build/kiln") if p.exists())
PROMPT = 2048


def run(*flags):
    out = subprocess.run([EXE, "bench", "--model", ROOT / "models/qwen2.5-0.5b", "--prompt-len",
                          str(PROMPT), "--n", "17", "--repeat", "1", *flags],
                         check=True, capture_output=True, text=True).stdout
    r = json.loads(out)
    return r["prefill_s"], statistics.median(r["steps_s"])


rows = {"fused": [], "unfused": []}
for _ in range(2):  # interleaved
    rows["fused"].append(run())
    rows["unfused"].append(run("--unfused"))
result = {"prompt": PROMPT}
for i, what in enumerate(("prefill_s", "decode_step_s")):
    f, u = (statistics.median(r[i] for r in rows[k]) for k in ("fused", "unfused"))
    result[what] = {"fused": f, "unfused": u, "runs": {k: [r[i] for r in v] for k, v in rows.items()}}
    print(f"{what}: unfused {u:.3f}, fused {f:.3f} ({100 * (1 - f / u):.1f}% less)")
(ROOT / "bench/results/fused_attention.json").write_text(json.dumps(result) + "\n", newline="\n")
