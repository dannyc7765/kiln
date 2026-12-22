"""Draw docs/img/*.png and fill in the BENCHMARKS.md table from bench/results/*.json.

Each engine was run in several configurations (bench/run.py, ENGINES). Every figure here is the
engine's fastest configuration for that cell and metric: prefill and time to first token come
from the configuration with the fastest prefill, and decode, step latency and memory from the one
with the fastest decode. The table names both configurations."""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"kiln": "#257de0", "llama.cpp": "#f47230", "transformers": "#00b894"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


# Every configuration of each engine family, as named in bench/results/.
FAMILIES = {
    "kiln": ["kiln", "kiln-t16"],
    "kiln-int8": ["kiln-int8", "kiln-int8-t16"],
    "kiln-int4": ["kiln-int4", "kiln-int4-t16"],
    "llama.cpp": ["llama.cpp", "llama.cpp-tb16"],
    "llama.cpp-q8_0": ["llama.cpp-q8_0", "llama.cpp-q8_0-tb16"],
    "llama.cpp-q4_0": ["llama.cpp-q4_0", "llama.cpp-q4_0-tb16"],
    "transformers": ["transformers", "transformers-t16", "transformers-eager",
                     "transformers-eager-t16", "transformers-bf16"],
}
DESCRIPTION = {"kiln": "bf16 weights", "llama.cpp": "f16 GGUF, b13581",
               "transformers": "PyTorch, f32 or bf16"}


def setting(result: dict) -> str:
    """A short label for one configuration, from the settings recorded in its result file."""
    s = result["settings"]
    if "threads_batch" in s:
        return f"-tb {s['threads_batch']}"
    if "dtype" in s:
        return f"{s['dtype'].replace('float32', 'f32').replace('bfloat16', 'bf16')} {s['attention']} {s['threads']}t"
    return f"{s['threads']}t"


def best(family: str) -> dict:
    """The family's rows, each made of its fastest configuration's prefill and decode figures."""
    runs = [json.loads((ROOT / "bench" / "results" / f"{n}.json").read_text())
            for n in FAMILIES[family]]
    rows = []
    for i, base in enumerate(runs[0]["rows"]):
        pre = max(runs, key=lambda r: r["rows"][i]["prefill_tok_s"])
        dec = max(runs, key=lambda r: r["rows"][i]["decode_tok_s"])
        row = dict(dec["rows"][i])
        row |= {k: pre["rows"][i][k] for k in ("prefill_tok_s", "ttft_ms")}
        row |= {"prefill_from": setting(pre), "decode_from": setting(dec)}
        assert (row["batch"], row["prompt"]) == (base["batch"], base["prompt"])
        rows.append(row)
    return {"config": DESCRIPTION.get(family, ""), "rows": rows}


def load() -> dict:
    return {name: best(name) for name in COLORS}


def grouped_bars(data, keep, xkey, value, title, subtitle, xlabel, fmt, filename) -> None:
    """One group of bars per grid row for which keep(row) holds, one bar per engine."""
    fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=160)
    width = 0.26
    for i, (name, d) in enumerate(data.items()):
        rows = [r for r in d["rows"] if keep(r)]
        pos = [g + (i - (len(data) - 1) / 2) * width for g in range(len(rows))]
        bars = ax.bar(pos, [r[value] for r in rows], width * 0.92, color=COLORS[name], zorder=2,
                      label=f"{name} ({d['config']})")
        ax.bar_label(bars, [fmt(r[value]) for r in rows], padding=2, fontsize=9, color=INK)
        ax.set_xticks(range(len(rows)), [str(r[xkey]) for r in rows])
    ax.set_xlabel(xlabel)
    ax.set_yticks([])  # every bar carries its value
    ax.margins(y=0.12)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    fig.suptitle(title, x=0.02, y=0.98, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.02, 0.885, subtitle, ha="left", fontsize=10, color=MUTED)
    fig.legend(loc="lower center", ncols=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.2)
    fig.savefig(ROOT / "docs" / "img" / filename)
    plt.close(fig)


def formats_chart() -> None:
    """Decode speed against weight format for kiln and llama.cpp."""
    pairs = [("16-bit", "kiln", "llama.cpp"), ("8-bit", "kiln-int8", "llama.cpp-q8_0"),
             ("4-bit", "kiln-int4", "llama.cpp-q4_0")]
    res = {}
    for _, *names in pairs:
        for n in names:
            res[n] = best(n)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.4), dpi=160, sharey=False)
    for ax, (batch, prompt) in zip(axes, [(1, 128), (8, 128)]):
        for i, (engine, color) in enumerate([(1, COLORS["kiln"]), (2, COLORS["llama.cpp"])]):
            vals = [next(r["decode_tok_s"] for r in res[p[engine]]["rows"]
                         if (r["batch"], r["prompt"]) == (batch, prompt)) for p in pairs]
            pos = [g + (i - 0.5) * 0.36 for g in range(len(pairs))]
            bars = ax.bar(pos, vals, 0.33, color=color, zorder=2,
                          label=["kiln", "llama.cpp b13581"][i] if batch == 1 else None)
            ax.bar_label(bars, ["{:.0f}".format(v) for v in vals], padding=2, fontsize=9)
        ax.set_xticks(range(len(pairs)), [p[0] for p in pairs])
        ax.set_title(f"Batch size {batch}", fontsize=11, color=MUTED, loc="left")
        ax.set_yticks([])
        ax.margins(y=0.12)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    fig.suptitle("Decode throughput by weight format", x=0.02, y=0.98, ha="left", fontsize=14,
                 fontweight="bold")
    fig.text(0.02, 0.885, "Tokens per second, 128-token prompts; higher is better. "
             "Qwen2.5-0.5B, Ryzen 7 5825U, fastest configuration of each", ha="left", fontsize=10,
             color=MUTED)
    fig.legend(loc="lower center", ncols=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.78, bottom=0.17, wspace=0.08)
    fig.savefig(ROOT / "docs" / "img" / "formats.png")
    plt.close(fig)


def write_table(data) -> None:
    lines = ["| Batch | Prompt | Engine | TTFT ms | Prefill tok/s | Decode tok/s (min to max) | "
             "Step p50 / p99 ms | Peak MB | Fastest config: prefill / decode |",
             "|--:|--:|---|--:|--:|--:|--:|--:|---|"]
    for i in range(len(next(iter(data.values()))["rows"])):
        for name, d in data.items():
            r = d["rows"][i]
            lat = f"{r['p50_ms']:.0f} / {r['p99_ms']:.0f}" if "p50_ms" in r else "not reported"
            runs = r["decode_tok_s_all"]
            lines.append(f"| {r['batch']} | {r['prompt']} | {name} | {r['ttft_ms']:,.0f} | "
                         f"{r['prefill_tok_s']:.0f} | {r['decode_tok_s']:.1f} ({min(runs):.1f} to "
                         f"{max(runs):.1f}) | {lat} | {r['peak_mb']:,.0f} | "
                         f"{r['prefill_from']} / {r['decode_from']} |")
    path = ROOT / "BENCHMARKS.md"
    begin, end = "<!-- table:begin -->\n", "<!-- table:end -->"
    text = path.read_text(encoding="utf-8")
    head, rest = text.split(begin)
    path.write_text(head + begin + "\n".join(lines) + "\n" + end + rest.split(end)[1],
                    encoding="utf-8", newline="\n")


def main() -> None:
    data = load()
    write_table(data)
    formats_chart()
    where = "Qwen2.5-0.5B, Ryzen 7 5825U, fastest settings"
    grouped_bars(data, lambda r: r["prompt"] == 128, "batch", "decode_tok_s",
                 "Decode throughput by batch size",
                 f"Tokens per second, all sequences together; higher is better. {where}",
                 "Batch size (128-token prompts)", "{:.0f}".format, "decode_throughput.png")
    grouped_bars(data, lambda r: r["batch"] == 1, "prompt", "ttft_ms",
                 "Time to first token by prompt length",
                 f"Milliseconds; lower is better. {where}",
                 "Prompt length in tokens (batch size 1)", "{:,.0f}".format, "ttft.png")
    grouped_bars(data, lambda r: r["prompt"] == 128, "batch", "peak_mb",
                 "Peak resident memory by batch size",
                 f"Megabytes, including mapped weights; lower is better. {where}",
                 "Batch size (128-token prompts)", "{:,.0f}".format, "memory.png")


if __name__ == "__main__":
    main()
