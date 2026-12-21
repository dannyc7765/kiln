"""Draw docs/img/*.png and fill in the BENCHMARKS.md table from bench/results/*.json."""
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


def load() -> dict:
    out = {}
    for name in COLORS:
        path = ROOT / "bench" / "results" / f"{name}.json"
        if path.exists():
            out[name] = json.loads(path.read_text())
    return out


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


def write_table(data) -> None:
    lines = ["| Batch | Prompt | Engine | TTFT ms | Prefill tok/s | Decode tok/s (min to max) | "
             "Step p50 / p99 ms | Peak MB |", "|--:|--:|---|--:|--:|--:|--:|--:|"]
    for i in range(len(next(iter(data.values()))["rows"])):
        for name, d in data.items():
            r = d["rows"][i]
            lat = f"{r['p50_ms']:.0f} / {r['p99_ms']:.0f}" if "p50_ms" in r else "not reported"
            runs = r["decode_tok_s_all"]
            lines.append(f"| {r['batch']} | {r['prompt']} | {name} | {r['ttft_ms']:,.0f} | "
                         f"{r['prefill_tok_s']:.0f} | {r['decode_tok_s']:.1f} ({min(runs):.1f} to "
                         f"{max(runs):.1f}) | {lat} | {r['peak_mb']:,.0f} |")
    path = ROOT / "BENCHMARKS.md"
    begin, end = "<!-- table:begin -->\n", "<!-- table:end -->"
    text = path.read_text(encoding="utf-8")
    head, rest = text.split(begin)
    path.write_text(head + begin + "\n".join(lines) + "\n" + end + rest.split(end)[1],
                    encoding="utf-8", newline="\n")


def main() -> None:
    data = load()
    write_table(data)
    where = "Qwen2.5-0.5B, Ryzen 7 5825U, 8 threads"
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
