"""Record the README demo: real commands, real output, real timing.

    python scripts/demo.py       # writes docs/demo.cast, and docs/demo.gif if agg is available

Runs a server, streams a chat completion, load-tests with 8 concurrent clients and shows
quantized generation. agg: https://github.com/asciinema/agg (put it in baselines/tools/).
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXE = "./build/kiln.exe" if (ROOT / "build/kiln.exe").exists() else "./build/kiln"
PY = pathlib.Path(sys.executable).name.replace(".exe", "")
PORT = 8123
events, t0 = [], time.perf_counter()


def out(text):
    events.append([round(time.perf_counter() - t0, 3), "o", text.replace("\n", "\r\n")])


def type_command(cmd):
    out("\x1b[1;32m$\x1b[0m ")
    for ch in cmd:
        out(ch)
        time.sleep(0.025)
    out("\n")


def run(cmd, show=None):
    type_command(show or " ".join(cmd))
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env=os.environ | {"PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"})
    buf = b""
    while chunk := p.stdout.read1(256):
        buf += chunk
        try:
            out(buf.decode())
            buf = b""
        except UnicodeDecodeError:
            pass  # wait for the rest of a multibyte character
    p.wait()
    time.sleep(1.0)


def main():
    type_command(f"{EXE} serve --port {PORT} &")
    server = subprocess.Popen([EXE, "serve", "--port", str(PORT), "--max-batch", "8"], cwd=ROOT,
                              stderr=subprocess.PIPE)
    out(server.stderr.readline().decode())
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health")
            break
        except OSError:
            time.sleep(0.1)
    # One unrecorded request first, so the demo does not show the weights faulting in.
    warm = json.dumps({"prompt": "Hi", "max_tokens": 2}).encode()
    urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions", warm))
    try:
        run([PY, "scripts/chat.py", "--url", f"http://127.0.0.1:{PORT}", "--max-tokens", "90",
             "Give three short tips for writing fast C++ code."],
            'python scripts/chat.py "Give three short tips for writing fast C++ code."')
        run([PY, "scripts/loadtest.py", "--url", f"http://127.0.0.1:{PORT}", "--concurrency", "8",
             "--requests", "8", "--max-tokens", "48"],
            "python scripts/loadtest.py --concurrency 8 --requests 8 --max-tokens 48")
    finally:
        server.kill()
    run([EXE, "generate", "--quant", "int4", "--chat", "--n", "60", "--prompt",
         "Write a haiku about memory bandwidth."],
        f'{EXE} generate --quant int4 --chat --prompt "Write a haiku about memory bandwidth."')

    cast = ROOT / "docs/demo.cast"
    header = {"version": 2, "width": 110, "height": 30, "title": "kiln demo"}
    cast.write_text("\n".join([json.dumps(header)] + [json.dumps(e) for e in events]) + "\n",
                    encoding="utf-8", newline="\n")
    print(f"wrote {cast} ({events[-1][0]:.0f} s)")
    agg = shutil.which("agg") or ROOT / "baselines/tools/agg.exe"
    if pathlib.Path(agg).exists():
        subprocess.run([str(agg), "--font-size", "16", "--idle-time-limit", "2", str(cast),
                        str(ROOT / "docs/demo.gif")], check=True)
        print("wrote docs/demo.gif")


if __name__ == "__main__":
    main()
