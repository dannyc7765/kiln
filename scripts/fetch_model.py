"""Download a model listed in models.json. Standard library only.

    python scripts/fetch_model.py                 # the default model
    python scripts/fetch_model.py smollm2-135m
"""
import argparse
import json
import pathlib
import shutil
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
FILES = ["config.json", "generation_config.json", "tokenizer.json",
         "tokenizer_config.json", "model.safetensors"]


def fetch(url: str, dest: pathlib.Path) -> None:
    if dest.exists():
        print(f"  have {dest.name}")
        return
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "kiln-fetch"})
    with urllib.request.urlopen(req) as r, open(part, "wb") as f:
        expected = int(r.headers.get("Content-Length") or 0)
        shutil.copyfileobj(r, f, 1 << 20)
    size = part.stat().st_size
    if expected and size != expected:
        part.unlink()
        raise OSError(f"{dest.name}: got {size} of {expected} bytes")
    part.replace(dest)  # a file with its final name is always complete
    print(f"  got  {dest.name} ({size / 1e6:.1f} MB)")


def main() -> int:
    registry = json.loads((ROOT / "models.json").read_text())
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", nargs="?", default=registry["default"],
                    choices=sorted(registry["models"]))
    name = ap.parse_args().name
    spec = registry["models"][name]
    out = ROOT / "models" / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"{spec['repo']}@{spec['revision'][:8]} -> {out}")
    for f in FILES:
        fetch(f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{f}", out / f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
