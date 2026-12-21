"""Download the pinned llama.cpp build and the GGUF weights the benchmarks compare against.

    python scripts/fetch_baselines.py            # f16 only (1 GB)
    python scripts/fetch_baselines.py q8_0 q4_0  # quantized files
"""
import hashlib
import pathlib
import platform
import sys
import zipfile

from fetch_model import fetch

ROOT = pathlib.Path(__file__).resolve().parent.parent / "baselines"
TAG = "b13581"
ZIP = f"llama-{TAG}-bin-win-cpu-x64.zip"
SHA256 = "9760b160c061e02bb024f2d64de00a08dd5cd449654b4a831f13d350be3703a4"
GGUF = ("https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/"
        "9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-{}.gguf")


def main() -> None:
    ROOT.mkdir(exist_ok=True)
    if platform.system() == "Windows":
        archive = ROOT / ZIP
        fetch(f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/{ZIP}", archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
            archive.unlink()
            sys.exit(f"{ZIP}: checksum mismatch, deleted")
        with zipfile.ZipFile(archive) as z:
            z.extractall(ROOT / f"llama-{TAG}")
    else:
        print(f"build llama.cpp {TAG} into {ROOT / f'llama-{TAG}'} yourself on this platform")
    for quant in sys.argv[1:] or ["fp16"]:
        fetch(GGUF.format(quant), ROOT / f"qwen2.5-0.5b-{quant}.gguf")


if __name__ == "__main__":
    main()
