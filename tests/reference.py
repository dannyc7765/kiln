"""Reference outputs from Hugging Face transformers in float32, cached on disk."""
import hashlib
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
N_NEW = 64
PROMPTS = {
    "fact": "The capital of France is",
    "code": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "chat": "<|im_start|>user\nExplain what a CPU cache is in two sentences.<|im_end|>\n"
            "<|im_start|>assistant\n",
    "unicode": "Voici une recette simple de crêpes françaises. 材料は小麦粉、",
    "long": "In computer architecture, memory bandwidth is the rate at which data can be read "
            "from or stored into memory by a processor. " * 8 + "In summary,",
}


def reference(model: str, model_dir: pathlib.Path) -> dict[str, dict[str, np.ndarray]]:
    """prompt name -> {ids, greedy, logits}; logits covers every prompt position."""
    import transformers

    revision = json.loads((ROOT / "models.json").read_text())["models"][model]["revision"]
    key = hashlib.sha256(
        json.dumps([PROMPTS, N_NEW, revision, transformers.__version__]).encode()).hexdigest()[:12]
    cache = ROOT / ".cache" / "reference" / f"{model}-{key}.npz"
    if not cache.exists():
        _generate(model_dir, cache)
    with np.load(cache) as z:
        return {p: {f: z[f"{p}.{f}"] for f in ("ids", "greedy", "logits")} for p in PROMPTS}


def _generate(model_dir: pathlib.Path, cache: pathlib.Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    out = {}
    with torch.inference_mode():
        for name, text in PROMPTS.items():
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
            r = model(ids, use_cache=True)
            out[f"{name}.ids"] = ids[0].numpy()
            out[f"{name}.logits"] = r.logits[0].numpy()
            # A plain argmax loop: generate() would apply the repetition penalty that
            # Qwen's generation_config.json turns on.
            greedy = [int(r.logits[0, -1].argmax())]
            while len(greedy) < N_NEW:
                r = model(torch.tensor([[greedy[-1]]]), past_key_values=r.past_key_values,
                          use_cache=True)
                greedy.append(int(r.logits[0, -1].argmax()))
            out[f"{name}.greedy"] = np.array(greedy)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(cache)
