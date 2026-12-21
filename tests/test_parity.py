"""The engine must reproduce Hugging Face transformers."""
import json

import numpy as np
import pytest

from reference import N_NEW, PROMPTS, reference


@pytest.fixture(scope="session")
def ref(model, model_dir):
    return reference(model, model_dir)


def csv(ids):
    return ",".join(map(str, ids))


@pytest.mark.parametrize("prompt", PROMPTS)
def test_logits_match(kiln, model_dir, ref, prompt, tmp_path):
    want = ref[prompt]["logits"]
    out = tmp_path / "logits.bin"
    kiln("logits", "--model", model_dir, "--ids", csv(ref[prompt]["ids"]), "--out", out)
    got = np.fromfile(out, dtype="<f4").reshape(want.shape)
    diff = np.abs(got - want)
    print(f"max |diff| {diff.max():.2e}, mean {diff.mean():.2e}, logit std {want.std():.2f}")
    assert diff.max() < 2e-3
    assert (got.argmax(-1) == want.argmax(-1)).all()


@pytest.mark.parametrize("prompt", PROMPTS)
def test_greedy_matches_token_for_token(kiln, model_dir, ref, prompt):
    out = json.loads(kiln("generate", "--model", model_dir, "--ids", csv(ref[prompt]["ids"]),
                          "--n", N_NEW, "--ignore-eos", "--json"))
    assert out["ids"] == ref[prompt]["greedy"].tolist()


def test_cache_is_bit_identical(kiln, model_dir, ref, tmp_path):
    """Feeding the prompt in pieces through the cache must not change a single bit."""
    ids = csv(ref["code"]["ids"])
    whole = tmp_path / "whole.bin"
    kiln("logits", "--model", model_dir, "--ids", ids, "--out", whole)
    for chunk in (1, 5):
        pieces = tmp_path / f"chunk{chunk}.bin"
        kiln("logits", "--model", model_dir, "--ids", ids, "--out", pieces, "--chunk", chunk)
        assert pieces.read_bytes() == whole.read_bytes()


def test_paged_cache_is_bit_identical(kiln, model_dir, ref, tmp_path):
    """The long prompt spans many 16-token blocks; chunks of 37 straddle their boundaries."""
    args = ("logits", "--model", model_dir, "--ids", csv(ref["long"]["ids"]), "--chunk", 37)
    kiln(*args, "--out", tmp_path / "contiguous.bin")
    kiln(*args, "--out", tmp_path / "paged.bin", "--paged")
    assert (tmp_path / "paged.bin").read_bytes() == (tmp_path / "contiguous.bin").read_bytes()


@pytest.mark.parametrize("shape", ["roomy", "chunked", "preempting"])
def test_scheduler_matches_reference(kiln, model_dir, ref, shape):
    """Batching, split prompts and preemption must not change any request's tokens."""
    prompts, max_new, limits = {
        "roomy": (list(PROMPTS), (N_NEW, 9, 40, 25, 31), {}),
        "chunked": (list(PROMPTS), (N_NEW, 9, 40, 25, 31), {"max_batch": 3, "step_tokens": 7}),
        # Four prompts of at most two blocks are admitted together, then outgrow the pool.
        "preempting": (["fact", "code", "chat", "unicode"], [N_NEW] * 4, {"kv_blocks": 12}),
    }[shape]
    requests = [{"ids": ref[p]["ids"].tolist(), "max_new": n} for p, n in zip(prompts, max_new)]
    out = json.loads(kiln("batch", "--model", model_dir,
                          stdin=json.dumps({"requests": requests, **limits}).encode()))
    for p, r, got in zip(prompts, requests, out["outputs"], strict=True):
        assert got == ref[p]["greedy"][: r["max_new"]].tolist(), p
    assert (out["preemptions"] > 0) == (shape == "preempting")


def test_perplexity_matches_reference(kiln, model_dir, ref, tmp_path):
    logits, ids = ref["long"]["logits"].astype(np.float64), ref["long"]["ids"]
    top = logits[:-1].max(-1, keepdims=True)
    logp = logits[:-1] - top - np.log(np.exp(logits[:-1] - top).sum(-1, keepdims=True))
    want = -logp[np.arange(len(ids) - 1), ids[1:]].mean()
    text = tmp_path / "text.txt"
    text.write_bytes(PROMPTS["long"].encode())
    out = json.loads(kiln("perplexity", "--model", model_dir, "--file", text))
    assert out["tokens"] == len(ids) - 1
    assert abs(out["nll"] - want) < 1e-4


@pytest.mark.parametrize("draft", ["self", "int4"])
def test_speculative_equals_greedy(kiln, model_dir, ref, draft):
    """A draft can change the speed, never the output. The model drafting for itself must
    accept everything; its int4 copy disagrees sometimes and must still change nothing."""
    if draft == "int4" and not (model_dir / "model.int4.safetensors").exists():
        kiln("quantize", "--model", model_dir, "--bits", 4)
    flags = ["--draft-quant", "int4"] if draft == "int4" else []
    for prompt in ("code", "chat"):
        for k in (1, 4):
            out = json.loads(kiln("generate", "--model", model_dir, "--ids", csv(ref[prompt]["ids"]),
                                  "--n", 40, "--ignore-eos", "--json", "--draft", model_dir,
                                  "--k", k, *flags))
            assert out["ids"] == ref[prompt]["greedy"][:40].tolist(), (prompt, k)
            if draft == "self":
                assert out["accepted"] == out["drafted"]
            else:
                assert 0 < out["accepted"] < out["drafted"]


def test_cached_generation_matches_uncached(kiln, model_dir, ref):
    args = ("generate", "--model", model_dir, "--ids", csv(ref["code"]["ids"]), "--n", N_NEW,
            "--ignore-eos", "--json")
    cached, uncached = json.loads(kiln(*args)), json.loads(kiln(*args, "--no-cache"))
    assert cached["ids"] == uncached["ids"]
    assert cached["at_s"][-1] < uncached["at_s"][-1]


def test_stops_at_eos(kiln, model_dir, ref):
    eos = json.loads((model_dir / "generation_config.json").read_text())["eos_token_id"]
    eos = eos if isinstance(eos, list) else [eos]
    want = []
    for t in ref["chat"]["greedy"].tolist():
        if t in eos:
            break
        want.append(t)
    out = json.loads(kiln("generate", "--model", model_dir, "--ids", csv(ref["chat"]["ids"]),
                          "--n", N_NEW, "--json"))
    assert out["ids"] == want
