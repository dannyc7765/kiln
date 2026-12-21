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
