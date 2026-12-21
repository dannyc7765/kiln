import json
import os
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
REGISTRY = json.loads((ROOT / "models.json").read_text())["models"]


def pytest_generate_tests(metafunc):
    if "model" in metafunc.fixturenames:
        tested = [m for m, spec in REGISTRY.items() if "note" not in spec]
        metafunc.parametrize("model", tested, scope="session")


@pytest.fixture(scope="session")
def model_dir(model):
    path = ROOT / "models" / model
    if not (path / "model.safetensors").exists():
        # CI names the models it downloaded, so a failed download cannot pass as a skip.
        if model in os.environ.get("KILN_REQUIRE_MODELS", "").split(","):
            pytest.fail(f"{model} is required but not downloaded")
        pytest.skip(f"{model} not downloaded (scripts/fetch_model.py {model})")
    return path


@pytest.fixture(scope="session")
def kiln():
    build = pathlib.Path(os.environ.get("KILN_BUILD", ROOT / "build"))
    exe = next((p for p in (build / "kiln.exe", build / "kiln") if p.exists()), None)
    assert exe, f"no kiln binary in {build}; build first"

    def run(*args, stdin=None):
        r = subprocess.run([str(exe), *map(str, args)], input=stdin, capture_output=True,
                           timeout=600)
        assert r.returncode == 0, r.stderr.decode(errors="replace")
        return r.stdout.decode("utf-8")

    run.exe = exe
    return run
