"""The HTTP server, driven over real sockets with SmolLM2."""
import http.client
import json
import socket
import subprocess
import threading
import time

import pytest

from reference import PROMPTS, reference


@pytest.fixture(scope="module")
def server(kiln, model_dir, model):
    if model != "smollm2-135m":
        pytest.skip("server tests use the small model")
    with socket.socket() as s:  # a free port
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([str(kiln.exe), "serve", "--model", str(model_dir), "--port", str(port),
                             "--max-batch", "4"], stderr=subprocess.PIPE)
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.1).close()
            break
        except OSError:
            time.sleep(0.1)
    yield port
    proc.kill()
    proc.wait()


def call(port, path, body=None, method=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    c.request(method or ("POST" if body is not None else "GET"), path,
              body=json.dumps(body) if isinstance(body, dict) else body)
    r = c.getresponse()
    return r.status, r.read().decode()


def stream(port, path, body):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    c.request("POST", path, json.dumps({**body, "stream": True}))
    r = c.getresponse()
    assert r.status == 200 and r.getheader("Content-Type") == "text/event-stream"
    events = [line[6:] for line in r.read().decode().split("\n") if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    return [json.loads(e) for e in events[:-1]]


def test_models_and_health(server):
    assert json.loads(call(server, "/v1/models")[1])["data"][0]["id"] == "smollm2-135m"
    assert call(server, "/health")[0] == 200


def test_completion_is_greedy_reference(server, model, model_dir):
    """temperature 0 must reproduce transformers token for token."""
    ref = reference(model, model_dir)["fact"]
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    status, body = call(server, "/v1/completions", {"prompt": PROMPTS["fact"], "max_tokens": 20,
                                                     "temperature": 0})
    out = json.loads(body)
    assert status == 200 and out["usage"]["completion_tokens"] == 20
    assert out["choices"][0]["text"] == tok.decode(ref["greedy"][:20].tolist())


def test_chat_template_matches_transformers(server, model_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    for messages in ([{"role": "user", "content": "Hi"}],
                     [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
                      {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "Bye"}]):
        want = len(tok.apply_chat_template(messages, add_generation_prompt=True)["input_ids"])
        out = json.loads(call(server, "/v1/chat/completions",
                              {"messages": messages, "max_tokens": 1, "temperature": 0})[1])
        assert out["usage"]["prompt_tokens"] == want


def test_streaming_matches_non_streaming(server):
    body = {"messages": [{"role": "user", "content": "Name three colors."}], "max_tokens": 30,
            "temperature": 0.8, "seed": 7}
    whole = json.loads(call(server, "/v1/chat/completions", body)[1])
    chunks = stream(server, "/v1/chat/completions", body)
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == whole["choices"][0]["message"]["content"]
    assert chunks[-1]["choices"][0]["finish_reason"] == whole["choices"][0]["finish_reason"]


def test_seed_is_reproducible_and_matters(server):
    def run(seed):
        body = {"prompt": "Once upon a time", "max_tokens": 24, "temperature": 1.0, "seed": seed}
        return json.loads(call(server, "/v1/completions", body)[1])["choices"][0]["text"]
    assert run(1) == run(1)
    assert len({run(s) for s in range(4)}) > 1


def test_stop_string(server):
    ref = json.loads(call(server, "/v1/completions",
                          {"prompt": PROMPTS["fact"], "max_tokens": 20, "temperature": 0})[1])
    text = ref["choices"][0]["text"]
    stop = text[5:9]
    out = json.loads(call(server, "/v1/completions", {"prompt": PROMPTS["fact"], "max_tokens": 20,
                                                       "temperature": 0, "stop": [stop]})[1])
    assert out["choices"][0]["text"] == text[: text.index(stop)]
    assert out["choices"][0]["finish_reason"] == "stop"


def test_concurrent_requests_match_sequential(server):
    prompts = ["The sky is", "Paris is", "Water boils at", "My favourite food is", "Cats are",
               "The year 2000 was"]
    def one(p):
        return json.loads(call(server, "/v1/completions",
                               {"prompt": p, "max_tokens": 16, "temperature": 0})[1])["choices"][0]["text"]
    sequential = [one(p) for p in prompts]
    results = [None] * len(prompts)
    threads = [threading.Thread(target=lambda i=i: results.__setitem__(i, one(prompts[i])))
               for i in range(len(prompts))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == sequential


def test_client_disconnect_cancels(server):
    s = socket.create_connection(("127.0.0.1", server))
    body = json.dumps({"prompt": "Count forever:", "max_tokens": 4000, "stream": True}).encode()
    s.sendall(b"POST /v1/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
    s.recv(4096)
    s.close()
    for _ in range(100):
        m = call(server, "/metrics")[1]
        if "kiln_requests_cancelled_total 1" in m and "kiln_running_sequences 0" in m:
            return
        time.sleep(0.1)
    pytest.fail(m)


@pytest.mark.parametrize("body,status", [
    ("not json", 400), ({"prompt": 3}, 400), ({"messages": []}, 400),
    ({"prompt": "x", "temperature": 9}, 400), ({"prompt": "x", "max_tokens": 10**7}, 400),
    ({"messages": [{"role": "tool", "content": "x"}]}, 400),
])
def test_bad_requests(server, body, status):
    code, text = call(server, "/v1/completions" if "messages" not in str(body) else
                      "/v1/chat/completions", body)
    assert code == status and "error" in json.loads(text)


def test_unknown_route_and_method(server):
    assert call(server, "/nope")[0] == 404
    assert call(server, "/v1/completions", method="GET")[0] == 405
