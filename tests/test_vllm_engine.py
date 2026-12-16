"""VLLMEngine against a fake server that speaks the documented vLLM OpenAI-compatible shapes."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import ClassVar

import pytest

from pinrl.engine.base import POLICY, EngineError
from pinrl.engine.vllm import VLLMEngine

GEN_IDS = [9707, 13, 151645]  # "Hello", ".", <|im_end|>


class FakeVLLM(BaseHTTPRequestHandler):
    calls: ClassVar[list] = []
    fail: ClassVar[list] = []  # HTTP statuses to answer with first, one per request

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeVLLM.calls.append((self.path, body))
        if FakeVLLM.fail:
            self.send_response(FakeVLLM.fail.pop(0))
            self.send_header("Content-Length", "0")
            return self.end_headers()
        if self.path in ("/v1/load_lora_adapter", "/v1/unload_lora_adapter"):
            return self._send(b"Success", "text/plain")
        if "prompt_logprobs" in body:  # score mode: logprob of token at position i is -0.1 * i
            plp = [None] + [
                {str(t): {"logprob": -0.1 * i, "rank": 1}} for i, t in enumerate(body["prompt"]) if i
            ]
            out = {"choices": [{"text": "", "prompt_logprobs": plp}]}
        else:
            out = {
                "choices": [
                    {
                        "text": "Hello.",
                        "logprobs": {
                            "tokens": [f"token_id:{t}" for t in GEN_IDS],
                            "token_logprobs": [-0.5, -0.25, -0.125],
                        },
                    }
                ]
            }
        self._send(json.dumps(out).encode(), "application/json")

    def _send(self, data, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    FakeVLLM.calls = []
    FakeVLLM.fail = []
    srv = HTTPServer(("127.0.0.1", 0), FakeVLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


MSG = [{"role": "user", "content": "hi"}]


def test_generate_parses_token_ids_and_logprobs(server, tokenizer):
    eng = VLLMEngine(server, "base", tokenizer)
    g = eng.generate(MSG, POLICY)
    assert g.response_ids == GEN_IDS and g.logprobs == [-0.5, -0.25, -0.125]
    assert g.text == "Hello."
    assert FakeVLLM.calls[-1][1]["model"] == "base"  # no adapter loaded yet: zero-init LoRA == base


def test_generate_pins_every_sampling_knob(server, tokenizer):
    """vLLM fills unset knobs from the checkpoint's generation_config; all must be plain sampling."""
    VLLMEngine(server, "base", tokenizer).generate(MSG, POLICY)
    body = FakeVLLM.calls[-1][1]
    plain = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0}
    assert {k: body[k] for k in plain} == plain
    assert body["presence_penalty"] == body["frequency_penalty"] == 0.0


def test_transient_server_errors_are_retried(server, tokenizer):
    FakeVLLM.fail = [503, 503]
    g = VLLMEngine(server, "base", tokenizer, backoff=0).generate(MSG, POLICY)
    assert g.response_ids == GEN_IDS and len(FakeVLLM.calls) == 3


def test_bad_request_and_exhausted_retries_raise_engine_error(server, tokenizer):
    FakeVLLM.fail = [400]  # not transient: no retry
    with pytest.raises(EngineError, match="HTTP 400"):
        VLLMEngine(server, "base", tokenizer, backoff=0).generate(MSG, POLICY)
    assert len(FakeVLLM.calls) == 1
    FakeVLLM.fail = [503] * 3
    with pytest.raises(EngineError, match="HTTP 503"):
        VLLMEngine(server, "base", tokenizer, retries=2, backoff=0).generate(MSG, POLICY)
    assert len(FakeVLLM.calls) == 4


def test_prefix_and_score_use_prompt_logprobs(server, tokenizer):
    eng = VLLMEngine(server, "base", tokenizer)
    prefix_ids = tokenizer.encode("[FEED]", add_special_tokens=False)
    g = eng.generate(MSG, POLICY, prefix="[FEED]")
    assert g.response_ids[: len(prefix_ids)] == prefix_ids
    n_prompt = len(g.prompt_ids)
    expected = [-0.1 * (n_prompt + i) for i in range(len(prefix_ids))]
    assert g.logprobs[: len(prefix_ids)] == pytest.approx(expected)
    assert eng.score(MSG, ["[FEED]"], POLICY)[0] == pytest.approx(expected)


def test_load_adapter_rotates_names(server, tokenizer):
    eng = VLLMEngine(server, "base", tokenizer)
    eng.load_adapter("/runs/a", POLICY)
    eng.load_adapter("/runs/b", POLICY)
    paths = [(p, b.get("lora_name")) for p, b in FakeVLLM.calls]
    assert paths == [
        ("/v1/load_lora_adapter", "policy-v1"),
        ("/v1/load_lora_adapter", "policy-v2"),
        ("/v1/unload_lora_adapter", "policy-v1"),
    ]
    eng.generate(MSG, POLICY)
    assert FakeVLLM.calls[-1][1]["model"] == "policy-v2"
    eng.generate(MSG, None)
    assert FakeVLLM.calls[-1][1]["model"] == "base"
    assert eng.version == 2
