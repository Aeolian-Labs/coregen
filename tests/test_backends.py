"""Any core, any host: backend dispatch, argv, and the external (no-spawn) path.

Hermetic: no GPU, no vllm binary, no network — subprocess and the bridge are patched.
"""

from __future__ import annotations

import pytest

from coregen import serve as sv
from coregen.hosts import DEFAULT_HOST, add_host, get_host, validate_host


def _host(**kw):
    return dict(DEFAULT_HOST, **kw)


def test_default_backend_is_llama():
    assert DEFAULT_HOST["backend"] == "llama"


def test_validate_rejects_unknown_backend():
    with pytest.raises(SystemExit):
        validate_host("A", _host(backend="tgi"))


def test_validate_requires_the_fields_each_backend_needs():
    with pytest.raises(SystemExit):
        validate_host("A", _host(backend="vllm"))          # no hf
    with pytest.raises(SystemExit):
        validate_host("A", _host(backend="external"))      # no url
    with pytest.raises(SystemExit):
        validate_host("A", _host(backend="llama"))         # no gguf/llama
    validate_host("A", _host(backend="external", url="http://127.0.0.1:8000/v1"))
    validate_host("A", _host(backend="vllm", hf="org/model"))
    validate_host("A", _host(gguf="a.gguf", llama="/bin/llama-server"))


def test_add_host_keeps_backend_and_url(tmp_path):
    add_host(tmp_path, "E", backend="external", url="http://127.0.0.1:8000/v1")
    h = get_host(tmp_path, "E")
    assert h["backend"] == "external"
    assert h["url"].endswith("/v1")


def test_vllm_cmd_pins_identity_and_length():
    cmd = sv.vllm_cmd(_host(port=18000, ctx=4096, alias="nova-core"), "/models/merged")
    assert cmd[:3] == ["vllm", "serve", "/models/merged"]
    assert "--port" in cmd and "18000" in cmd
    assert "--served-model-name" in cmd and "nova-core" in cmd
    assert "--max-model-len" in cmd and "4096" in cmd


def test_vllm_cmd_honours_binary_and_extra_args():
    cmd = sv.vllm_cmd(_host(vllm="/opt/vllm", vllm_args=["--tensor-parallel-size", "2"]), "org/m")
    assert cmd[0] == "/opt/vllm"
    assert cmd[-2:] == ["--tensor-parallel-size", "2"]


def test_vllm_cmd_adds_quantization_only_for_awq():
    assert "--quantization" not in sv.vllm_cmd(_host(quant="Q5_K_M"), "org/m")
    assert "--quantization" in sv.vllm_cmd(_host(quant="awq_marlin"), "org/m")


def test_external_path_spawns_nothing(tmp_path, monkeypatch):
    add_host(tmp_path, "E", backend="external", url="http://127.0.0.1:8000/v1")
    calls = {}

    def fake_popen(*a, **k):  # must not be used
        calls["popen"] = True
        raise AssertionError("external backend must not spawn")

    class FakeBridge:
        def serve_forever(self):
            calls["served"] = True

    monkeypatch.setattr(sv.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(sv, "wait_models", lambda *a, **k: True)
    monkeypatch.setattr(sv, "bridge_serve", lambda *a, **k: FakeBridge())
    sv.run(tmp_path, "E", bridge=True)
    assert calls.get("served") is True and "popen" not in calls


def test_external_path_fails_when_upstream_is_down(tmp_path, monkeypatch):
    add_host(tmp_path, "E", backend="external", url="http://127.0.0.1:8000/v1")
    monkeypatch.setattr(sv, "wait_models", lambda *a, **k: False)
    with pytest.raises(SystemExit):
        sv.run(tmp_path, "E", bridge=False)


def test_rejects_bad_backend_at_serve_time(tmp_path):
    add_host(tmp_path, "A", gguf="x.gguf", llama="/bin/never")
    hosts_file = tmp_path / "hosts.json"
    import json
    d = json.loads(hosts_file.read_text())
    d["A"]["backend"] = "sglang"
    hosts_file.write_text(json.dumps(d))
    with pytest.raises(SystemExit):
        sv.run(tmp_path, "A", bridge=False)


def test_salvage_empty_promotes_reasoning():
    from coregen.bridge import salvage_empty
    d = salvage_empty({"choices": [{"message": {"content": "", "reasoning_content": " the thought "}}]})
    assert d["choices"][0]["message"]["content"] == "the thought"
    assert d["choices"][0]["message"]["content_source"] == "reasoning_content"


def test_salvage_empty_leaves_real_content_alone():
    from coregen.bridge import salvage_empty
    d = salvage_empty({"choices": [{"message": {"content": "done", "reasoning_content": "x"}}]})
    assert d["choices"][0]["message"]["content"] == "done"
    assert "content_source" not in d["choices"][0]["message"]


def test_frame_prepends_or_replaces_the_client_system():
    from coregen.bridge import inflate
    payload = {"messages": [{"role": "system", "content": "client persona"}, {"role": "user", "content": "hi"}]}
    assert inflate(payload, "CORE", "m")["messages"][0]["content"] == "CORE\n\nclient persona"
    assert inflate(payload, "CORE", "m", True)["messages"][0]["content"] == "CORE"
    # and with no system message at all, both modes insert the frame
    assert inflate({"messages": [{"role": "user", "content": "hi"}]}, "CORE", "m", True)["messages"][0] == {
        "role": "system", "content": "CORE"}
