"""serve: model server + optional bridge, one command.

Three backends, chosen by the host entry's ``backend`` field:

* ``llama``    — llama-server on a GGUF (the forged artifact). Default.
* ``vllm``     — ``vllm serve`` on the merged HF directory (or the original repo id);
                 the forge's HF export, for stacks that never touch GGUF.
* ``external`` — nothing is spawned: the host already runs somewhere (vLLM on another
                 box, TGI, a gateway, LM Studio). ``serve`` just puts the frame in front.

The split matters because the *core* is text and the *host* is whatever answers: the bridge
is a plain OpenAI proxy, so any OpenAI-compatible runtime can host any model under any core.
"""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from .bridge import serve as bridge_serve
from .hosts import get_host

BACKENDS = ("llama", "vllm", "external")


def wait_health(port: int, tries: int = 60) -> bool:
    for _ in range(tries):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def wait_models(upstream: str, tries: int = 60) -> bool:
    """Readiness for backends without /health (vLLM, gateways): a /models answer is enough."""
    for _ in range(tries):
        try:
            with urllib.request.urlopen(upstream.rstrip("/") + "/models", timeout=2) as r:
                if r.status < 400:
                    return True
        except Exception:
            time.sleep(1)
    return False


def llama_cmd(h: dict, gguf: str) -> list[str]:
    cmd = [h["llama"], "-m", gguf, "-c", str(h.get("ctx", 8192)), "-ngl", str(h.get("ngl", 99)),
           "--host", "127.0.0.1", "--port", str(h["port"]), "--alias", h.get("alias") or "core-model", "--jinja"]
    return cmd


def vllm_cmd(h: dict, target: str) -> list[str]:
    """vLLM argv. The chat template comes from the tokenizer, so nothing is plumbed here: only
    length and identity are pinned, and extra flags pass through ``vllm_args``."""
    cmd = [h.get("vllm") or "vllm", "serve", target,
           "--host", "127.0.0.1", "--port", str(h["port"]),
           "--served-model-name", h.get("alias") or "core-model",
           "--max-model-len", str(h.get("ctx", 8192))]
    if h.get("quant") and str(h["quant"]).startswith("awq"):
        cmd += ["--quantization", str(h["quant"])]
    return cmd + [str(x) for x in h.get("vllm_args") or []]


def _built(h: dict) -> str:
    built = h.get("built")
    if isinstance(built, dict):
        return built.get("path") or ""
    return built or ""


def run(project: Path, host: str, gguf: str | None = None, bridge: bool = True, quant: str | None = None) -> None:
    h = get_host(project, host)
    backend = (h.get("backend") or "llama").lower()
    if backend not in BACKENDS:
        raise SystemExit(f"host.backend must be one of {BACKENDS}, got {backend!r}")
    bp = int(h.get("bridge_port", 20011))
    srv: subprocess.Popen | None = None
    try:
        if backend == "external":
            upstream = h.get("url") or ""
            if not upstream:
                raise SystemExit(f"host {host} is backend=external but has no url — set host.url")
            if not wait_models(upstream, tries=5):
                raise SystemExit(f"upstream {upstream} not answering — start it, or fix host.url")
            print(f"* using already-running model server {upstream}", flush=True)
        else:
            if backend == "llama":
                path = gguf or _built(h) or h.get("gguf")
                if not path or not Path(path).exists():
                    raise SystemExit(f"GGUF not found: {path!r} — pass --gguf or set host.gguf / run export")
                srv = subprocess.Popen(llama_cmd(h, path))
            else:  # vllm
                target = _built(h) or h.get("hf")
                if not target:
                    raise SystemExit("vllm backend needs host.hf or an export --to hf")
                srv = subprocess.Popen(vllm_cmd(h, str(target)))
            upstream = f"http://127.0.0.1:{h['port']}/v1"
            if not (wait_health(int(h["port"])) or wait_models(upstream)):
                raise SystemExit(f"{backend} server did not become healthy")
            print(f"* model server http://127.0.0.1:{h['port']}/v1", flush=True)
        if bridge:
            b = bridge_serve(project, upstream, bp, replace_system=bool(h.get("replace_system")))
            print(f"* point clients at http://127.0.0.1:{bp}/v1", flush=True)
            b.serve_forever()
        elif srv is not None:
            srv.wait()
        else:
            print("* bridge disabled and nothing to spawn — nothing to wait for", file=sys.stderr)
    except KeyboardInterrupt:
        pass
    finally:
        if srv is not None:
            srv.terminate()
            try:
                srv.wait(timeout=10)
            except Exception:
                srv.kill()
