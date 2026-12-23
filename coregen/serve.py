"""serve: llama-server (forged or base GGUF) + optional bridge, one command."""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from .bridge import serve as bridge_serve
from .hosts import get_host


def wait_health(port: int, tries: int = 60) -> bool:
    for _ in range(tries):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def llama_cmd(h: dict, gguf: str) -> list[str]:
    cmd = [h["llama"], "-m", gguf, "-c", str(h.get("ctx", 8192)), "-ngl", str(h.get("ngl", 99)),
           "--host", "127.0.0.1", "--port", str(h["port"]), "--alias", h.get("alias") or "core-model", "--jinja"]
    return cmd


def run(project: Path, host: str, gguf: str | None = None, bridge: bool = True, quant: str | None = None) -> None:
    h = get_host(project, host)
    built = h.get("built")
    built_path = built.get("path") if isinstance(built, dict) else (built or "")
    path = gguf or built_path or h.get("gguf")
    if not path or not Path(path).exists():
        raise SystemExit(f"GGUF not found: {path!r} — pass --gguf or set host.gguf / run export")
    srv = subprocess.Popen(llama_cmd(h, path))
    try:
        if not wait_health(int(h["port"])):
            raise SystemExit("llama-server did not become healthy")
        print(f"* model server http://127.0.0.1:{h['port']}/v1 ({path})", flush=True)
        if bridge:
            b = bridge_serve(project, f"http://127.0.0.1:{h['port']}/v1", int(h.get("bridge_port", 20011)))
            print(f"* point clients at http://127.0.0.1:{h.get('bridge_port', 20011)}/v1", flush=True)
            b.serve_forever()
        else:
            srv.wait()
    except KeyboardInterrupt:
        pass
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()
