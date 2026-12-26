"""bridge: OpenAI-compatible :20011 that prepends the core frame to the FIRST system message.

Thin and portable: point any client (Hermes provider, LM Studio's "custom endpoint", llama.cpp, scripts)
at `http://127.0.0.1:<bridge_port>/v1`; it forwards to the model server (`--upstream`).
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .core import load_frame, load_core


def inflate(payload: dict, frame: str, model_name: str, replace_system: bool = False) -> dict:
    msgs = list(payload.get("messages") or [])
    idx = next((i for i, m in enumerate(msgs) if m.get("role") == "system"), None)
    if idx is not None and replace_system:
        # The client already carries a persona (Hermes rp, LM Studio presets). Prepending
        # leaves two identities arguing in one context; replacing makes the core the only one.
        msgs[idx] = {"role": "system", "content": frame}
    elif idx is not None:
        msgs[idx] = {"role": "system", "content": frame + "\n\n" + str(msgs[idx].get("content", ""))}
    else:
        msgs.insert(0, {"role": "system", "content": frame})
    p = dict(payload)
    p["messages"] = msgs
    p["model"] = model_name
    p.setdefault("chat_template_kwargs", {"enable_thinking": False})
    return p


def salvage_empty(d: dict) -> dict:
    """Some hosts (gpt-oss, and anything driven by reasoning_effort rather than
    chat_template_kwargs) ignore the thinking switch: with a small max_tokens the whole answer
    is spent inside reasoning_content and content comes back empty. Never hand a client an
    empty turn when the thought is right there — substitute it and say where it came from."""
    for ch in d.get("choices") or []:
        msg = ch.get("message") or {}
        if not (msg.get("content") or "").strip() and (msg.get("reasoning_content") or "").strip():
            msg["content"] = msg["reasoning_content"].strip()
            msg["content_source"] = "reasoning_content"
    return d


def make_handler(frame: str, upstream: str, model_name: str, replace_system: bool = False):
    base = upstream.rstrip("/")

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            return

        def _send(self, code, raw: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path.rstrip("/").endswith("/models"):
                d = {"object": "list", "data": [{"id": model_name, "object": "model",
                                                 "created": int(time.time()), "owned_by": "coregen"}]}
                self._send(200, json.dumps(d).encode())
            elif self.path.rstrip("/") in ("/health", "/"):
                self._send(200, b'{"status":"ok"}')
            else:
                self._send(404, b'{"error":"not found"}')

        def do_POST(self):
            if not self.path.startswith("/v1/chat/completions"):
                self._send(404, b'{"error":"not found"}')
                return
            n = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(n) or b"{}")
            want_stream = bool(payload.get("stream"))
            body = inflate(payload, frame, model_name, replace_system)
            body["stream"] = False
            req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    raw = r.read()
                    d = json.loads(raw)
            except urllib.error.HTTPError as e:
                self._send(e.code, e.read() or b"{}")
                return
            except Exception as e:  # upstream down
                self._send(502, json.dumps({"error": str(e)}).encode())
                return
            d["model"] = model_name
            salvage_empty(d)
            if not want_stream:
                self._send(200, json.dumps(d).encode())
                return
            ch = d["choices"][0]
            chunk = {"id": d.get("id", "cc"), "object": "chat.completion.chunk", "created": d.get("created", int(time.time())),
                     "model": model_name, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ch["message"].get("content", "")},
                                                        "finish_reason": ch.get("finish_reason")}]}
            sse = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
            self._send(200, sse, "text/event-stream")

    return H


def serve(project: Path, upstream: str, port: int, model_name: str = "core",
          replace_system: bool = False) -> ThreadingHTTPServer:
    frame = load_frame(project)
    core = load_core(project)
    model_name = model_name or f"{core['name'].lower()}-core"
    srv = ThreadingHTTPServer(("127.0.0.1", int(port)),
                              make_handler(frame, upstream, model_name, replace_system))
    print(f"coregen bridge http://127.0.0.1:{port}/v1 -> {upstream} (model {model_name}, frame {len(frame)} chars)", flush=True)
    return srv


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="coregen bridge")
    ap.add_argument("--upstream", default="http://127.0.0.1:1234/v1")
    ap.add_argument("--port", type=int, default=20011)
    ap.add_argument("--model", default="")
    ap.add_argument("--replace-system", action="store_true",
                    help="drop the client's own system prompt instead of prepending the frame to it")
    ap.add_argument("--dir", default=".")
    a = ap.parse_args(argv)
    srv = serve(Path(a.dir).resolve(), a.upstream, a.port, a.model, a.replace_system)
    srv.serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
