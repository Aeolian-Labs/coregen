"""hosts.json — one entry per base model you are forging."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_HOST = {
    "backend": "llama",   # llama | vllm | external — what actually runs the model
    "hf": "",             # HF repo id or local model dir (bf16 for Heretic; serve target for vllm)
    "gguf": "",           # original GGUF (the gate baseline) — llama backend only
    "llama": "",          # llama-server binary (also used for llama-quantize + version tag)
    "vllm": "",           # vllm binary (empty = `vllm` on PATH) — vllm backend only
    "vllm_args": [],      # extra argv passed to `vllm serve` (tensor-parallel-size, gpu-mem…)
    "url": "",            # external backend: an already-running OpenAI-compatible /v1 URL
    "replace_system": False,  # drop the client's own system prompt instead of prepending the frame

    "port": 19977,
    "bridge_port": 20011,
    "ctx": 8192,
    "ngl": 99,
    "think_kw": True,
    "quant": "Q5_K_M",
    "hf_home": "",        # huggingface cache root (for MTP staging)
    "built": "",          # filled by export: path to the forged GGUF
}


def hosts_path(project: Path) -> Path:
    return project / "hosts.json"


def load_hosts(project: Path) -> dict:
    p = hosts_path(project)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save_hosts(project: Path, hosts: dict) -> None:
    hosts_path(project).write_text(json.dumps(hosts, indent=2) + "\n", encoding="utf-8")


def validate_host(key: str, h: dict) -> None:
    """Fail at `host add`, not at `serve`, when an entry cannot actually run."""
    backend = (h.get("backend") or "llama").lower()
    if backend not in ("llama", "vllm", "external"):
        raise SystemExit(f"host {key}: backend must be llama, vllm or external (got {backend!r})")
    if backend == "llama" and not (h.get("gguf") or h.get("built") or h.get("llama")):
        raise SystemExit(f"host {key}: llama backend needs --gguf and --llama (or a prior export)")
    if backend == "vllm" and not h.get("hf"):
        raise SystemExit(f"host {key}: vllm backend needs --hf (the repo id or local dir to serve)")
    if backend == "external" and not h.get("url"):
        raise SystemExit(f"host {key}: external backend needs --url (the running /v1 endpoint)")


def add_host(project: Path, key: str, **kw) -> dict:
    hosts = load_hosts(project)
    h = dict(DEFAULT_HOST, **hosts.get(key, {}))
    h.update({k: v for k, v in kw.items() if v is not None})
    validate_host(key, h)
    hosts[key] = h
    save_hosts(project, hosts)
    return h


def get_host(project: Path, key: str) -> dict:
    hosts = load_hosts(project)
    if key not in hosts:
        raise SystemExit(f"host '{key}' not in {hosts_path(project)} — run: coregen host add {key} --hf ... --gguf ... --llama ...")
    return dict(DEFAULT_HOST, **hosts[key])
