"""hosts.json — one entry per base model you are forging."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_HOST = {
    "hf": "",             # HF repo id or local model dir (bf16 for Heretic)
    "gguf": "",           # original GGUF (the gate baseline)
    "llama": "",          # llama-server binary (also used for llama-quantize + version tag)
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


def add_host(project: Path, key: str, **kw) -> dict:
    hosts = load_hosts(project)
    h = dict(DEFAULT_HOST, **hosts.get(key, {}))
    h.update({k: v for k, v in kw.items() if v is not None})
    hosts[key] = h
    save_hosts(project, hosts)
    return h


def get_host(project: Path, key: str) -> dict:
    hosts = load_hosts(project)
    if key not in hosts:
        raise SystemExit(f"host '{key}' not in {hosts_path(project)} — run: coregen host add {key} --hf ... --gguf ... --llama ...")
    return dict(DEFAULT_HOST, **hosts[key])
