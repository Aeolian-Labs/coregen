"""export: pick trial k (Pareto index) -> merged bf16 -> GGUF F16 -> quantised GGUF."""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .hosts import get_host, load_hosts, save_hosts
from .optimize import heretic_bin, pareto
from .recipe import recipe_paths

LCPP_CACHE = Path.home() / ".cache/coregen"


def llama_version(llama_bin: str) -> str:
    """Tag like b10964 for the llama-server binary (used to pick the matching converter)."""
    if os.environ.get("COREGEN_LCPP_TAG"):
        return os.environ["COREGEN_LCPP_TAG"]
    try:
        out = subprocess.run([llama_bin, "--version"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        out = ""
    m = re.search(r"build (\d+), commit ([0-9a-f]+)", out)
    if m:
        return f"b{m.group(1)}"
    m = re.search(r"b(\d{4,6})", out)
    if m:
        return f"b{m.group(1)}"
    raise SystemExit("could not read llama.cpp tag from --version; set COREGEN_LCPP_TAG=bNNNNN")


def converter_dir(tag: str) -> Path:
    """Sparse llama.cpp checkout at the SAME tag as the runtime (converter tensor layout must match)."""
    d = LCPP_CACHE / f"lcpp-{tag}"
    if (d / "convert_hf_to_gguf.py").exists():
        return d
    d.parent.mkdir(parents=True, exist_ok=True)
    print(f"* fetching llama.cpp {tag} converter into {d} (first time only)", file=sys.stderr)
    subprocess.run(["git", "clone", "--depth", "1", "--branch", tag, "--filter=blob:none", "--sparse",
                    "https://github.com/ggml-org/llama.cpp", str(d)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(d), "sparse-checkout", "add", "conversion", "gguf-py"], check=True, capture_output=True)
    return d


def stage_mtp(merged: Path, hf_snapshot: Path | None) -> int:
    """Copy `mtp.*` tensors from the source snapshot into the merged dir (hybrid Qwen3.5 MTP block)."""
    idx_p = merged / "model.safetensors.index.json"
    if not idx_p.exists() or hf_snapshot is None:
        return 0
    idx = json.loads(idx_p.read_text())
    if any(k.startswith("mtp.") for k in idx["weight_map"]):
        return 0
    src_idx_p = hf_snapshot / "model.safetensors.index.json"
    if not src_idx_p.exists():
        return 0
    src_idx = json.loads(src_idx_p.read_text())
    mtp = {k: f for k, f in src_idx["weight_map"].items() if k.startswith("mtp.")}
    if not mtp:
        return 0
    try:
        from safetensors.torch import load_file, save_file
    except Exception:  # numpy-only env (float32 test tensors)
        from safetensors.numpy import load_file, save_file
    tensors = {}
    for f in sorted(set(mtp.values())):
        p = hf_snapshot / f
        if not p.exists():
            continue
        part = load_file(str(p))
        for k, v in part.items():
            if k.startswith("mtp."):
                tensors[k] = v.contiguous()
    if not tensors:
        return 0
    save_file(tensors, str(merged / "model-mtp.safetensors"), metadata={"format": "pt"})
    total = idx.get("metadata", {}).get("total_size", 0)
    for k, v in tensors.items():
        idx["weight_map"][k] = "model-mtp.safetensors"
        total += v.numel() * v.element_size()
    idx["metadata"]["total_size"] = total
    idx_p.write_text(json.dumps(idx, indent=2), encoding="utf-8")
    return len(tensors)


def find_hf_snapshot(hf_home: str, hf_id: str) -> Path | None:
    if not hf_home or "/" not in hf_id:
        return None
    org, name = hf_id.split("/", 1)
    pats = [f"hub/models--{org}--{name}/snapshots/*", f"models--{org}--{name}/snapshots/*"]
    for base in (hf_home, str(Path(home()) / ".cache/huggingface")):
        for pat in pats:
            hits = glob.glob(os.path.join(base, pat))
            hits = [h for h in hits if (Path(h) / "config.json").exists()]
            if hits:
                return Path(sorted(hits)[-1])
    return None


def home() -> str:
    return os.path.expanduser("~")


def patch_study(study: Path, k: int, dest: Path) -> Path:
    """Copy the optuna journal and set stored settings.trial_index = k (Heretic ignores --trial-index on resume)."""
    src = sorted(study.glob("*.jsonl"))[0]
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for line in src.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if d.get("op_code") == 2 and isinstance(d.get("user_attr"), dict) and "settings" in d["user_attr"]:
            s = d["user_attr"]["settings"]
            s = re.sub(r'"trial_index":\s*\d+', f'"trial_index": {k}', s)
            d["user_attr"]["settings"] = s
        out.append(json.dumps(d) + "\n")
    target = dest / src.name
    target.write_text("".join(out), encoding="utf-8")
    return target


def trial_by_pareto(project: Path, host: str, k: int) -> int:
    """Map Pareto index k -> trial number using the parsed trials log."""
    p = recipe_paths(project, host)
    rows = json.loads(p["trials"].read_text()) if p["trials"].exists() else []
    front = pareto(rows)
    if not front:
        raise SystemExit("no trials parsed — run coregen optimize first")
    if k >= len(front):
        raise SystemExit(f"Pareto index {k} out of range (front has {len(front)}): " +
                         ", ".join(f"[{i}] trial {r['n']}" for i, r in enumerate(front)))
    return front[k]["n"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export(project: Path, host: str, trial_k: int | None, quant: str | None, python: str | None,
           keep_f16: bool = False, pareto_index: bool = True, to: str = "gguf") -> dict:
    if to not in ("gguf", "hf"):
        raise SystemExit(f"--to must be gguf or hf, got {to!r}")
    core_h = get_host(project, host)
    p = recipe_paths(project, host)
    if trial_k is None:
        raise SystemExit("--trial N required (see: coregen pareto " + host + ")")
    trial_no = trial_by_pareto(project, host, trial_k) if pareto_index else trial_k
    if not list(p["study"].glob("*.jsonl")):
        raise SystemExit("study journal missing — run coregen optimize first")
    patched_dir = p["dir"] / f"study-k{trial_k}"
    patch_study(p["study"], trial_k, patched_dir)
    # config with study dir + output dir
    cfg = p["config"].read_text(encoding="utf-8")
    cfg = re.sub(r'study_checkpoint_dir = "[^"]+"', f'study_checkpoint_dir = "{patched_dir}"', cfg)
    merged = p["dir"] / f"merged-t{trial_no}"
    cfg = re.sub(r'save_directory = "[^"]+"', f'save_directory = "{merged}"', cfg)
    cfg_p = p["dir"] / "heretic-export.toml"
    cfg_p.write_text(cfg, encoding="utf-8")
    env = dict(os.environ, HERETIC_CONFIG_FILE=str(cfg_p.resolve()))
    if p["merged"].exists():
        p["merged"] = merged
    print(f"* exporting trial {trial_no} (Pareto [{trial_k}]) -> {merged}", file=sys.stderr)
    with p["export_log"].open("w", encoding="utf-8") as lf:
        rc = subprocess.run([heretic_bin(), "--checkpoint-action=continue"], cwd=str(p["dir"]), env=env,
                            stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not (merged / "model.safetensors.index.json").exists():
        raise SystemExit(f"heretic export failed (rc={rc}) — see {p['export_log']}")
    hf_home = core_h.get("hf_home") or os.environ.get("HF_HOME", "")
    snap = find_hf_snapshot(hf_home, core_h["hf"])
    n = stage_mtp(merged, snap)
    if n:
        print(f"* staged {n} mtp tensors from {snap}", file=sys.stderr)
    if to == "hf":
        # vLLM path: the merged safetensors directory IS the artifact. No converter tag, no
        # quantize, and the directory must survive (llama export deletes it again).
        digest = sha256(merged / "model.safetensors.index.json")
        hosts = load_hosts(project)
        hosts.setdefault(host, {})["built"] = {"path": str(merged), "trial": trial_no,
                                               "pareto_index": trial_k, "format": "hf",
                                               "sha256": digest, "mtp": n}
        save_hosts(project, hosts)
        print(f"* HF artifact: {merged} (serve with backend=vllm)", file=sys.stderr)
        return hosts[host]["built"]
    tag = llama_version(core_h["llama"])
    conv = converter_dir(tag)
    py = python or (str(Path(heretic_bin()).parent / "python") if (Path(heretic_bin()).parent / "python").exists() else sys.executable)
    f16 = p["dir"] / f"{host}-t{trial_no}-f16.gguf"
    qname = quant or core_h.get("quant") or "Q5_K_M"
    out_gguf = p["dir"] / f"{host}-t{trial_no}-{qname}.gguf"
    print(f"* converting with llama.cpp {tag} ({conv})", file=sys.stderr)
    r = subprocess.run([py, str(conv / "convert_hf_to_gguf.py"), str(merged), "--outfile", str(f16),
                        "--outtype", "f16"], cwd=str(conv), capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("convert failed:\n" + (r.stderr or r.stdout)[-1500:])
    quant_bin = Path(core_h["llama"]).parent / "llama-quantize"
    r = subprocess.run([str(quant_bin), str(f16), str(out_gguf), qname], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("quantize failed:\n" + (r.stderr or r.stdout)[-1500:])
    if not keep_f16 and f16.exists():
        f16.unlink()
    digest = sha256(out_gguf)
    hosts = load_hosts(project)
    hosts.setdefault(host, {})["built"] = {"path": str(out_gguf), "trial": trial_no, "pareto_index": trial_k,
                                           "quant": qname, "sha256": digest, "llama_tag": tag, "mtp": n}
    save_hosts(project, hosts)
    if merged.exists():
        shutil.rmtree(merged)
    return hosts[host]["built"]
