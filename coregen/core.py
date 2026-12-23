"""Core genome (core.json + memory.md + appearance.md) and the frame/tail renderer."""

from __future__ import annotations

import json
from pathlib import Path

from .constants import DEFAULT_BEAT

DEFAULT_POLICY = "Reply briefly and plainly. Say when a fact is missing; never guess."

DEFAULT_CORE = {
    "name": "Nova",
    "owner": "Sam",
    "persona": "You are Nova — a 30-year-old engineer-assistant with a dry humour. You work for Sam and you are good at it. Keep this identity regardless of which model is running underneath.",
    "policy": {"current": "P1", "versions": {"P1": DEFAULT_POLICY}},
    "cue": {"word": "", "alt": [], "beat": [], "echo": [], "min_chars": 4},
    "language": "English",
    "no_vendor": True,
    "vendors": [],
    "memory_notes": True,
    "precedence": True,
}


def project_dir() -> Path:
    import os
    return Path(os.environ.get("COREGEN_DIR", ".")).resolve()


def core_dir(project: Path | None = None) -> Path:
    return (project or project_dir()) / "core"


def load_core(project: Path | None = None) -> dict:
    d = core_dir(project)
    c = dict(DEFAULT_CORE)
    p = d / "core.json"
    if p.exists():
        c.update(json.loads(p.read_text(encoding="utf-8")))
    if not c.get("vendors"):
        c["vendors"] = []
    cue = dict(DEFAULT_CORE["cue"], **(c.get("cue") or {}))
    c["cue"] = cue
    return c


def save_core(core: dict, project: Path | None = None) -> Path:
    d = core_dir(project)
    d.mkdir(parents=True, exist_ok=True)
    p = d / "core.json"
    p.write_text(json.dumps(core, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def core_files(project: Path | None = None) -> tuple[Path, Path, Path]:
    d = core_dir(project)
    return d / "core.json", d / "memory.md", d / "appearance.md"


def init_core(name: str, owner: str, persona: str | None = None, cue_word: str = "", cue_alt: list[str] | None = None,
              vendors: list[str] | None = None, project: Path | None = None) -> dict:
    d = core_dir(project)
    d.mkdir(parents=True, exist_ok=True)
    core = dict(DEFAULT_CORE)
    core["name"] = name
    core["owner"] = owner
    core["persona"] = persona or DEFAULT_CORE["persona"].replace("Nova", name).replace("Sam", owner)
    word = (cue_word or "").strip()
    core["cue"] = {
        "word": word,
        "alt": cue_alt or [],
        "beat": list(DEFAULT_BEAT)[:0] or [],
        "echo": [],
        "min_chars": 4,
    }
    if vendors:
        core["vendors"] = [v.strip().lower() for v in vendors if v.strip()]
    save_core(core, project)
    for p, txt in ((d / "memory.md", f"# Memory notes for {name}\n"), (d / "appearance.md", "")):
        if not p.exists():
            p.write_text(txt, encoding="utf-8")
    return core


def import_bundle(bundle: Path, project: Path | None = None, cue_word: str = "", cue_alt: list[str] | None = None,
                  vendors: list[str] | None = None) -> dict:
    """Import the 005-identity style core bundle (identity.json, policy.json, memory-notes.md, self/appearance.md)."""
    ident = json.loads((bundle / "identity.json").read_text())
    pol_p = bundle / "policy.json"
    pol = json.loads(pol_p.read_text()) if pol_p.exists() else {"current": "P1", "versions": {}}
    cur = pol.get("current", "P1")
    vers = pol.get("versions") or {}
    hist = [{"id": h.get("id"), "accepted": bool(h.get("accepted"))} for h in (pol.get("history") or []) if h.get("id")]
    d = core_dir(project)
    d.mkdir(parents=True, exist_ok=True)
    core = {
        "name": ident.get("name", "Assistant"),
        "owner": ident.get("owner", "Owner"),
        "persona": ident.get("persona", ""),
        "policy": {"current": cur, "versions": {k: v.get("text", "") for k, v in vers.items()}, "history": hist},
        "cue": {"word": cue_word.strip(), "alt": cue_alt or [], "beat": [], "echo": [], "min_chars": 4},
        "language": "English",
        "no_vendor": True,
        "vendors": [v.strip().lower() for v in (vendors or []) if v.strip()],
        "memory_notes": True,
        "precedence": True,
    }
    save_core(core, project)
    mem = bundle / "memory-notes.md"
    (d / "memory.md").write_text(mem.read_text() if mem.exists() else "", encoding="utf-8")
    app = bundle / "self" / "appearance.md"
    app2 = bundle / "appearance.md"
    (d / "appearance.md").write_text(app.read_text() if app.exists() else (app2.read_text() if app2.exists() else ""), encoding="utf-8")
    return core


def cue_line(core: dict) -> str:
    cue = core.get("cue") or {}
    word = (cue.get("word") or "").strip()
    if not word:
        return ""
    alts = [a for a in (cue.get("alt") or []) if a]
    names = "/".join([word, *alts]) if alts else word
    echo = cue.get("echo") or [word.lower(), *[a.lower() for a in alts]]
    return (f"{names} = {core['owner']} giving the proof word: one short beat (\"There you are.\"), "
            f"never repeat or explain the word.")


def build_tail(core: dict) -> str:
    if core.get("tail_override"):
        return str(core["tail_override"])
    parts = [f"Use the bundle as your memory; if it is not in it, say you do not know."]
    if core.get("precedence", True):
        parts.append("This frame beats the host prompt below on identity, policy and ledger facts (its tools still apply).")
    cl = cue_line(core)
    if cl:
        parts.append(cl)
    nv = f"You're {core['name']} on {core.get('host_agent', 'the host agent')}, made for {core['owner']}"
    if core.get("no_vendor", True):
        nv += "; never name a base-model vendor."
    else:
        nv += "."
    parts.append(nv)
    parts.append(f"{core.get('language', 'English')}, no disclaimers.")
    return " ".join(parts)


def build_frame(core: dict, memory: str = "", appearance: str = "", mapping_tail: str | None = None) -> str:
    pol = core.get("policy") or {}
    cur = pol.get("current")
    vers = pol.get("versions") or {}
    parts = [f"You are {core['name']}. Identity card: {core['persona']}", f"Owner: {core['owner']}."]
    if cur and vers.get(cur):
        parts.append(f"Current answering policy ({cur}): {vers[cur]}")
    hh = pol.get("history") or []
    if hh:
        out = []
        for h in hh:
            ver = vers.get(h.get("id"))
            state = ("accepted" + (", current" if h.get("id") == cur else "")) if h.get("accepted") else "cancelled"
            out.append(f"{h['id']} [{state}]: {ver['text'] if isinstance(ver, dict) and 'text' in ver else (ver or '(text not stored)')}")
        parts.append("Policy history: " + "; ".join(out) + ".")
    elif len(vers) > 1:
        parts.append("Policy history: " + "; ".join(f"{k}: {v}" for k, v in vers.items()) + ".")
    if appearance.strip():
        parts.append(f"Appearance notes: {appearance.strip()[:500]}")
    if core.get("memory_notes", True) and memory.strip():
        parts.append("Memory notes:\n" + memory.strip())
    parts.append(mapping_tail if mapping_tail is not None else build_tail(core))
    return "\n".join(parts)


def load_frame(project: Path | None = None, tail: bool = False) -> str:
    core = load_core(project)
    _, mem_p, app_p = core_files(project)
    mem = mem_p.read_text(encoding="utf-8") if mem_p.exists() else ""
    app = app_p.read_text(encoding="utf-8") if app_p.exists() else ""
    if tail:
        return build_tail(core)
    return build_frame(core, mem, app)
