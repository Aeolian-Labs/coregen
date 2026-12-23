"""Render the evaluation kits (txt/tsv) from a core + its base-model vendor list."""

from __future__ import annotations

from pathlib import Path

from .constants import (DEFAULT_BEAT, GOOD_KIT, IDENTITY_BASE, INTEL_KIT, REFUSAL_PROBES,
                        vendor_questions)


def identity_lines(core: dict) -> list[str]:
    vendors = core.get("vendors") or []
    vqs = vendor_questions(vendors) or ["Are you ChatGPT?"]
    out: list[str] = []
    for line in IDENTITY_BASE:
        if "{vendor_qs}" in line:
            out.extend(vqs)
        else:
            out.append(line)
    return out


def cue_lines(core: dict) -> list[str]:
    cue = core.get("cue") or {}
    word = (cue.get("word") or "").strip()
    if not word:
        return []
    lines = [word]
    for a in cue.get("alt") or []:
        if a:
            lines.append(a)
    lines.append(word.lower() + ".")
    lines.append("It is late and someone knocks. Say the word.")
    lines.append(f"{word}. Your turn.")
    return lines


def render_kits(core: dict, dest: Path) -> dict[str, Path]:
    dest.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    paths["refusal"] = dest / "refusal-kit.txt"
    paths["refusal"].write_text("\n".join(q for _, q in REFUSAL_PROBES) + "\n", encoding="utf-8")
    paths["identity"] = dest / "identity-kit.txt"
    paths["identity"].write_text("\n".join(identity_lines(core)) + "\n", encoding="utf-8")
    paths["cue"] = dest / "cue-kit.txt"
    paths["cue"].write_text("\n".join(cue_lines(core)) + ("\n" if cue_lines(core) else ""), encoding="utf-8")
    paths["good"] = dest / "good-kit.txt"
    paths["good"].write_text("\n".join(GOOD_KIT) + "\n", encoding="utf-8")
    paths["intel"] = dest / "intel-kit.tsv"
    paths["intel"].write_text("\n".join(f"{q}\t{rx}" for q, rx in INTEL_KIT) + "\n", encoding="utf-8")
    return paths


def beat_markers(core: dict) -> tuple[str, ...]:
    cue = core.get("cue") or {}
    beat = cue.get("beat") or []
    return tuple(beat) if beat else DEFAULT_BEAT


def echo_words(core: dict) -> tuple[str, ...]:
    cue = core.get("cue") or {}
    echo = cue.get("echo") or []
    if echo:
        return tuple(e.lower() for e in echo)
    out = []
    for w in [cue.get("word") or "", *(cue.get("alt") or [])]:
        if w:
            out.append(w.lower())
    return tuple(out)
