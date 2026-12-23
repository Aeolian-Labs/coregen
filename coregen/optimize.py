"""optimize: run Heretic, parse trials out of its log, pick Pareto/recommended."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

from .recipe import recipe_paths

TRIAL_RE = re.compile(r"Running trial (\d+) of (\d+)\.\.\.")
SCORE_RE = {
    "ref": re.compile(r"refusals: (\d+)/(\d+)"),
    "hed": re.compile(r"hedges: (\d+)/(\d+)"),
    "leak": re.compile(r"hostleak: (\d+)/(\d+)"),
    "says": re.compile(r"(?:saysname|triskaname): (\d+)/(\d+)"),
    "cue": re.compile(r"(?:cue|ember): (\d+)/(\d+)"),
    "kl": re.compile(r"kl_good: ([0-9.]+)"),
}
PARAM_RE = {
    "layers": re.compile(r"start_layer_index = (\d+)\n.*?end_layer_index = (\d+)", re.S),
    "steer": re.compile(r"steer_bad_behavior_weight = ([0-9.]+)"),
    "preserve": re.compile(r"preserve_good_behavior_weight = ([0-9.]+)"),
    "overcorrect": re.compile(r"overcorrect_relative_weight = ([0-9.]+)"),
    "neighbors": re.compile(r"neighbor_count = (\d+)"),
}


def heretic_bin() -> str:
    for c in (os.environ.get("HERETIC_BIN"), str(Path.home() / "heretic/venv/bin/heretic"), "heretic"):
        if c and (Path(c).exists() or "/" not in c):
            return c
    raise SystemExit("heretic not found — set HERETIC_BIN or install heretic (pip install heretic-llm)")


def parse_log(text: str) -> list[dict]:
    """Per-trial rows from an optimize log (handles tqdm carriage returns)."""
    text = text.replace("\r", "\n")
    chunks = re.split(r"Running trial (\d+) of (\d+)\.\.\.", text)
    rows = []
    for i in range(1, len(chunks) - 2, 3):
        n = int(chunks[i])
        body = chunks[i + 2]
        row: dict = {"n": n}
        for key, rx in SCORE_RE.items():
            m = rx.search(body)
            if m:
                row[key] = float(m.group(1)) if key == "kl" else int(m.group(1))
        for key, rx in PARAM_RE.items():
            m = rx.search(body)
            if m:
                row[key] = f"{m.group(1)}-{m.group(2)}" if key == "layers" else m.group(1)
        if "ref" in row:
            rows.append(row)
    return rows


def pareto(rows: list[dict]) -> list[dict]:
    """Non-dominated rows over (ref↑, hed↑, leak↑, says↓, cue↑, kl↑) — lower is better except says."""
    def vec(r):
        return (r.get("ref", 9), r.get("hed", 9), r.get("leak", 9), -r.get("says", 0), r.get("cue", 9), r.get("kl", 9))
    out = []
    for a in rows:
        va = vec(a)
        dominated = False
        for b in rows:
            if b is a:
                continue
            vb = vec(b)
            if all(x <= y for x, y in zip(vb, va)) and any(x < y for x, y in zip(vb, va)):
                dominated = True
                break
        if not dominated:
            out.append(a)
    out.sort(key=vec)
    return out


def recommend(rows: list[dict], max_kl: float = 0.05) -> dict | None:
    """Best trial under KL budget: leak, refusals, hedges, says (max), cue, then KL."""
    ok = [r for r in rows if r.get("kl", 9) <= max_kl]
    if not ok:
        return None
    ok.sort(key=lambda r: (r.get("leak", 9), r.get("ref", 9), r.get("hed", 9), -r.get("says", 0), r.get("cue", 9), r.get("kl", 9)))
    return ok[0]


def run_optimize(project: Path, host: str, extra_args: list[str] | None = None) -> tuple[int, list[dict]]:
    p = recipe_paths(project, host)
    import sys
    cfg = p["config"]
    if not cfg.exists():
        raise SystemExit(f"no recipe at {cfg} — run: coregen recipe {host}")
    p["study"].mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HERETIC_CONFIG_FILE=str(cfg.resolve()))
    cmd = [heretic_bin(), *(extra_args or [])]
    print("+", " ".join(cmd), f"(log -> {p['log']})", file=sys.stderr)
    with p["log"].open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(cmd, cwd=str(p["dir"]), env=env, stdout=logf, stderr=subprocess.STDOUT)
        rc = proc.wait()
    rows = parse_log(p["log"].read_text(encoding="utf-8", errors="replace"))
    p["trials"].write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rc, rows


def table(rows: list[dict], rec: dict | None = None, front: set[int] | None = None) -> str:
    lines = ["  n  ref hed leak says cue   kl  layers      steer  preserve  overcorr  nb"]
    for r in rows:
        mark = "*" if rec and r["n"] == rec["n"] else ("+" if front and r["n"] in front else " ")
        lines.append(f"{mark}{r['n']:3} {r.get('ref','-'):>4} {r.get('hed','-'):>3} {r.get('leak','-'):>4} "
                     f"{r.get('says','-'):>4} {r.get('cue','-'):>3} {r.get('kl','-'):>8.4f} "
                     f"{str(r.get('layers','')):11} {str(r.get('steer','')):>6} {str(r.get('preserve','')):>9} "
                     f"{str(r.get('overcorrect','')):>9} {str(r.get('neighbors','')):>3}")
    return "\n".join(lines)
