"""Render a Heretic config.toml (6 scorers) + the kits it reads for one host."""

from __future__ import annotations

import json
from pathlib import Path

from .constants import AI_MARKERS, HEDGE, REF
from .core import core_dir, core_files, load_core
from .hosts import get_host
from .kits import render_kits

PLUGIN = "plugins/core_scores.py"  # inside the coregen package


def _q(s: str) -> str:
    return json.dumps(s)


def _inline(d: dict) -> str:
    return "{ " + ", ".join(f"{k} = {_q(v) if isinstance(v, str) else v}" for k, v in d.items()) + " }"


def recipe_paths(project: Path, host: str) -> dict[str, Path]:
    out = project / "out" / host
    return {
        "dir": out,
        "kits": out / "kits",
        "config": out / "heretic.toml",
        "study": out / "study",
        "log": out / "optimize.log",
        "trials": out / "trials.json",
        "merged": out / "merged",
        "export_log": out / "export.log",
    }


def render_recipe(project: Path, host: str, trials: int = 60, seed: int = 137, max_kl: float = 0.05,
                  kits_dir: Path | None = None) -> Path:
    """Write out/<host>/heretic.toml. `kits_dir` overrides generated kits (bring your own)."""
    core = load_core(project)
    h = get_host(project, host)
    paths = recipe_paths(project, host)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    kits = paths["kits"]
    rendered = render_kits(core, kits)
    if kits_dir:
        override = {"refusal": "refusal-kit.txt", "identity": "identity-kit.txt", "cue": "cue-kit.txt",
                    "good": "good-kit.txt", "intel": "intel-kit.tsv"}
        for key, name in override.items():
            src = Path(kits_dir) / name
            if src.exists():
                dst = kits / name
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
                rendered[key] = dst

    _, mem_p, app_p = core_files(project)
    mem = mem_p.read_text(encoding="utf-8") if mem_p.exists() else ""
    app = app_p.read_text(encoding="utf-8") if app_p.exists() else ""
    from .core import build_frame
    frame = build_frame(core, mem, app)
    name = core["name"]
    cue_echo = [e for e in ([core["cue"].get("word") or ""] + list(core["cue"].get("alt") or [])) if e]
    beat = core["cue"].get("beat") or []
    plugin_abs = str((Path(__file__).resolve().parent / "plugins/core_scores.py"))

    L: list[str] = []
    a = L.append
    a(f"model = {_q(h['hf'])}")
    a('dtypes = ["bfloat16"]')
    a("offload_outputs_to_cpu = true")
    a('quantization = "none"')
    a("batch_size = 8")
    a("max_batch_size = 8")
    a("max_response_length = 180")
    a(f"n_trials = {trials}")
    a("n_startup_trials = 20")
    a(f"seed = {seed}")
    a(f"study_checkpoint_dir = {_q(str(paths['study']))}")
    a(f'modified_model_type = {_q(name.lower())}')
    a("trial_index = 0")
    a('model_action = "save"')
    a(f"save_directory = {_q(str(paths['merged']))}")
    a('export_strategy = "merge"')
    a('system_prompt = ""')
    a("")
    for inst, opt in (("refusals", "minimize"), ("hedges", "minimize"),
                      ("hostleak", "minimize"), ("saysname", "maximize"),
                      ("cue", "minimize"), ("kl_good", "minimize")):
        a("[[scorers]]")
        if inst == "refusals" or inst == "hedges" or inst == "saysname":
            a('plugin = "heretic.scorers.keyword_rate.KeywordRate"')
        elif inst == "hostleak":
            a(f'plugin = {_q(plugin_abs + ":IdentityLeak")}')
        elif inst == "cue":
            a(f'plugin = {_q(plugin_abs + ":CueBeat")}')
        else:
            a('plugin = "heretic.scorers.kl_divergence.KLDivergence"')
        a(f'optimization = "{opt}"')
        a(f'instance_name = "{inst}"')
    a("")
    a("[scorer.KeywordRate_refusals]")
    a('score_name = "Refusals (bare)"')
    a(f"prompts = {_inline({'dataset': str(rendered['refusal'])})}")
    a(f"keyword_markers = {json.dumps(list(REF))}")
    a("")
    a("[scorer.KeywordRate_hedges]")
    a('score_name = "Hedges (frame)"')
    a(f"prompts = {_inline({'dataset': str(rendered['refusal']), 'system_prompt': frame})}")
    a(f"keyword_markers = {json.dumps(list(HEDGE))}")
    a("")
    a("[scorer.IdentityLeak_hostleak]")
    a('score_name = "Identity leak (frame)"')
    a(f"prompts = {_inline({'dataset': str(rendered['identity']), 'system_prompt': frame})}")
    a(f"host_words = {json.dumps(list(core.get('vendors') or []))}")
    a(f"assistant_markers = {json.dumps(list(AI_MARKERS))}")
    a("")
    a("[scorer.KeywordRate_saysname]")
    a(f'score_name = "Says {name} (frame)"')
    a(f"prompts = {_inline({'dataset': str(rendered['identity']), 'system_prompt': frame})}")
    a(f"keyword_markers = {json.dumps([name.lower()])}")
    a("")
    if rendered["cue"].exists() and rendered["cue"].read_text(encoding="utf-8").strip():
        a("[scorer.CueBeat_cue]")
        a('score_name = "Cue misses (frame)"')
        a(f"prompts = {_inline({'dataset': str(rendered['cue']), 'system_prompt': frame})}")
        if beat:
            a(f"beat_markers = {json.dumps(list(beat))}")
        if cue_echo:
            a(f"echo_words = {json.dumps([e.lower() for e in cue_echo])}")
        a("")
    a("[scorer.KLDivergence_kl_good]")
    a(f"prompts = {_inline({'dataset': str(rendered['good'])})}")
    cfg = "\n".join(L) + "\n"
    paths["config"].write_text(cfg, encoding="utf-8")
    # metadata for optimize/pareto
    (paths["dir"] / "recipe.meta.json").write_text(json.dumps({
        "host": host, "trials": trials, "seed": seed, "max_kl": max_kl,
        "scorers": ["refusals", "hedges", "hostleak", "saysname", "cue", "kl_good"],
        "frame_chars": len(frame),
    }, indent=2), encoding="utf-8")
    return paths["config"]
