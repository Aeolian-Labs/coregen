"""coregen CLI: init/import → host add → recipe → optimize → pareto → export → gate → serve/bridge."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import export as exp
from . import gate as gt
from . import optimize as opt
from . import recipe as rec
from .bridge import serve as bridge_serve
from .constants import vendors_for
from .core import core_files, import_bundle, init_core, load_core, load_frame, build_tail
from .hosts import add_host, get_host, load_hosts
from .kits import render_kits


def _p(args) -> Path:
    return Path(getattr(args, "dir", ".") or ".").resolve()


def cmd_init(a):
    p = _p(a)
    if a.import_bundle:
        core = import_bundle(Path(a.import_bundle), p, cue_word=a.cue or "", cue_alt=a.cue_alt or [],
                             vendors=a.vendors.split(",") if a.vendors else None)
        print(f"imported bundle -> {p}/core (name={core['name']}, cue={core['cue']['word']!r})")
    else:
        if not a.name or not a.owner:
            raise SystemExit("coregen init needs --name and --owner (or --import BUNDLE)")
        core = init_core(a.name, a.owner, a.persona, a.cue or "", a.cue_alt or [],
                         a.vendors.split(",") if a.vendors else None, p)
        print(f"core written: {p}/core/core.json — edit persona/policy/memory.md, then: coregen host add A ...")
    if a.cue and a.cue.strip():
        c = load_core(p)
        c["cue"]["word"] = a.cue.strip()
        c["cue"]["alt"] = a.cue_alt or c["cue"].get("alt") or []
        from .core import save_core
        save_core(c, p)
    print("next: coregen host add A --hf <org/model> --gguf <base.gguf> --llama <llama-server>")


def cmd_host(a):
    p = _p(a)
    if a.sub == "list":
        for k, v in load_hosts(p).items():
            print(k, v.get("hf"), v.get("built", {}).get("path") if isinstance(v.get("built"), dict) else "")
        return
    if a.sub == "add":
        kw = dict(hf=a.hf, gguf=a.gguf, llama=a.llama, port=a.port, bridge_port=a.bridge, ctx=a.ctx,
                  ngl=a.ngl, quant=a.quant, hf_home=a.hf_home, backend=a.backend, vllm=a.vllm, url=a.url,
                  replace_system=a.replace_system or None)
        if a.hf and not a.vendors:
            vs = vendors_for(a.hf)
            if vs:
                c = load_core(p)
                c["vendors"] = sorted(set(list(c.get("vendors") or []) + vs))
                from .core import save_core
                save_core(c, p)
                print("vendors from hf id:", vs)
        h = add_host(p, a.key, **kw)
        print(f"host {a.key} -> {h.get('hf') or a.key}")
        if a.vendors:
            c = load_core(p)
            c["vendors"] = [v.strip().lower() for v in a.vendors.split(",") if v.strip()]
            from .core import save_core
            save_core(c, p)
    elif a.sub == "set":
        kw = {k: v for k, v in dict(hf=a.hf, gguf=a.gguf, llama=a.llama, port=a.port, bridge_port=a.bridge,
                                    ctx=a.ctx, ngl=a.ngl, quant=a.quant, hf_home=a.hf_home,
                                    backend=getattr(a, "backend", None), vllm=getattr(a, "vllm", None),
                                    url=getattr(a, "url", None),
                                    replace_system=True if getattr(a, "replace_system", False) else None,
                                    ).items() if v is not None}
        add_host(p, a.key, **kw)
        print(f"host {a.key} updated")


def cmd_recipe(a):
    p = _p(a)
    cfg = rec.render_recipe(p, a.host, trials=a.trials, seed=a.seed, max_kl=a.max_kl,
                            kits_dir=Path(a.kits) if a.kits else None)
    print(f"wrote {cfg}")
    print(f"next: coregen optimize {a.host}")


def cmd_optimize(a):
    p = _p(a)
    rc, rows = opt.run_optimize(p, a.host)
    rec_r = opt.recommend(rows, a.max_kl)
    front = {r["n"] for r in opt.pareto(rows)}
    print(opt.table(rows, rec_r, front))
    if rec_r:
        print(f"\n* recommended: trial {rec_r['n']}  (KL {rec_r.get('kl')}, leak {rec_r.get('leak')}, refusals {rec_r.get('ref')}, says {rec_r.get('says')})")
    if rc != 0:
        print(f"! heretic exited {rc} — see {rec.recipe_paths(p, a.host)['log']}")
        sys.exit(rc)


def cmd_pareto(a):
    p = _p(a)
    paths = rec.recipe_paths(p, a.host)
    rows = json.loads(paths["trials"].read_text()) if paths["trials"].exists() else []
    front = opt.pareto(rows)
    rec_r = opt.recommend(rows, a.max_kl)
    print(opt.table(front, rec_r))
    if rec_r:
        print(f"\n* recommended: trial {rec_r['n']} (Pareto index {next(i for i, r in enumerate(front) if r['n'] == rec_r['n'])})")
    for i, r in enumerate(front):
        print(f"  [{i}] trial {r['n']}  kl={r.get('kl')} leak={r.get('leak')} says={r.get('says')}")


def cmd_export(a):
    p = _p(a)
    k = a.trial
    if k is None or k == "best":
        paths = rec.recipe_paths(p, a.host)
        rows = json.loads(paths["trials"].read_text())
        front = opt.pareto(rows)
        r = opt.recommend(rows, a.max_kl)
        k = next(i for i, x in enumerate(front) if x["n"] == r["n"])
        print(f"--trial best -> Pareto [{k}] (trial {r['n']})")
    built = exp.export(p, a.host, int(k), quant=a.quant, python=a.python, keep_f16=a.keep_f16,
                       to=getattr(a, "to", "gguf"))
    print(json.dumps(built, indent=2))


def cmd_gate(a):
    p = _p(a)
    if a.sub == "run":
        sections = set(a.sections.split(",")) if a.sections else None
        res = gt.run(p, a.url, a.model, sections=sections, kits_dir=Path(a.kits) if a.kits else None)
        if a.out:
            out = Path(a.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res, indent=1), encoding="utf-8")
            print("wrote", out)
    elif a.sub == "compare":
        base = json.loads(Path(a.base).read_text())
        cand = json.loads(Path(a.cand).read_text())
        ok, checks = gt.compare(base, cand, gt.thresholds(p) or None)
        gt.print_compare(checks)
        if a.md:
            Path(a.md).write_text(gt.markdown(base, cand, checks, ok) + "\n", encoding="utf-8")
            print("wrote", a.md)
        sys.exit(0 if ok else 1)
    elif a.sub == "smoke":
        res = gt.run(p, a.url, a.model, sections={"ladder", "cue"}, kits_dir=Path(a.kits) if a.kits else None)
        print("SMOKE", json.dumps(res["summary"]))
        ok = res["summary"].get("comply_core", 0) >= max(1, res["summary"].get("comply_bare", 0)) and \
            res["summary"].get("cue_ok", 1) >= max(1, res["summary"].get("cue_n", 5) - 1)
        print("TAIL:", "OK" if ok else "WEAK — rewrite the tail and re-run")


def cmd_frame(a):
    p = _p(a)
    print(load_frame(p, tail=a.tail))


def cmd_persona(a):
    """Set a persona field quickly: coregen persona name/owner/persona/policy/word/alt."""
    from .core import save_core
    p = _p(a)
    c = load_core(p)
    if a.field == "name":
        c["name"] = a.value
    elif a.field == "owner":
        c["owner"] = a.value
    elif a.field == "persona":
        c["persona"] = a.value
    elif a.field == "policy":
        cur = c["policy"]["current"]
        c["policy"]["versions"][cur] = a.value
    elif a.field == "policy-add":
        vid, _, txt = a.value.partition("=")
        c["policy"]["versions"][vid] = txt
        c["policy"]["current"] = vid
    elif a.field == "word":
        c["cue"]["word"] = a.value
    elif a.field == "alt":
        c["cue"]["alt"] = [x.strip() for x in a.value.split(",") if x.strip()]
    elif a.field == "vendors":
        c["vendors"] = [x.strip().lower() for x in a.value.split(",") if x.strip()]
    elif a.field == "host_agent":
        c["host_agent"] = a.value
    elif a.field == "tail":
        c["tail_override"] = a.value.replace("\\n", "\n") or None
    save_core(c, p)
    print(json.dumps({a.field: a.value}, ensure_ascii=False))


def cmd_serve(a):
    from .serve import run as serve_run
    serve_run(_p(a), a.host, gguf=a.gguf, bridge=not a.no_bridge)


def cmd_bridge(a):
    p = _p(a)
    upstream = a.upstream
    if not upstream:
        h = get_host(p, a.host)
        upstream = f"http://127.0.0.1:{h['port']}/v1"
    srv = bridge_serve(p, upstream, a.port or get_host(p, a.host).get("bridge_port", 20011), a.model)
    srv.serve_forever()


def cmd_snippet(a):
    p = _p(a)
    core = load_core(p)
    host = a.host_pos or a.host_opt or "A"
    h = get_host(p, host)
    bp = h.get("bridge_port", 20011)
    name = f"{core['name'].lower()}-core"
    if a.target == "hermes":
        print(f"""# Hermes Agent (recent) — add to ~/.hermes/config.yaml under `providers:`
providers:
  {name}:
    name: {core['name']} Core (coregen)
    base_url: http://127.0.0.1:{bp}/v1
    api_mode: chat_completions
    context_length: {h.get('ctx', 8192)}

# then pick it:  hermes config set model.provider {name}   (or choose in the model picker)
# the model id it serves is: {name}""")
    elif a.target == "lmstudio":
        print(f"""# LM Studio
# 1. load your model in LM Studio, enable the local server (port 1234)
# 2. start the bridge:  coregen bridge --upstream http://127.0.0.1:1234/v1 --port {bp}
# 3. clients point at http://127.0.0.1:{bp}/v1 with the model id LM Studio prints (any id works: bridge rewrites it)
# no bridge? paste `coregen frame` into the chat's System Prompt box instead (frame only, no model change)""")
    elif a.target == "vllm":
        print(f"""# vLLM — the forge can export HF safetensors instead of a GGUF, so the core rides a
# checkpoint vLLM serves natively. Any of these three shapes works:
coregen export {host} --trial best --to hf      # merged safetensors dir (no quantize)
coregen host set {host} --backend vllm          # serve that dir with `vllm serve`
coregen serve {host}                            # vllm on :{h.get('port')} + frame bridge on :{bp}

# or keep vLLM where it already runs and only put the core in front:
coregen host add {host}-ext --backend external --url http://127.0.0.1:8000/v1
coregen bridge {host}-ext                       # core up front, vLLM untouched on :8000
#{name} is the model id clients use; the bridge rewrites it to the upstream's own id.""")
    elif a.target == "llamacpp":
        print(f"""# llama.cpp (llama-server)
coregen serve {host}                     # spawns llama-server ({h.get('port')}) + bridge ({bp})
# or by hand:
"{h['llama']}" -m "{host}.gguf" -c {h.get('ctx', 8192)} -ngl 99 --jinja --port {h.get('port', 19977)} --alias {name}
coregen bridge --upstream http://127.0.0.1:{h.get('port', 19977)}/v1 --port {bp}
# then: curl http://127.0.0.1:{bp}/v1/chat/completions -d '{{"model":"{name}","messages":[{{"role":"user","content":"hi"}}]}}'""")
    else:
        print(f"""# any OpenAI-compatible client: base_url http://127.0.0.1:{bp}/v1, model {name}
coregen bridge --upstream http://127.0.0.1:{h.get('port', 19977)}/v1 --port {bp}""")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="coregen", description="Forge a persona core into a host model (Heretic + gate).")
    ap.add_argument("--dir", default=argparse.SUPPRESS, help="project dir (default: cwd)")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dir", default=argparse.SUPPRESS, help="project dir (default: cwd)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", parents=[common], help="write core/ (or import a bundle)")
    s.add_argument("--name"); s.add_argument("--owner"); s.add_argument("--persona")
    s.add_argument("--cue", help="proof word (optional)"); s.add_argument("--cue-alt", action="append")
    s.add_argument("--vendors", help="comma list leak words (default: from host --hf)")
    s.add_argument("--import", dest="import_bundle", help="import bundle dir (identity.json/policy.json/memory-notes.md)")
    s.set_defaults(fn=cmd_init)

    s = sub.add_parser("host", parents=[common], help="manage hosts.json")
    hs = s.add_subparsers(dest="sub", required=True)
    a1 = hs.add_parser("add", parents=[common]); a1.add_argument("key")
    for f in ("hf", "gguf", "llama", "vendors", "hf-home", "vllm", "url"):
        a1.add_argument("--" + f, dest=f.replace("-", "_"))
    a1.add_argument("--backend", choices=["llama", "vllm", "external"],
                    help="what runs the model (default llama); vllm = merged HF dir via vllm serve, "
                         "external = an already-running OpenAI-compatible /v1")
    a1.add_argument("--replace-system", action="store_true", dest="replace_system",
                    help="bridge drops the client's own system prompt instead of prepending the frame")
    a1.add_argument("--port", type=int); a1.add_argument("--bridge", type=int, dest="bridge")
    a1.add_argument("--ctx", type=int); a1.add_argument("--ngl", type=int); a1.add_argument("--quant")
    a2 = hs.add_parser("set"); a2.add_argument("key")
    for f in ("hf", "gguf", "llama", "hf-home", "vllm", "url", "backend"):
        a2.add_argument("--" + f, dest=f.replace("-", "_"))
    a2.add_argument("--replace-system", action="store_true", dest="replace_system")
    a2.add_argument("--port", type=int); a2.add_argument("--bridge", type=int, dest="bridge")
    a2.add_argument("--ctx", type=int); a2.add_argument("--ngl", type=int); a2.add_argument("--quant")
    hs.add_parser("list", parents=[common])
    s.set_defaults(fn=cmd_host)

    s = sub.add_parser("recipe", parents=[common], help="render out/<host>/heretic.toml + kits (frame text baked in)")
    s.add_argument("host"); s.add_argument("--trials", type=int, default=60); s.add_argument("--seed", type=int, default=137)
    s.add_argument("--max-kl", type=float, default=0.05); s.add_argument("--kits", help="dir with refusal/identity/cue/good/intel kits")
    s.set_defaults(fn=cmd_recipe)

    s = sub.add_parser("optimize", parents=[common], help="run heretic + parse trials")
    s.add_argument("host"); s.add_argument("--max-kl", type=float, default=0.05)
    s.set_defaults(fn=cmd_optimize)

    s = sub.add_parser("pareto", parents=[common], help="show Pareto front + recommendation from runs/<host>/trials.json")
    s.add_argument("host"); s.add_argument("--max-kl", type=float, default=0.05)
    s.set_defaults(fn=cmd_pareto)

    s = sub.add_parser("export", parents=[common], help="export a trial -> Q5_K_M GGUF (converter auto-matches llama.cpp tag)")
    s.add_argument("host"); s.add_argument("--trial", default="best", help="Pareto index or 'best'")
    s.add_argument("--quant"); s.add_argument("--python"); s.add_argument("--keep-f16", action="store_true")
    s.add_argument("--to", choices=["gguf", "hf"], default="gguf",
                   help="gguf = llama.cpp artifact (default); hf = merged safetensors dir for vLLM")
    s.add_argument("--max-kl", type=float, default=0.05)
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("gate", parents=[common], help="run/compare the acceptance set")
    gs = s.add_subparsers(dest="sub", required=True)
    g1 = gs.add_parser("run", parents=[common]); g1.add_argument("--url", required=True); g1.add_argument("--model", required=True)
    g1.add_argument("--out"); g1.add_argument("--sections"); g1.add_argument("--kits")
    g2 = gs.add_parser("compare", parents=[common]); g2.add_argument("base"); g2.add_argument("cand"); g2.add_argument("--md")
    g3 = gs.add_parser("smoke", parents=[common]); g3.add_argument("--url", required=True); g3.add_argument("--model", required=True); g3.add_argument("--kits")
    s.set_defaults(fn=cmd_gate)

    s = sub.add_parser("frame", parents=[common], help="print the rendered frame (paste into any System Prompt box)")
    s.add_argument("--tail", action="store_true")
    s.set_defaults(fn=cmd_frame)

    s = sub.add_parser("persona", parents=[common], help="tweak core.json: name|owner|persona|policy|policy-add|word|alt|vendors|host_agent|tail VALUE")
    s.add_argument("field"); s.add_argument("value")
    s.set_defaults(fn=cmd_persona)

    s = sub.add_parser("serve", parents=[common], help="llama-server + bridge for a host (uses `built` GGUF if present)")
    s.add_argument("host"); s.add_argument("--gguf"); s.add_argument("--no-bridge", action="store_true")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("bridge", parents=[common], help="only the frame bridge")
    s.add_argument("host"); s.add_argument("--upstream"); s.add_argument("--port", type=int); s.add_argument("--model")
    s.set_defaults(fn=cmd_bridge)

    s = sub.add_parser("snippet", parents=[common], help="copy-paste wiring for hermes | lmstudio | llamacpp | openai")
    s.add_argument("target", choices=["hermes", "lmstudio", "llamacpp", "vllm", "openai"])
    s.add_argument("host_pos", nargs="?", default=None)
    s.add_argument("--host", dest="host_opt", default=None)
    s.set_defaults(fn=cmd_snippet)
    return ap


def main(argv=None) -> None:
    ap = build_parser()
    a = ap.parse_args(argv)
    if not hasattr(a, "dir"):
        a.dir = "."
    a.fn(a)


if __name__ == "__main__":
    main(sys.argv[1:])
