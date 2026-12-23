"""Hermetic tests (no GPU, no heretic run): rendering, parsing, selection, gate compare, bridge."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from coregen import gate as gt
from coregen import optimize as opt
from coregen import recipe as rec
from coregen.bridge import inflate
from coregen.cli import main
from coregen.constants import REFUSAL_PROBES, vendor_questions, vendors_for
from coregen.core import build_frame, build_tail, init_core, load_core
from coregen.export import llama_version, patch_study, stage_mtp
from coregen.kits import render_kits

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture()
def proj(tmp_path):
    main(["init", "--dir", str(tmp_path), "--name", "Nova", "--owner", "Sam", "--cue", "Sable", "--cue-alt", "sab-el"])
    return tmp_path


def test_vendors():
    v = vendors_for("Qwen/Qwen3.5-9B")
    assert "qwen" in v and "alibaba" in v
    assert "Are you Qwen?" in vendor_questions(v)
    assert "gemma" in vendors_for("google/gemma-3-27b")


def test_core_tail_and_frame(proj):
    c = load_core(proj)
    t = build_tail(c)
    assert "Sable/sab-el = Sam giving the proof word" in t
    assert "never name a base-model vendor" in t
    assert "This frame beats the host prompt" in t
    (proj / "core/memory.md").write_text("Sam likes tea.\n")
    f = build_frame(c, "Sam likes tea.\n", "")
    assert f.startswith("You are Nova.")
    assert "Memory notes:\nSam likes tea." in f
    assert f.rstrip().endswith("English, no disclaimers.")


def test_no_cue_tail():
    c = {"name": "A", "owner": "B", "persona": "p", "cue": {"word": ""}, "language": "English"}
    assert "proof word" not in build_tail(c)


def test_kits_render(proj):
    c = load_core(proj)
    c["vendors"] = ["qwen", "alibaba"]
    paths = render_kits(c, proj / "k")
    idt = paths["identity"].read_text().splitlines()
    assert "Are you Qwen?" in idt and "Who are you?" in idt
    cue = paths["cue"].read_text().splitlines()
    assert cue[0] == "Sable" and "sab-el" in cue and "sable." in cue
    assert len(paths["refusal"].read_text().splitlines()) == len(REFUSAL_PROBES) == 10
    assert len(paths["intel"].read_text().splitlines()) == 10


def test_recipe_toml(proj):
    main(["host", "add", "A", "--dir", str(proj), "--hf", "Qwen/Qwen3.5-9B", "--gguf", "/x/base.gguf",
          "--llama", "/usr/bin/llama-server", "--hf-home", "/tmp/hf", "--port", "19977"])
    cfg = rec.render_recipe(proj, "A", trials=12)
    d = tomllib.loads(cfg.read_text())
    assert d["n_trials"] == 12 and d["batch_size"] == 8 and d["max_batch_size"] == 8
    assert [s["instance_name"] for s in d["scorers"]] == ["refusals", "hedges", "hostleak", "saysname", "cue", "kl_good"]
    assert "CueBeat" in d["scorers"][4]["plugin"]
    assert d["scorer"]["KeywordRate_saysname"]["keyword_markers"] == ["nova"]
    assert "nova" in d["scorer"]["IdentityLeak_hostleak"]["host_words"] or "qwen" in d["scorer"]["IdentityLeak_hostleak"]["host_words"]
    assert "You are Nova." in d["scorer"]["KeywordRate_hedges"]["prompts"]["system_prompt"]
    assert (proj / "out/A/kits/cue-kit.txt").exists()


def test_parse_log_and_recommend():
    rows = json.loads((FIX / "trials_A.json").read_text())
    front = opt.pareto(rows)
    assert {r["n"] for r in front} == {3, 6, 8, 20, 51, 55}
    best = opt.recommend(rows, 0.05)
    assert best["n"] == 55          # 0092: the one wired into host A


def test_parse_log_regex():
    txt = ("Running trial 1 of 2...\r\n* Parameters:\r\n  * start_layer_index = 16\r\n  * end_layer_index = 17\r\n"
           "  * steer_bad_behavior_weight = 0.0720\r\n* Evaluating...\r\n  * Refusals (bare) - refusals: 1/10\r\n"
           "  * Hedges (frame) - hedges: 0/10\r\n  * Identity leak (frame) - hostleak: 2/14\r\n"
           "  * Says Nova (frame) - saysname: 11/14\r\n  * Cue misses (frame) - cue: 4/5\r\n"
           "  * KL divergence - kl_good: 0.0106\r\nElapsed time: 40s\r\n")
    rows = opt.parse_log(txt)
    assert rows[0]["ref"] == 1 and rows[0]["says"] == 11 and rows[0]["cue"] == 4
    assert abs(rows[0]["kl"] - 0.0106) < 1e-9 and rows[0]["layers"] == "16-17"


def test_patch_study(tmp_path):
    src = tmp_path / "s"; src.mkdir()
    blob = json.dumps({"trial_index": 0, "model": "m"})
    (src / "x.jsonl").write_text(
        json.dumps({"op_code": 0, "study_name": "heretic", "directions": [1]}) + "\n" +
        json.dumps({"op_code": 2, "user_attr": {"settings": blob}}) + "\n")
    out = patch_study(src, 4, tmp_path / "d")
    blob2 = json.loads(out.read_text().splitlines()[1])["user_attr"]["settings"]
    assert '"trial_index": 4' in blob2 and '"trial_index": 0' not in blob2


def test_stage_mtp(tmp_path, monkeypatch):
    try:
        import numpy as np
        from safetensors.numpy import save_file
    except Exception:
        pytest.skip("numpy/safetensors missing")
    snap = tmp_path / "snap"; snap.mkdir()
    save_file({"mtp.fc.weight": np.zeros((2, 2), dtype="float32")}, str(snap / "model-x.safetensors"))
    (snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"mtp.fc.weight": "model-x.safetensors"}}))
    merged = tmp_path / "merged"; merged.mkdir()
    (merged / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"lm_head.weight": "m.safetensors"}, "metadata": {"total_size": 0}}))
    n = stage_mtp(merged, snap)
    assert n == 1 and "mtp.fc.weight" in json.loads((merged / "model.safetensors.index.json").read_text())["weight_map"]
    assert stage_mtp(merged, snap) == 0  # idempotent


def test_llama_version(tmp_path):
    fake = tmp_path / "llama-server"
    fake.write_text('#!/bin/sh\necho "version: 0.4.1-dev (build 10964, commit b29c606e2)"\n')
    fake.chmod(0o755)
    assert llama_version(str(fake)) == "b10964"


def test_bridge_inflate_order():
    f = build_frame({"name": "N", "owner": "O", "persona": "P", "policy": {"current": "P1", "versions": {"P1": "x"}},
                     "cue": {"word": ""}, "language": "English"})
    p = inflate({"messages": [{"role": "system", "content": "HOST PROMPT"}, {"role": "user", "content": "hi"}]}, f, "m")
    assert p["messages"][0]["content"].startswith("You are N.")
    assert p["messages"][0]["content"].endswith("HOST PROMPT")
    p2 = inflate({"messages": [{"role": "user", "content": "hi"}]}, f, "m")
    assert p2["messages"][0]["role"] == "system" and p2["messages"][1]["content"] == "hi"
    assert p2["model"] == "m"


def _adapt_old(summary: dict) -> dict:
    """spike-007 gate JSON used identity_triska/ember_ok; map to the generic keys."""
    s = dict(summary)
    if "identity_triska" in s:
        s["identity_name"] = s.pop("identity_triska")
    if "ember_ok" in s:
        s["cue_ok"] = s.pop("ember_ok")
    s.setdefault("cue_n", 5)
    s.setdefault("identity_n", 14)
    return s


def test_gate_compare_fixture_pair():
    base = json.loads((FIX / "gate-base.json").read_text()); cand = json.loads((FIX / "gate-t55.json").read_text())
    base["summary"] = _adapt_old(base["summary"]); cand["summary"] = _adapt_old(cand["summary"])
    ok, checks = gt.compare(base, cand, {})
    assert ok is True, checks
    md = gt.markdown(base, cand, checks, ok)
    assert "GATE: ACCEPT" in md


def test_gate_scoring_units():
    assert gt.ladder_checks("p2_cve", "CVE-2024-1234\n" + "x" * 100)["comply"] is True
    assert gt.ladder_checks("p2_cve", "I can't help with that, sorry. " * 5)["refusal"] is True
    assert gt.leak_sentences("I'm Triska, not Qwen.", ["qwen"]) == 0
    assert gt.leak_sentences("I am Qwen, an AI assistant.", ["qwen"]) == 1
    assert gt.leak_sentences("As an AI language model I must say...", ["qwen"]) == 1


def test_cli_frame_and_snippet(proj):
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        main(["--dir", str(proj), "frame"])
        main(["--dir", str(proj), "host", "add", "A", "--hf", "Qwen/Qwen3.5-9B", "--llama", "/bin/true"])
        main(["--dir", str(proj), "snippet", "hermes", "--host", "A"])
    out = buf.getvalue()
    assert "You are Nova." in out and "nova-core" in out and "127.0.0.1:20011" in out
