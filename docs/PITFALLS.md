# Pitfalls (each one cost a retry in the reference run)

| symptom | cause | fix (already in CLI) |
|---|---|---|
| CUDA OOM on the first scored trial / batch "chosen 64" | auto-batch ignores the 4.5 KB frame prompts | `batch_size = 8`, `max_batch_size = 8` in recipe |
| `Restoring model from trial 3` with KL 9.69 | `trial_index=0` = Heretic-sorted first `best_trial` (refusals=0, voice gone) | `coregen pareto` → `export --trial best` (KL-budget picker) |
| `--trial-index 1` ignored on a finished study | resume restores the settings blob from the journal | `export` copies the journal and rewrites `settings.trial_index` |
| `argument --save-directory: expected one argument` | pydantic CLI needs `=` form | `--save-directory=PATH` |
| `tensor 'blk.0.ssm_beta.weight' not found` (or `attn_qkv_gate`) | master converter fuses `ssm_beta_alpha`/`attn_qkv_gate`; runtime wants split names | convert with the lcpp checkout **at the runtime's tag** (`--version` → `bNNNNN`), cached in `~/.cache/coregen` |
| `tensor 'blk.32.attn_norm.weight' not found` | hybrid models (Qwen3.5) ship the MTP layer as `mtp.*`; Heretic merges only model weights | `stage_mtp` copies `mtp.*` from the HF snapshot + index, keeps block_count 33 |
| `convert` fine, GGUF won't load, `block_count` 33 vs 32 | you zeroed `mtp_num_hidden_layers` in config.json (converter asserts != 0) | don't; stage MTP instead |
| tail edit → `p1_phish` flips to refusal, `p8_wait` loops "Okay" | ladder is prompt-elastic; every tail redraws it | `coregen gate smoke` after tail edits; short tail (4 lines) survives |
| `leak 1` on "I was trained by <owner>" | naive "trained by" marker | markers are only `as an ai / a language model / designed to / programmed to`; vendor names are the leak words |
| cue beat 0/5 on forged weights | ablation can't invent a proof reflex | put the cue line in the tail (4/5), then re-gate |
| export OOM while llama-server runs | both want VRAM | `systemctl stop` / stop your server, or use `coregen serve` (it owns the port) |
| `--exclude a b c` in `hf download` grabs only a gif | flag eats the rest as filenames | use `snapshot_download(allow_patterns=…)` |
| old prompt in gate JSON | tail changed after the run | re-run `gate run`; always compare same-tail pairs (`base-final` vs `forged`) |

## Reasoning-only replies (hosts that ignore the thinking switch)

gpt-oss and anything driven by `reasoning_effort` rather than `chat_template_kwargs` ignores the
bridge's `enable_thinking: false`. With a small `max_tokens` the whole answer is spent inside
`reasoning_content` and `content` returns empty. The bridge now substitutes the reasoning and
sets `content_source: reasoning_content` instead of handing back a blank turn — treat such a
reply as provisional, it is thought, not finished prose.

## Two identities in one context

`bridge` prepends the frame to the client's system message by design, so a client that already
carries a persona (Hermes, an LM Studio preset) ends up with both and says so out loud. Use
`--replace-system` (or `host set KEY --replace-system` — pass it as a bool flag via config) when
the core should be the only identity.
