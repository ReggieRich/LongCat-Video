# Mission 003 — Implement Text-Encoder Parking

**Type:** CODE CHANGE — the first one. Scope is exactly one file. Everything the Mission 002 report proved applies.

## Basis (Mission 002 findings, verified by Dayday from GitHub)

- `self.text_encoder` is invoked only inside `encode_prompt` (pipeline_longcat_video.py, Step 3 of each generate method) and is never touched again during denoising in the same call.
- `pipe.to(device)` moves `dit`, `text_encoder`, and `vae` onto the GPU together (lines ~1340–1361); the encoder is loaded on CPU by callers and handed to `__init__`.
- `generate_vc` re-encodes the prompt fresh at the start of every segment, and `_cache_clean_latents` reads `self.text_encoder.config.d_model` (line ~333) — so the encoder object must stay alive and reachable; never delete it or set it to None.
- No model-level CPU offload exists today. Static resident footprint ≈ 38.8 GB (DiT + UMT5-XXL + VAE); the UMT5-XXL encoder is the parkable share (~11 GB class).

## The change (only `longcat_video/pipeline_longcat_video.py`)

1. Make `encode_prompt` self-parking:
   - At entry, move `self.text_encoder` to the pipeline's GPU device.
   - Run the encode exactly as today (same outputs, same dtypes, same devices for the returned `prompt_embeds` / `prompt_attention_mask` — they stay on GPU).
   - Before returning, move `self.text_encoder` back to CPU and run the repo's existing GC helper (`torch_gc()` if present in the file; otherwise `gc.collect()` + `torch.cuda.empty_cache()`), so the freed memory is actually reusable.
   - This one wrap covers `generate_t2v`, `generate_i2v`, `generate_vc`, and `generate_refine`, because all of them encode through `encode_prompt` — and it makes `generate_vc` correct automatically, since every segment re-encodes (encoder comes back for the encode, parks again after).
2. In `to()`: after the existing moves, park the text encoder to CPU so a freshly built pipeline does not hold it on GPU before the first encode. (If `to()` is also used to move the whole pipeline to CPU, parking to CPU is a no-op there — keep behavior identical in that case.)
3. Do NOT touch: model weights loading, the DiT, the VAE, any demo script, the avatar pipeline, or the kv-cache code. The dead `_clear_cache()` / lingering `kv_cache_dict` issue from the 002 report is OUT of scope — it gets its own mission.

## Rules for this mission

- Branch: `dayday/bridge-setup`. One commit for the code change, one file only.
- Local checks allowed (no GPU, no weights, per AGENTS.md): byte-compile the changed file (`python3 -m py_compile`) and show the full diff in the report.
- Commit author/committer: Reggie G. Wilson <thehouseofwilson2704@gmail.com>. Push to origin. Never force-push.
- If anything in the 002 map turns out wrong in the real code, STOP, do not improvise — write what you found in the report instead.

## Deliverable

- The code change in `longcat_video/pipeline_longcat_video.py`.
- `missions/003-report.md`: the full diff, the py_compile result, and a plain list of every behavior that changed vs. did not change.
- The real proof (25 frames at 480x832 on the Colab A100) is a SEPARATE later step — not part of this mission.
