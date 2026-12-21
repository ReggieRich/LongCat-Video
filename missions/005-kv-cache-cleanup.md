# Mission 005 — Clean Up the Leftover Cache Between Chained Pieces

**Type:** CODE CHANGE — one file only, same rules as Mission 003.

## Why (Mission 002 finding + Mission 004 result)

- Mission 002 found that `_clear_cache()` in `longcat_video/pipeline_longcat_video.py` (around lines 347–350) is dead code — it is never called — so `self.kv_cache_dict` stays on the GPU after a `generate_vc` call ends.
- Mission 004 proved parking works (load 27.4 GB, 25 frames finished, peak 38.9 GB) — but 38.9 of 40 GB is thin headroom. When pieces get chained, a leftover cache from the last piece eats exactly the room the next piece needs. This mission removes that leak before chaining work starts (Mission 006).

## The change (only `longcat_video/pipeline_longcat_video.py`)

1. Read `generate_vc` end to end and find the exact point where the finished segment's output is safely out (returned or stored) and nothing later in the same call reads `self.kv_cache_dict` again.
2. At that point, clear the cache — call the existing `_clear_cache()` if it does the right thing; if `_clear_cache()` itself is wrong or incomplete for this, say so in the report and make the smallest correct fix instead, explaining the difference.
3. Check the other generation methods (`generate_t2v`, `generate_i2v`, `generate_refine`) for the same leftover-cache pattern. Fix any that share it, in the same minimal way, and say which ones you touched and why. If one of them legitimately needs its cache after the call, do NOT clear it — flag it in the report instead.
4. Do NOT touch: the Mission 003 parking code, model loading, the DiT, the VAE, any demo script, or the avatar pipeline.

## Safety rule

If you cannot prove from the code that the cache is dead after the point you picked, STOP. Do not guess. Write what you found in the report and leave the code unchanged.

## Rules for this mission

- Branch: `dayday/bridge-setup`. One commit for the code change.
- Local checks: byte-compile the changed file (`python3 -m py_compile`) and show the full diff in the report.
- Commit author/committer: Reggie G. Wilson <thehouseofwilson2704@gmail.com>. Push to origin. Never force-push.

## Deliverable

- The code change in `longcat_video/pipeline_longcat_video.py`.
- `missions/005-report.md`: the full diff, the py_compile result, where exactly the cache is now cleared for each method you touched, and anything you deliberately left alone and why.
- The real proof (a chained multi-piece run in Colab) is Mission 006 — not part of this mission.
