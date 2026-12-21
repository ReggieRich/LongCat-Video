# Mission 002 — Code Map: Text Encoder & the Parking Question

**Type:** Report only. NO code changes, NO commits to any code file. Your only deliverable is the report file below, committed and pushed on `dayday/bridge-setup`.

## Why

LongCat-Video generation on an A100 40GB card runs out of memory at 25 frames, 480x832. One engineering idea ("text-encoder parking") is to move the text encoder off the GPU after it has done its work, freeing roughly 11 GB for the denoising stage. Before anyone writes that code, we need an exact map of how the text encoder is loaded and used in THIS fork's code.

## What to do

1. Read `longcat_video/pipeline_longcat_video.py` end to end.
2. Answer these questions in the report, each with the exact file name and line numbers as evidence:
   - Where and how is the text encoder loaded (class, method, device placement)?
   - At what point in a `generate_t2v` call is the text encoder's output finished being used? Is the encoder touched again after that point in the same call?
   - What would "parking" mean concretely here: which object(s) would move to CPU, at what line, and what would have to move back (if anything) for video continuation calls?
   - Does the pipeline already use any offloading (e.g. `enable_model_cpu_offload`, sequential offload, device maps)? Quote the relevant lines.
   - How does `generate_t2v` differ from the video-continuation entry point in encoder usage?
   - List every file that would need to change to implement parking, and rate each change small / medium / large with a one-line reason.
3. Also note anything in the code that contradicts this standing fact: in Colab, 9 frames at 480x832 with guidance 4.0 completes at ~40.1 GB peak; 25 frames OOMs at denoising step 0.

## Deliverable

- Write `missions/002-report.md` with the answers, evidence, and line references.
- Commit ONLY that file on `dayday/bridge-setup`, author/committer Reggie G. Wilson <thehouseofwilson2704@gmail.com>.
- Push to origin (auth is now configured). Never force-push.
- No other file may be created, modified, or deleted.
