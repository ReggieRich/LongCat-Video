# AGENTS.md — LongCat-Video (ReggieRich fork)

## Who runs this project
- Owner and final decision-maker: Reggie G. Wilson (GitHub: ReggieRich).
- Architect / reviewer: Dayday (Reggie's AI collaborator, outside this machine).
  Dayday writes mission files and reviews everything that lands on GitHub.
- You (the Antigravity agent) are the hands on this machine. Work only from
  mission files in `missions/` or from Reggie's direct instructions in chat.

## What this repo is
- Reggie's fork of Meituan's LongCat-Video (MIT license — keep the LICENSE
  file and upstream attribution intact at all times).
- Purpose: the video-generation core of CreatorVerse, Reggie's own
  song-to-video engine. This fork exists so the pipeline can be modified
  (first job: text-encoder parking to fit more frames on a 40 GB GPU).

## Hard rules
1. Never modify or delete upstream files outside the scope of the current
   mission. If a mission needs a change it did not name, stop and say so.
2. Work on a branch named in the mission. Never commit directly to `main`
   unless the mission says to. Never force-push. Never rewrite history.
3. Commits carry Reggie's identity: author AND committer
   "Reggie G. Wilson <thehouseofwilson2704@gmail.com>".
4. This desktop has NO GPU. Do not attempt to run model inference here.
   Generation runs in Google Colab against the checkpoint in Google Drive.
   Local runs are limited to: imports, syntax checks, unit-level tests that
   need no GPU and no model weights.
5. The model weights are NOT in this repo and must never be committed —
   no .safetensors, .bin, .pt, .ckpt files, nothing over 50 MB. Weights live
   in Google Drive only.
6. Never touch the CreatorVerse sacred jobs or their hashes (they live in a
   different repo; if you ever see them, they are read-only history).
7. After finishing a mission: summarize exactly what changed, file by file,
   and push. Dayday verifies from GitHub before the next mission is written.

## Standing context
- Proven environment (Colab, A100-40GB): torch 2.14.1+cu130, av 12.0.0
  (source-built), xformers 0.0.36 + mslk. Do NOT install the repo's
  requirements.txt wholesale on modern Python — its pins are Python-3.10 era.
- The checkpoint's `dit/config.json` in Drive runs with
  enable_flashattn2=false, enable_xformers=true. A pristine config from
  upstream has flashattn2 on — flag it if you see one.
- Known wall: on 40 GB, 25 frames at 480x832 OOMs in both base (guidance 4.0)
  and distill (guidance 1.0 + cfg_step_lora) configs. 9 frames passes.
