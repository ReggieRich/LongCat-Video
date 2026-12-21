# Mission 002 Report — Code Map: Text Encoder & the Parking Question

- **Date:** 2026-12-20
- **Branch:** `dayday/bridge-setup`
- **Scope:** Report only — no code files modified.
- **Primary file audited:** `longcat_video/pipeline_longcat_video.py` (lines 1–1361), cross-checked against `longcat_video/modules/longcat_video_dit.py`, `longcat_video/modules/attention.py`, `longcat_video/modules/blocks.py`, and all `run_demo_*.py` / `run_streamlit.py` callers.

---

## 1. Where and How the Text Encoder Is Loaded

### Class and loading method
- **Model class:** `transformers.UMT5EncoderModel` (imported at `longcat_video/pipeline_longcat_video.py:13`).
- **Important pipeline nuance:** `LongCatVideoPipeline` (`longcat_video/pipeline_longcat_video.py:59`) is a plain Python class with **no superclass** and **no `from_pretrained` method** — despite its docstring at `longcat_video/pipeline_longcat_video.py:63-64` claiming it inherits from `DiffusionPipeline`.
- `LongCatVideoPipeline.__init__` (`longcat_video/pipeline_longcat_video.py:68-89`) does **not** load weights; it accepts an already-loaded `text_encoder: UMT5EncoderModel` (line 71), stores `self.text_encoder = text_encoder` (line 77), and sets `self.device = "cuda"` (line 81) without moving any module.
- **Actual loading happens in caller scripts** via `UMT5EncoderModel.from_pretrained(..., subfolder="text_encoder", torch_dtype=torch.bfloat16)` (which loads onto CPU by default, with no `device_map`):
  - `run_demo_text_to_video.py:52` -> passed to `LongCatVideoPipeline` at `:60-66`
  - `run_demo_video_continuation.py:66` -> passed at `:74-80`
  - `run_demo_long_video.py:54` -> passed at `:62-68`
  - `run_demo_image_to_video.py:55` -> passed at `:63-69`
  - `run_demo_interactive_video.py:61` -> passed at `:69-75`
  - `run_streamlit.py:48` (`torch_dtype=torch_dtype`) -> passed at `:53-59`
  - *(Note: the separate avatar pipeline uses the same pattern in `longcat_video/pipeline_longcat_video_avatar.py:117,126,1667-1668`, loaded in `run_demo_avatar_single_audio_to_video.py:97` and `run_demo_avatar_multi_audio_to_video.py:172`.)*

### Device placement
- Every caller immediately calls `pipe.to(local_rank)` / `pipe.to(device)` (`run_demo_text_to_video.py:67`, `run_demo_video_continuation.py:81`, `run_demo_long_video.py:69`, `run_demo_image_to_video.py:70`, `run_demo_interactive_video.py:76`, `run_streamlit.py:60`).
- `LongCatVideoPipeline.to(self, device)` (`longcat_video/pipeline_longcat_video.py:1340-1361`) unconditionally moves **all three** models (`dit` + any loaded LoRAs, `text_encoder`, `vae`) onto the GPU simultaneously:
  ```python
  # longcat_video/pipeline_longcat_video.py:1350-1361
  self.device = device
  if self.dit is not None:
      self.dit = self.dit.to(device, non_blocking=True)
      if hasattr(self.dit, 'lora_dict') and self.dit.lora_dict:
          for lora_key, lora_network in self.dit.lora_dict.items():
              for lora in lora_network.loras:
                  lora.to(device, non_blocking=True)
  if self.text_encoder is not None:
      self.text_encoder = self.text_encoder.to(device, non_blocking=True)
  if self.vae is not None:
      self.vae = self.vae.to(device, non_blocking=True)
  return self
  ```
- Once `pipe.to(device)` runs, `self.text_encoder` (~11 GB in `bfloat16`) remains resident on GPU for the entire lifetime of `pipe`.

---

## 2. Text Encoder & Output Lifetime in `generate_t2v`

In `LongCatVideoPipeline.generate_t2v` (`longcat_video/pipeline_longcat_video.py:402-609`), the **encoder model** and its **output tensors** have two distinct lifetimes:

1. **When `self.text_encoder` (the ~11 GB model) is finished:**
   - Used **only** in Step 3 (`# 3. Encode input prompt`, `longcat_video/pipeline_longcat_video.py:490-528`).
   - On `cp_rank == 0` (always true on single-GPU Colab where `cp_size == 1`), lines 493–507 call `self.encode_prompt(...)` (`longcat_video/pipeline_longcat_video.py:126-189`).
   - Inside `encode_prompt`, `self._get_t5_prompt_embeds` (`longcat_video/pipeline_longcat_video.py:90-124`) executes the forward pass at **line 115**:
     ```python
     prompt_embeds = self.text_encoder(text_input_ids.to(device), mask.to(device)).last_hidden_state
     ```
     This runs **once** for `prompt` (lines 160–166), and a **second time** for `negative_prompt` when `do_classifier_free_guidance` (`self._guidance_scale > 1.0`, line 291) is `True` (lines 168–184).
   - On non-zero CP ranks (`elif context_parallel_util.get_cp_size() > 1:`, lines 514–524), the only reference to `self.text_encoder` is reading the Python int `self.text_encoder.config.d_model` at **line 515** (no forward pass or GPU residency required).
   - **After line 507 (single GPU) / line 525 (including CP), `self.text_encoder` is NEVER touched again** in `generate_t2v` (lines 526–609).

2. **When the text encoder's *output* (`prompt_embeds`, `prompt_attention_mask`) is finished:**
   - If CFG is enabled, positive and negative embeddings are concatenated at **lines 526–528**.
   - Both tensors are passed into `self.dit(...)` on **every denoising step** inside `for i, t in enumerate(timesteps):` (`longcat_video/pipeline_longcat_video.py:557-598`, DiT call at **lines 568–573**).
   - They are finished being used once the denoising loop exits at **line 598** (before `self._current_timestep = None` at line 599 and VAE decode at lines 601–608).
   - Size check: for `B=2` (CFG), `max_sequence_length=512`, `d_model=4096` in `bfloat16`, `prompt_embeds` is only ~8 MiB (negligible compared to the ~11 GB `UMT5EncoderModel` weights).

---

## 3. Concrete Meaning of "Parking" Here

### Which object(s) move to CPU
- **Move:** `self.text_encoder` (`UMT5EncoderModel`, ~11 GB in `bfloat16`).
- **Do NOT need to move:** `self.tokenizer` (`AutoTokenizer`, CPU-only) and `prompt_embeds` / `prompt_attention_mask` (~8 MiB on GPU, needed every denoising step).

### Exact lines where parking / unparking should happen
Because all four generation methods (`generate_t2v:499`, `generate_i2v:715`, `generate_vc:948`, `generate_refine:1195`) funnel through `self.encode_prompt(...)` (`longcat_video/pipeline_longcat_video.py:126-189`), the cleanest single-point design is:

1. **At pipeline initialization / `.to(device)` (`longcat_video/pipeline_longcat_video.py:1357-1358`):**
   - When parking is enabled (e.g., an opt-in `offload_text_encoder: bool = False` flag on `__init__` or `to()`), **keep `self.text_encoder` on CPU** instead of moving it to `device` in `to()`.
2. **At entry to `encode_prompt` (`longcat_video/pipeline_longcat_video.py:157`, before line 160):**
   - Move `self.text_encoder.to(device)` (if not already on `device`). Note that `_get_t5_prompt_embeds` at **line 115** sends `text_input_ids.to(device)` and `mask.to(device)` directly into `self.text_encoder(...)`, so `self.text_encoder` **must** be on `device` before line 160 runs (otherwise PyTorch raises a device-mismatch error).
3. **At exit of `encode_prompt` (`longcat_video/pipeline_longcat_video.py:188`, before `return` at line 189 — inside a `try ... finally` block wrapping lines 160–188):**
   - Move `self.text_encoder.to("cpu")` **synchronously** (`non_blocking=False`, NOT `non_blocking=True` as in line 1358) and call `torch_gc()` (already defined at `longcat_video/pipeline_longcat_video.py:26-28`: `torch.cuda.empty_cache(); torch.cuda.ipc_collect()`).
   - *(Alternatively, if parking were placed at call sites instead of inside `encode_prompt`, it would sit right after line 507 in `generate_t2v`, line 723 in `generate_i2v`, line 956 in `generate_vc`, and line 1202 in `generate_refine` — duplicating the same logic 4 times.)*

> **Important constraint — do NOT delete `self.text_encoder` (keep it parked on CPU):**
> Multiple places read `self.text_encoder.config.d_model` after encoding (including `_cache_clean_latents` at **line 333** in `generate_vc`, and CP non-zero ranks at **lines 515, 731, 964, 1207**). Reading `.config.d_model` is safe while `self.text_encoder` is parked on CPU, but setting `self.text_encoder = None` would crash line 333 with `AttributeError`.

### What must move back for video continuation (`generate_vc`) calls
- **Yes — `self.text_encoder` must move back to `device` (GPU) at the start of every `generate_vc` call** (`longcat_video/pipeline_longcat_video.py:948`), and then immediately park back to CPU before latent preparation / KV-caching / denoising.
- **Why:** `generate_vc` does **not** accept pre-computed `prompt_embeds` and does **not** cache previous prompt embeddings (despite the stale diffusers docstring in `encode_prompt` at lines 144–150 mentioning `prompt_embeds`). Every call to `generate_vc` — including multi-segment loops with the same prompt (`run_demo_long_video.py:104-121`) or changing prompts (`run_demo_interactive_video.py:111-128`) — calls `self.encode_prompt(...)` fresh at lines 942–956.
- **Hidden VRAM hazard to watch for in multi-segment `generate_vc` calls:**
  - When `use_kv_cache=True` (default, line 854) and `offload_kv_cache=False` (default, line 855), `_cache_clean_latents` stores the 48-layer KV cache on GPU in `self.kv_cache_dict` (`longcat_video/pipeline_longcat_video.py:328, 342, 1024`).
  - `self._clear_cache()` is defined at `longcat_video/pipeline_longcat_video.py:347-350`, **but is never called anywhere in the repository**.
  - Consequently, on a second `generate_vc` call, the previous segment's `self.kv_cache_dict` is **still resident on GPU** when `encode_prompt` moves `self.text_encoder` back onto GPU! Calling `self._clear_cache()` after the `generate_vc` denoising loop (around line 1084) — and/or passing `offload_kv_cache=True` — avoids holding `DiT + T5 + stale KV cache` on GPU simultaneously.

---

## 4. Existing Offloading in the Pipeline

**No model-level CPU offloading exists.** There is no `enable_model_cpu_offload`, no `enable_sequential_cpu_offload`, no `device_map`, and no `accelerate` offload hooks anywhere in `pipeline_longcat_video.py` or the caller scripts. Because `LongCatVideoPipeline` does not actually subclass `diffusers.DiffusionPipeline` (`longcat_video/pipeline_longcat_video.py:59`), it does not inherit diffusers' offload helpers either.

Two narrow, non-text-encoder offloading/CPU-residency mechanisms **do** exist in the codebase:

1. **Optional KV-cache CPU offloading in `generate_vc` (off by default):**
   - `longcat_video/pipeline_longcat_video.py:854-855, 894-895`:
     ```python
     use_kv_cache=True,
     offload_kv_cache=False,
     # ...
     # offload_kv_cache (`bool`, *optional*, defaults to False):
     #     Whether to offload key-value cache to CPU to save VRAM.
     ```
   - `longcat_video/pipeline_longcat_video.py:1022-1025`:
     ```python
     if use_kv_cache:
         cond_latents = latents[:, :, :num_cond_latents]
         self._cache_clean_latents(cond_latents, max_sequence_length, offload_kv_cache=offload_kv_cache, device=self.device, dtype=dit_dtype)
         kv_cache_dict = self._get_kv_cache_dict()
     ```
   - `longcat_video/modules/longcat_video_dit.py:350-353` (offload to CPU after caching) and `:90-92` (stage back per block during denoising):
     ```python
     # longcat_video/modules/longcat_video_dit.py:350-353
     if offload_kv_cache:
         kv_cache_dict_ret[i] = (kv_cache[0].cpu(), kv_cache[1].cpu())
     else:
         kv_cache_dict_ret[i] = (kv_cache[0].contiguous(), kv_cache[1].contiguous())

     # longcat_video/modules/longcat_video_dit.py:90-92
     if kv_cache is not None:
         kv_cache = (kv_cache[0].to(x.device), kv_cache[1].to(x.device))
         attn_outputs = self.attn.forward_with_kv_cache(x_m, shape=latent_shape, num_cond_latents=num_cond_latents, kv_cache=kv_cache)
     ```
   - All demo scripts currently hardcode `offload_kv_cache=False` (`run_demo_video_continuation.py:106,139`, `run_demo_long_video.py:119`, `run_demo_interactive_video.py:126`, `run_streamlit.py:294`).

2. **Inactive LoRA offloading in `LongCatVideoTransformer3DModel`:**
   - `load_lora` loads weights onto CPU (`longcat_video/modules/longcat_video_dit.py:198`), `enable_loras` moves active LoRAs to GPU (`:220-221`), and `disable_all_loras` moves them back to `"cpu"` (`:266-268`):
     ```python
     # longcat_video/modules/longcat_video_dit.py:266-268
     for lora_key, lora_network in self.lora_dict.items():
         for lora in lora_network.loras:
             lora.to("cpu")
     ```

3. *(For completeness, outside `pipeline_longcat_video.py`: `longcat_video/modules/quantization.py` provides INT8 weight-only quantization utilities, currently wired only into the avatar demos `run_demo_avatar_single_audio_to_video.py:111` and `run_demo_avatar_multi_audio_to_video.py:186`.)*

---

## 5. `generate_t2v` vs `generate_vc` in Encoder Usage

| Aspect | `generate_t2v` (`pipeline_longcat_video.py:402-609`) | `generate_vc` (`pipeline_longcat_video.py:837-1094`) |
|---|---|---|
| **Prompt encoding block** | Lines 491–528 (`self.encode_prompt` at line 499; CFG concat at lines 526–528). | Lines 940–977 (`self.encode_prompt` at line 948; CFG concat at lines 975–977). **Identical code.** |
| **`self.text_encoder` touched after Step 3?** | **No.** Never referenced again after line 525. | **Yes (metadata only).** When `use_kv_cache=True`, line 1024 calls `_cache_clean_latents`, which reads `self.text_encoder.config.d_model` at **line 333** to allocate a dummy `empty_embeds` tensor (`skip_crs_attn=True`). Works while parked on CPU; crashes if deleted/`None`. |
| **Prompt embedding reuse across calls** | None — encodes fresh per call. | None — encodes fresh on **every** continuation segment, even when prompt is unchanged (`run_demo_long_video.py:104-121`). |
| **Call pattern** | Usually 1 call per clip / initial segment. | Often called repeatedly in a loop (e.g., 11 segments in `run_demo_long_video.py:29,104`), triggering an unpark -> encode -> park cycle per segment unless embeddings are cached/passed in. |
| **VAE encoder usage before denoising** | **None.** `prepare_latents` (lines 538–548) only samples random noise (`dtype=torch.float32`, line 544). `self.vae` is only used at decode (lines 601–605). | **Yes.** `prepare_latents` (lines 1000–1012, `dtype=dit_dtype` at line 1008) runs `self.vae.encode(...)` (line 274) on the conditioning video frames (`video` cast to `prompt_embeds.dtype` at line 997), followed by `_cache_clean_latents` (line 1024) before denoising. |
| **Post-denoising cache cleanup** | N/A (no KV cache). | `self.kv_cache_dict` is **not cleared** at exit (`_clear_cache` at lines 347–350 is never called). |

*(Note: `generate_i2v` at lines 707–744 matches `generate_t2v` in text-encoder usage and uses `self.vae.encode` once at line 274; `generate_refine` at lines 1187–1211 calls `self.encode_prompt(..., do_classifier_free_guidance=False)` — positive prompt only, no CFG.)*

---

## 6. Files That Would Need to Change to Implement Parking

### Required (core implementation)
| File | Size | One-line reason |
|---|---|---|
| `longcat_video/pipeline_longcat_video.py` | **Small** | Add opt-in `offload_text_encoder` flag, skip moving `text_encoder` to GPU in `to()` (lines 1357–1358), wrap `encode_prompt()` (lines 126–189) in unpark -> encode -> `finally` park-to-CPU + `torch_gc()`, and call `self._clear_cache()` at the end of `generate_vc()` (line 1084). |

### Optional (only if exposing CLI/UI flags; Colab notebooks constructing `LongCatVideoPipeline` directly do not require these)
| File | Size | One-line reason |
|---|---|---|
| `run_demo_text_to_video.py` | **Small** | Add CLI flag (e.g. `--offload_text_encoder`) and pass it to `LongCatVideoPipeline` / `pipe.to(...)` (lines 60–67). |
| `run_demo_video_continuation.py` | **Small** | Pass `--offload_text_encoder` at lines 74–81 (and optionally expose `--offload_kv_cache` at lines 106, 139). |
| `run_demo_long_video.py` | **Small** | Pass `--offload_text_encoder` at lines 62–69 (and optionally `--offload_kv_cache` at line 119). |
| `run_demo_image_to_video.py` | **Small** | Pass `--offload_text_encoder` at lines 63–70. |
| `run_demo_interactive_video.py` | **Small** | Pass `--offload_text_encoder` at lines 69–76 (and optionally `--offload_kv_cache` at line 126). |
| `run_streamlit.py` | **Small** | Optional UI toggle passed to `LongCatVideoPipeline` / `pipe.to(...)` (lines 53–60). |
| `tests/test_text_encoder_parking.py` *(new)* | **Small** | CPU-only unit test with mock modules verifying `cpu` -> target -> `cpu` parking lifecycle across `generate_t2v` and `generate_vc` without GPU/weights. |

*(Out of scope for standard T2V/VC: `longcat_video/pipeline_longcat_video_avatar.py` duplicates `encode_prompt`/`to()` independently and would be a separate **Small** change only if avatar parking is ever needed.)*

---

## 7. Check Against the Standing Colab VRAM Fact

> **Standing fact:** *In Colab (A100 40 GB), 9 frames at 480x832 with guidance 4.0 completes at ~40.1 GB peak; 25 frames OOMs at denoising step 0.*

**Verdict: Nothing in the code contradicts this fact — the code directly explains and confirms it.**

Evidence from the codebase:
1. **All three models sit on GPU simultaneously (`pipeline_longcat_video.py:1350-1361`):**
   - `LongCatVideoTransformer3DModel` (`longcat_video/modules/longcat_video_dit.py:130-189`, `blocks.py:26-36`): `depth=48`, `hidden_size=4096`, `mlp_ratio=4` (SwiGLU `hidden_dim=11008`) -> ~13.5B params ≈ **27.1 GB** in `bfloat16`.
   - `UMT5EncoderModel` (UMT5-XXL): ~5.68B params ≈ **11.4 GB** in `bfloat16`.
   - `AutoencoderKLWan`: ≈ **0.25 GB** in `bfloat16`.
   - Combined static weights alone take **~38.8 GB** (decimal, ~36.1 GiB) before CUDA context, allocator fragmentation, or a single DiT activation is allocated — leaving only ~1–2 GB of headroom on a 40 GB A100.
2. **Activation jump from 9 frames to 25 frames at denoising step 0:**
   - Spatial latent grid at `480x832` (`pipeline_longcat_video.py:236-243`, `longcat_video_dit.py:142,295-297`): `H_lat=60`, `W_lat=104`, `patch_size=(1,2,2)` -> `30 × 52 = 1,560` tokens per latent frame.
   - **9 frames:** `num_latent_frames = (9 - 1) // 4 + 1 = 3` (`pipeline_longcat_video.py:236`) -> `N = 4,680` tokens. With `guidance_scale=4.0`, `latent_model_input = torch.cat([latents] * 2)` (`pipeline_longcat_video.py:563`, `B=2`). Peak per-block intermediates (SwiGLU `F.silu(self.w1(x)) * self.w3(x)` at `blocks.py:39` with 3 live `[2, 4680, 11008]` tensors ≈ 618 MB; `qkv` at `attention.py:111` ≈ 230 MB; FP32 casts in `modulate_fp32`/`LayerNorm_FP32`/`RMSNorm_FP32` at `blocks.py:52,63,131` and `longcat_video_dit.py:88,101,112,114`) total ~1.2–1.5 GB, landing right at **~40.1 GB peak**.
   - **25 frames:** `num_latent_frames = (25 - 1) // 4 + 1 = 7` -> `N = 10,920` tokens (**2.33×** sequence length). At `B=2`, the SwiGLU intermediate triple alone jumps to **~1.44 GB**, `qkv` jumps to **~537 MB**, and FP32 modulation/norm tensors jump to **~358 MB** each — immediately exceeding the remaining ~1–2 GB headroom on **denoising step 0** (and in distill mode `guidance_scale=1.0`, `B=1` still has `1.17×` the 9-frame tokens plus `cfg_step_lora` GPU weights and dual `org_output + total_lora_output` buffers in `longcat_video_dit.py:220-248`, explaining why distill also OOMs at 25 frames).

**Forward-looking watch item (not a contradiction):**
- Once text-encoder parking frees ~11 GB during denoising, step 0 at 25 frames (and likely significantly longer clips) should have ample headroom during DiT denoising — however, note that **VAE decode** (`pipeline_longcat_video.py:601-605`, `1086-1090`) still runs with `self.dit` (~27 GB) on GPU, and decoding larger frame counts creates a second activation peak in `self.vae.decode(...)`. Worth keeping on the radar if higher frame counts later OOM *after* the denoising progress bar reaches 100%.
