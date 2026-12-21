# Mission 003 Report — Text-Encoder Parking Implementation

- **Date:** 2026-12-20
- **Branch:** `dayday/bridge-setup`
- **Code commit:** `0be44acee5acf6c1938375a41e3c4148e24b30e9` (Author & Committer: `Reggie G. Wilson <thehouseofwilson2704@gmail.com>`)
- **Code files modified:** 1 file only — `longcat_video/pipeline_longcat_video.py`
- **Mission 002 map check:** Every finding from Mission 002 matched the actual code; no discrepancies found.

---

## 1. Local Verification (`py_compile`)

Command run:
```bash
python3 -m py_compile longcat_video/pipeline_longcat_video.py
```

Result:
- **PASS** — exit code `0`, no syntax or compile warnings/errors (`Python 3.14.4`).

---

## 2. Full Diff (`longcat_video/pipeline_longcat_video.py`)

```diff
diff --git a/longcat_video/pipeline_longcat_video.py b/longcat_video/pipeline_longcat_video.py
index 18dcd71..7b66f81 100644
--- a/longcat_video/pipeline_longcat_video.py
+++ b/longcat_video/pipeline_longcat_video.py
@@ -157,34 +157,45 @@ class LongCatVideoPipeline:
         prompt = [prompt] if isinstance(prompt, str) else prompt
         batch_size = len(prompt)
 
-        prompt_embeds, prompt_attention_mask = self._get_t5_prompt_embeds(
-            prompt=prompt,
-            num_videos_per_prompt=num_videos_per_prompt,
-            max_sequence_length=max_sequence_length,
-            device=device,
-            dtype=dtype,
-        )
-
-        if do_classifier_free_guidance:
-            negative_prompt = negative_prompt or ""
-            negative_prompt = batch_size * [negative_prompt] if isinstance(negative_prompt, str) else negative_prompt
-
-            if prompt is not None and type(prompt) is not type(negative_prompt):
-                raise TypeError(
-                    f"`negative_prompt` should be the same type to `prompt`, but got {type(negative_prompt)} !="
-                    f" {type(prompt)}."
-                )
+        target_device = device if device is not None else self.device
+        if self.text_encoder is not None:
+            self.text_encoder = self.text_encoder.to(target_device)
 
-            negative_prompt_embeds, negative_prompt_attention_mask = self._get_t5_prompt_embeds(
-                prompt=negative_prompt,
+        try:
+            prompt_embeds, prompt_attention_mask = self._get_t5_prompt_embeds(
+                prompt=prompt,
                 num_videos_per_prompt=num_videos_per_prompt,
                 max_sequence_length=max_sequence_length,
-                device=device,
+                device=target_device,
                 dtype=dtype,
             )
-        else:
-            negative_prompt_embeds = None
-            negative_prompt_attention_mask = None
+
+            if do_classifier_free_guidance:
+                negative_prompt = negative_prompt or ""
+                negative_prompt = batch_size * [negative_prompt] if isinstance(negative_prompt, str) else negative_prompt
+
+                if prompt is not None and type(prompt) is not type(negative_prompt):
+                    raise TypeError(
+                        f"`negative_prompt` should be the same type to `prompt`, but got {type(negative_prompt)} !="
+                        f" {type(prompt)}."
+                    )
+
+                negative_prompt_embeds, negative_prompt_attention_mask = self._get_t5_prompt_embeds(
+                    prompt=negative_prompt,
+                    num_videos_per_prompt=num_videos_per_prompt,
+                    max_sequence_length=max_sequence_length,
+                    device=target_device,
+                    dtype=dtype,
+                )
+            else:
+                negative_prompt_embeds = None
+                negative_prompt_attention_mask = None
+        finally:
+            if self.text_encoder is not None:
+                self.text_encoder = self.text_encoder.to("cpu")
+            gc.collect()
+            if torch.cuda.is_available():
+                torch_gc()
             
         return prompt_embeds, prompt_attention_mask, negative_prompt_embeds, negative_prompt_attention_mask
 
@@ -1354,9 +1365,11 @@ class LongCatVideoPipeline:
                 for lora_key, lora_network in self.dit.lora_dict.items():
                     for lora in lora_network.loras:
                         lora.to(device, non_blocking=True)
-        if self.text_encoder is not None:
-            self.text_encoder = self.text_encoder.to(device, non_blocking=True)
         if self.vae is not None:
             self.vae = self.vae.to(device, non_blocking=True)
+        if self.text_encoder is not None:
+            self.text_encoder = self.text_encoder.to("cpu")
+            if torch.cuda.is_available():
+                torch_gc()
         return self
     
```

---

## 3. Behavior Summary: What Changed vs. Did Not Change

### What changed
1. **`LongCatVideoPipeline.to(device)` (`longcat_video/pipeline_longcat_video.py:1351-1375`):**
   - After moving `self.dit` (plus any loaded LoRAs) and `self.vae` to `device`, `self.text_encoder` is parked on `"cpu"` synchronously instead of being moved to GPU, and `torch_gc()` is called when CUDA is available.
   - A freshly built pipeline no longer holds the ~11 GB `UMT5EncoderModel` on GPU before the first encode (and avoids an unnecessary CPU -> GPU -> CPU copy when `text_encoder` was already loaded on CPU).
   - If `to("cpu")` is called, parking `self.text_encoder` to `"cpu"` is a no-op and produces identical CPU placement.
2. **`LongCatVideoPipeline.encode_prompt(...)` (`longcat_video/pipeline_longcat_video.py:126-200`):**
   - At entry, resolves `target_device = device if device is not None else self.device` and moves `self.text_encoder` to `target_device`.
   - Wraps the positive (and optional negative CFG) `_get_t5_prompt_embeds` calls in a `try ... finally` block.
   - In `finally` (before returning, and even if an exception occurs), synchronously moves `self.text_encoder` back to `"cpu"`, calls `gc.collect()`, and calls `torch_gc()` (`torch.cuda.empty_cache()` + `torch.cuda.ipc_collect()`) when CUDA is available.
   - Because `generate_t2v`, `generate_i2v`, `generate_vc`, and `generate_refine` all encode through `encode_prompt`, all four automatically unpark `self.text_encoder` for encoding and park it back to CPU before denoising — including multi-segment `generate_vc` loops where each segment re-encodes.

### What did NOT change
1. **Returned tensors from `encode_prompt`:** `prompt_embeds`, `prompt_attention_mask`, `negative_prompt_embeds`, and `negative_prompt_attention_mask` have the exact same values, dtypes, and GPU device (`target_device`) as before — they remain on GPU for the denoising loop.
2. **Encoder object lifetime & config access:** `self.text_encoder` is never deleted or set to `None`; `self.text_encoder.config.d_model` (read in `_cache_clean_latents` and CP rank > 0 branches) remains intact and accessible while parked on CPU.
3. **Method signatures & public API:** No method signatures, arguments, defaults, or return types were changed anywhere in `LongCatVideoPipeline`.
4. **DiT, VAE, LoRAs, and scheduler:** Untouched; `dit` (and its LoRAs) and `vae` still move to `device` in `to(device)` and run identically during denoising and decoding.
5. **KV-cache behavior:** Untouched (`_cache_clean_latents`, `kv_cache_dict`, and the dead `_clear_cache()` from Mission 002 were left out of scope as instructed).
6. **All other files in the repository:** Untouched — no changes to model loading, demo scripts (`run_demo_*.py`, `run_streamlit.py`), avatar pipeline (`pipeline_longcat_video_avatar.py`), or any modules under `longcat_video/modules/`.
