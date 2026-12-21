# Mission 005 Report — KV-Cache Cleanup Between Chained Pieces

- **Date:** 2026-12-20
- **Branch:** `dayday/bridge-setup`
- **Code commit:** `4a58992b2fcf1cf79db270d4bb9017a4a219b1c3` (Author & Committer: `Reggie G. Wilson <thehouseofwilson2704@gmail.com>`)
- **Code files modified:** 1 file only — `longcat_video/pipeline_longcat_video.py`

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
index 7b66f81..e05d681 100644
--- a/longcat_video/pipeline_longcat_video.py
+++ b/longcat_video/pipeline_longcat_video.py
@@ -1030,67 +1030,71 @@ class LongCatVideoPipeline:
         if context_parallel_util.get_cp_size() > 1:
             torch.distributed.barrier(group=context_parallel_util.get_cp_group())
 
-        if use_kv_cache:
-            cond_latents = latents[:, :, :num_cond_latents]
-            self._cache_clean_latents(cond_latents, max_sequence_length, offload_kv_cache=offload_kv_cache, device=self.device, dtype=dit_dtype)
-            kv_cache_dict = self._get_kv_cache_dict()
-            latents = latents[:, :, num_cond_latents:]
-        else:
-            kv_cache_dict = {}
-
-        with tqdm(total=len(timesteps), desc="Denoising") as progress_bar:
-            for i, t in enumerate(timesteps):
-                if self.interrupt:
-                    continue
-
-                self._current_timestep = t
-
-                latent_model_input = torch.cat([latents] * 2) if self.do_classifier_free_guidance else latents
-                latent_model_input = latent_model_input.to(dit_dtype)
-
-                timestep = t.expand(latent_model_input.shape[0]).to(dit_dtype)
-                timestep = timestep.unsqueeze(-1).repeat(1, latent_model_input.shape[2])
-                if not use_kv_cache:
-                    timestep[:, :num_cond_latents] = 0
-
-                noise_pred = self.dit(
-                    hidden_states=latent_model_input,
-                    timestep=timestep,
-                    encoder_hidden_states=prompt_embeds,
-                    encoder_attention_mask=prompt_attention_mask,
-                    num_cond_latents=num_cond_latents,
-                    kv_cache_dict=kv_cache_dict
-                )
+        kv_cache_dict = {}
+        try:
+            if use_kv_cache:
+                cond_latents = latents[:, :, :num_cond_latents]
+                self._cache_clean_latents(cond_latents, max_sequence_length, offload_kv_cache=offload_kv_cache, device=self.device, dtype=dit_dtype)
+                kv_cache_dict = self._get_kv_cache_dict()
+                latents = latents[:, :, num_cond_latents:]
+
+            with tqdm(total=len(timesteps), desc="Denoising") as progress_bar:
+                for i, t in enumerate(timesteps):
+                    if self.interrupt:
+                        continue
+
+                    self._current_timestep = t
+
+                    latent_model_input = torch.cat([latents] * 2) if self.do_classifier_free_guidance else latents
+                    latent_model_input = latent_model_input.to(dit_dtype)
+
+                    timestep = t.expand(latent_model_input.shape[0]).to(dit_dtype)
+                    timestep = timestep.unsqueeze(-1).repeat(1, latent_model_input.shape[2])
+                    if not use_kv_cache:
+                        timestep[:, :num_cond_latents] = 0
+
+                    noise_pred = self.dit(
+                        hidden_states=latent_model_input,
+                        timestep=timestep,
+                        encoder_hidden_states=prompt_embeds,
+                        encoder_attention_mask=prompt_attention_mask,
+                        num_cond_latents=num_cond_latents,
+                        kv_cache_dict=kv_cache_dict
+                    )
 
-                if self.do_classifier_free_guidance:
-                    noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
+                    if self.do_classifier_free_guidance:
+                        noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
+                        
+                        B = noise_pred_cond.shape[0]
+                        positive = noise_pred_cond.reshape(B, -1)
+                        negative = noise_pred_uncond.reshape(B, -1)
+                        # Calculate the optimized scale
+                        st_star = self.optimized_scale(positive, negative)
+                        # Reshape for broadcasting
+                        st_star = st_star.view(B, 1, 1, 1)
+                        # print(f'step i: {i} --> scale: {st_star}')
+
+                        noise_pred = noise_pred_uncond * st_star + guidance_scale * (noise_pred_cond - noise_pred_uncond * st_star)
                     
-                    B = noise_pred_cond.shape[0]
-                    positive = noise_pred_cond.reshape(B, -1)
-                    negative = noise_pred_uncond.reshape(B, -1)
-                    # Calculate the optimized scale
-                    st_star = self.optimized_scale(positive, negative)
-                    # Reshape for broadcasting
-                    st_star = st_star.view(B, 1, 1, 1)
-                    # print(f'step i: {i} --> scale: {st_star}')
-
-                    noise_pred = noise_pred_uncond * st_star + guidance_scale * (noise_pred_cond - noise_pred_uncond * st_star)
+                    # negate for scheduler compatibility
+                    noise_pred = -noise_pred
+
+                    # compute the previous noisy sample x_t -> x_t-1
+                    if use_kv_cache:
+                        latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
+                    else:
+                        latents[:, :, num_cond_latents:] = self.scheduler.step(noise_pred[:, :, num_cond_latents:], t, latents[:, :, num_cond_latents:], return_dict=False)[0]
+
+                    # call the callback, if provided
+                    if i == len(timesteps) - 1 or (i + 1) % self.scheduler.order == 0:
+                        progress_bar.update()
                 
-                # negate for scheduler compatibility
-                noise_pred = -noise_pred
-
-                # compute the previous noisy sample x_t -> x_t-1
                 if use_kv_cache:
-                    latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
-                else:
-                    latents[:, :, num_cond_latents:] = self.scheduler.step(noise_pred[:, :, num_cond_latents:], t, latents[:, :, num_cond_latents:], return_dict=False)[0]
-
-                # call the callback, if provided
-                if i == len(timesteps) - 1 or (i + 1) % self.scheduler.order == 0:
-                    progress_bar.update()
-            
+                    latents = torch.cat([cond_latents, latents], dim=2)
+        finally:
+            kv_cache_dict = None
             if use_kv_cache:
-                latents = torch.cat([cond_latents, latents], dim=2)
+                self._clear_cache()
 
         self._current_timestep = None
 
```

---

## 3. Where the Cache Is Cleared & Proof That It Is Dead

### Method touched: `LongCatVideoPipeline.generate_vc` (`longcat_video/pipeline_longcat_video.py:848-1109`)
- **Cleanup point:** In a `finally:` block (`lines 1094-1097`) wrapping the KV-cache creation (`lines 1035-1039`) and the entire denoising loop (`lines 1041-1093`), executing immediately after `latents = torch.cat([cond_latents, latents], dim=2)` (`line 1093`) — **before** VAE decode (`lines 1101-1105`) and before returning `output_video` (`line 1109`).
- **Proof that `self.kv_cache_dict` is 100% dead after line 1093:**
  1. **Inside `generate_vc`:** `kv_cache_dict` is created at `line 1037` (via `self._cache_clean_latents` -> `self._update_kv_cache_dict` at `line 339`) and read exclusively inside `self.dit(..., kv_cache_dict=kv_cache_dict)` at `line 1063`. Neither `self.dit` (`longcat_video/modules/longcat_video_dit.py:90-92, 280-370`) nor `Attention.forward_with_kv_cache` (`longcat_video/modules/attention.py:149-181`) stores a reference to `kv_cache_dict` on any module. Nothing in `lines 1099-1109` (`_current_timestep = None`, `vae.decode`, `postprocess_video`, `return output_video`) reads `kv_cache_dict` or `self.kv_cache_dict`.
  2. **Across calls / outside `generate_vc`:** No other method on `LongCatVideoPipeline` and no caller script in the repository (`run_demo_*.py`, `run_streamlit.py`) ever reads `self.kv_cache_dict` or calls `self._get_kv_cache_dict()`.
  3. **On the next chained `generate_vc` call:** When `use_kv_cache=True`, `line 1037` unconditionally recomputes and overwrites `self.kv_cache_dict` from the new segment's `cond_latents`. The previous segment's cache is never reused.
- **Why `kv_cache_dict = None` is needed before `self._clear_cache()`:**
  - The existing `_clear_cache()` (`lines 358-361`) sets `self.kv_cache_dict = None`, runs `gc.collect()`, and runs `torch.cuda.empty_cache()` — it does the right thing and was left untouched.
  - However, `generate_vc` binds a **second (local) reference** `kv_cache_dict = self._get_kv_cache_dict()` at `line 1038`. Calling `self._clear_cache()` without first dropping the local `kv_cache_dict` variable would leave the 48-layer dict strongly referenced by the `generate_vc` stack frame during `gc.collect()` and `torch.cuda.empty_cache()`, preventing immediate VRAM reclamation (including during `self.vae.decode`).
  - Setting `kv_cache_dict = None` right before `self._clear_cache()` ensures the final reference is dropped before GC + `empty_cache()`, reclaiming VRAM both before VAE decode and before the next chained segment's `encode_prompt` unparks the text encoder.
  - Using `try ... finally` guarantees the cache is also freed if an exception occurs mid-denoising.

---

## 4. Audit of Other Methods & Items Deliberately Left Alone

| Item | Status | Reason |
|---|---|---|
| `generate_t2v` (`pipeline_longcat_video.py:413-620`) | **Left untouched** | Does not use KV caching (`_cache_clean_latents` / `self.kv_cache_dict` are never created or read). Only stores scalar state (`_guidance_scale`, `_attention_kwargs`, `_current_timestep`, `_interrupt`), with `_current_timestep` already reset to `None` at `line 610`. |
| `generate_i2v` (`pipeline_longcat_video.py:624-844`) | **Left untouched** | Does not use KV caching; same scalar state only (`_current_timestep` reset to `None` at `line 834`). |
| `generate_refine` (`pipeline_longcat_video.py:1113-1352`) | **Left untouched** | Does not use KV caching; same scalar state only (`_current_timestep` reset to `None` at `line 1341`) and already frees its temporary upsampled video tensors (`del video_DOWN, video_UP, stage1_video; torch_gc()` at `lines 1275-1276`). |
| `_clear_cache()` (`pipeline_longcat_video.py:358-361`) | **Left untouched** | Existing implementation (`self.kv_cache_dict = None`, `gc.collect()`, `torch.cuda.empty_cache()`) is correct once the local `kv_cache_dict` reference in `generate_vc` is dropped before calling it. |
| `AutoencoderKLWan` (VAE) | **Left untouched** | Out of scope per mission rules; verified read-only that `AutoencoderKLWan._encode` and `_decode` (`autoencoder_kl_wan.py:1206,1227,1265,1282`) already call `self.clear_cache()` on entry and exit. |
| Mission 003 text-encoder parking (`encode_prompt`, `to`) | **Left untouched** | Explicitly out of scope per Mission 005 rule 4. |
| Model loading, DiT, demo scripts, avatar pipeline | **Left untouched** | Explicitly out of scope per Mission 005 rule 4. *(Note: `pipeline_longcat_video_avatar.py` has the same dead `_clear_cache()` pattern, intentionally untouched per scope.)* |
