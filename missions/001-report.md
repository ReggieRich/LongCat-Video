# Mission 001 Report — Fork Verification & Machine Inventory

- **Date:** 2026-12-20
- **Branch created for this report:** `dayday/bridge-setup` (branched from `main`)
- **Code changes:** None (report only)

## 1. Repository Verification

- **Repository (`origin`):** `https://github.com/ReggieRich/LongCat-Video.git` (fetch and push)
- **Verified base branch:** `main`
- **Working tree status (at verification):** Clean (no modified, staged, or untracked files)
- **HEAD commit hash:** `58eb336edc5c8c63389838727e40b8c18434e54e`
- **HEAD commit message:** `Merge pull request #156 from meituan-longcat/dev/lcavatar_v1d6` (`2026-11-15 10:57:51 +0800`)

## 2. Repository Layout

### Top-level files and directories

- `.gitignore`
- `LICENSE`
- `README.md`
- `assets/`
- `longcat_video/`
- `requirements.txt`
- `requirements_avatar.txt`
- `run_demo_avatar_multi_audio_to_video.py`
- `run_demo_avatar_single_audio_to_video.py`
- `run_demo_image_to_video.py`
- `run_demo_interactive_video.py`
- `run_demo_long_video.py`
- `run_demo_text_to_video.py`
- `run_demo_video_continuation.py`
- `run_streamlit.py`

### Contents of `longcat_video/`

```text
longcat_video/
├── audio_process/
│   ├── __init__.py
│   ├── torch_utils.py
│   ├── vocal_separator.py
│   └── wav2vec2.py
├── block_sparse_attention/
│   ├── bsa_interface.py
│   ├── common.py
│   ├── communicate.py
│   └── flash_attn_bsa_varlen_mask.py
├── context_parallel/
│   ├── context_parallel_util.py
│   └── ulysses_wrapper.py
├── modules/
│   ├── __init__.py
│   ├── attention.py
│   ├── autoencoder_kl_wan.py
│   ├── avatar/
│   │   ├── attention.py
│   │   ├── blocks.py
│   │   ├── longcat_video_dit_avatar.py
│   │   └── rope_3d.py
│   ├── blocks.py
│   ├── longcat_video_dit.py
│   ├── lora_utils.py
│   ├── quantization.py
│   ├── rope_3d.py
│   └── scheduling_flow_match_euler_discrete.py
├── pipeline_longcat_video.py
├── pipeline_longcat_video_avatar.py
└── utils/
    ├── bukcet_config.py
    └── prompt_enhancer.py
```

## 3. Machine Inventory (WSL2)

- **GPU:** None (`nvidia-smi` not found in `PATH` or `/usr/lib/wsl/lib/nvidia-smi`; no `/dev/nvidia*` devices; `/dev/dxg` is present only as the standard WSL2 paravirtualized device stub).
- **CPU:** `Intel(R) Core(TM) 3 N350` (`x86_64`, 1 socket, 8 cores, 1 thread per core, 8 online logical CPUs).
- **RAM / WSL Memory Limit:**
  - **WSL2 allocated RAM (`MemTotal`):** `3.7 GiB` (`3,849,896 kB`; `2.9 GiB` available at inspection time)
  - **WSL2 swap:** `1.0 GiB` (`0 B` used)
  - **Cgroup `memory.max`:** `max` (no additional inner cgroup cap; effective WSL2 memory limit is `3.7 GiB` RAM + `1.0 GiB` swap)
  - *Note:* Total Windows host physical RAM is not directly exposed inside WSL2 without Windows interop (WSL2 defaults to 50% of host RAM unless overridden in `.wslconfig`).
- **Free Disk (filesystem holding `/home/texas/LongCat-Video`):** `/dev/sdd` — `944G` available of `1007G` total (`12G` used, `2%`).
- **OS / Kernel:** Ubuntu 26.04.1 LTS (Resolute Raccoon), `6.18.58.1-microsoft-standard-WSL2`.

## 4. Python Environment in WSL

- **`python3`:** `Python 3.14.4` (`/usr/bin/python3` -> `/usr/bin/python3.14`)
- **`pip`:** `pip 25.1.1` (`/usr/lib/python3/dist-packages/pip`, Python 3.14)
- **`python`:** Not installed (use `python3`)
- **Other environment tools (`uv`, `conda`, `mamba`, `virtualenv`):** Not installed in `PATH`
