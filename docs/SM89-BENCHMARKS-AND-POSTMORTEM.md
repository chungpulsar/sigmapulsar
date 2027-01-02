# From Clean Userspace to 243 TFLOPs Direct-to-Silicon `SM_89` in 100% Pure Omega

### Engineering Postmortem, 2×2 Factorial Ablation, Silicon-Verified `SM_89` ISA Reference & `Step 0 → Step 10` + `1.8.0` Benchmark Study

> [!NOTE]
> **Status (`1.8.0`, `d62e316`):** **`omc 2.1.7`** · **`14/14` auto-built static ELFs + `4/4` GPU workers** (`138/138` `src/UNITS.tsv` units, `9` pure leaves) · **`47/47` `spec/REQS.tsv`** (`SPEC_AUDIT_TEST PASS rows=47`) · **`20/20` live RTX 4090 GPU suites + `FP8_LOADER_TEST` `PASS`** (`12/12` `./bin/gpu-bench` `PASS`, `ZERO_XID`) · clean-commit RTX 4090 receipt [`evidence/gpu-gate-d62e316.14f6f29fb2b7.tsv`](../evidence/gpu-gate-d62e316.14f6f29fb2b7.tsv) (`dirty=0`, `9/9` runnable `PASS`, `08_f3_lora` `BLOCKED_HARDWARE`, `ZERO_XID`).
>
> **Scope:** Complete chronological engineering record on `NVIDIA GeForce RTX 4090` (`sm_89`) from clean userspace baseline (`8541b09`) → zero `libvulkan.so.1` & external audio (`eafab26`) → zero-userspace static `sm_89` ELFs (`105686a` / `7174a55`, `0.8.0`) → tuned FP32 SASS compiler & zero-bank-conflict GEMM (`d1b7aaf`) → **historical `Step 0 → Step 10` direct `SM_89` kernel/compiler ablation (`f705ae0 → 20b4dad`, `0.8.0 → 1.1.0`) unlocking `HMMA.16816.F32.BF16` + `LDSM.16.{M88,MT88}.4` Tensor Cores, Tiled FlashAttention-2, and Tensor-Core VAEs** → **`1.2.0–1.8.0` modularization, 1-cycle `HMMA.16816.F16.F16` (`243.04 TF` GEMM + `60.7–62.2 dB` VAE), Tensor-Core `HMMA FP8` (`85.92 TF`) & `NVFP4` (`72.49 TF`), `HMMA` `O(N)` FlashAttention-2, dual-engine `Stream-DMA` overlap, and `spv_ir.om` across all `4/4` non-`sm89` vendor backends (`effb2e1`)**.
>
> **Hardware Contract:** Single qualified target — Linux x86-64 on one `NVIDIA GeForce RTX 4090` (`24564 MiB` GDDR6X, Ada Lovelace `sm_89`). Direct backends for `sm_86`, `sm_120`, AMD RDNA 3/4, Intel Arc Xe2, and Apple Silicon AGX are host-verified (`PASS`) and remain `BLOCKED_HARDWARE` on live non-4090 silicon (`NOT_RUN` where unexercised).

---

## 1. Executive Summary

Starting from a clean two-model studio (`flux3-klein` `Q8_0` + `ltx25-22b` `Q6_K`) linked against standard Linux userspace libraries (`libvulkan.so.1`, NVIDIA Vulkan ICD `libGLX_nvidia.so`/`libnvidia-glcore.so`, transitive `libc`/`libm`/`libpthread`/`libX11`/`libxcb`/`ld-linux-x86-64.so.2`, and external audio binaries `pw-play`/`aplay`), we eliminated userspace shared libraries and external tools across `./build`, all **`14/14` auto-built static ELFs**, and **`2/2` direct-to-silicon `sm_89` workers** (`not a dynamic executable`; plus `2` opt-in Vulkan 1.1 bridge workers for `--backend vk`, making `4/4` GPU workers total) and modularized the direct-to-silicon Ada Lovelace (`sm_89`) NVRM/UVM/GPFIFO/QMDv3.00 runtime + optimizing SPIR-V 1.3 → 128-bit `SM_89` SASS compiler into **100% Pure Omega** modules under `src/gpu/` ([`nvrm_ctx.om`](../src/gpu/nvrm_ctx.om), [`sm89_enc.om`](../src/gpu/sm89_enc.om), [`sm89_regalloc.om`](../src/gpu/sm89_regalloc.om), [`sm89_sched.om`](../src/gpu/sm89_sched.om), [`spv_sm89_cc.om`](../src/gpu/spv_sm89_cc.om), [`qmd_v3.om`](../src/gpu/qmd_v3.om), [`spv_flash_attn.om`](../src/gpu/spv_flash_attn.om), [`spv_fp8.om`](../src/gpu/spv_fp8.om), [`spv_nvfp4.om`](../src/gpu/spv_nvfp4.om), [`spv_dit_ops.om`](../src/gpu/spv_dit_ops.om), [`stream_dma.om`](../src/gpu/stream_dma.om), [`fp8_loader.om`](../src/gpu/fp8_loader.om), [`nvfp4_loader.om`](../src/gpu/nvfp4_loader.om); `~4 ms` total in-memory compile time across all ~35 GPU kernels; zero C, C++, CUDA, `nvcc`, `ptxas`, `cuBLAS`, Python, `make`, or `.sh`).

### Complete Verified Progression (`Stage 1 ICD` → `0.8.0` → `1.8.0`, RTX 4090, `dirty=0`)

![OmegaPulsar Step 0 to Step 10 Optimization Progression on Stock RTX 4090](bench-progression.svg)

| Stage / Version | Clean Commit | `flux3-klein` `512²` (warm / cold) | `flux3-klein` `1024²` (warm / cold) | `ltx25-22b` `t2v` / `i2v` | Peak Kernel / Energy / Parity | Footprint & Verification |
|---|---|---:|---:|---:|---|---|
| **Stage 1: NVIDIA Vulkan ICD** | `eafab26` | — / `18.43s` | — | — / `155.88s` *(cold)* | Ref `FP32` parity | Dynamic Vulkan ICD + C/X11 |
| **`0.8.0` (Untuned `sm_89`)** | `105686a` / `7174a55` | `22.61s` / `27.33s` | — | — / `172.19s` *(cold)* | `~1.9 TF` · `4.11 kJ` · `59.79 dB` | `0` `.so` (`5/5` static ELFs) |
| **Stage 3 / `S0` (Tuned FP32)** | `d1b7aaf` | `6.85s` / `10.42s` | `48.00s` / — | — / `93.97s` *(cold)* | `6.04 TF` · `2.32 kJ` · `59.99 dB` | `0` `.so` (`5/5` static ELFs) |
| **Step 4 (FP32 4×4 Peak)** | `e886a6a` | `3.48s` / `7.03s` | `25.03s` / — | — / `39.36s` *(cold)* | `28.99 TF` · `59.93 dB` | `0` `.so` (`5/5` static ELFs) |
| **Step 7 (TC GEMM + FA2 + VAE)** | `20b4dad` | `1.02s` / `4.56s` | `3.06s` / — | — / `29.63s` *(cold)* | `143.23 TF` · `0.257 kJ` · `45.93 dB` | `0` `.so`, `0` `make` (`6/6` static) |
| **`1.0.0` (Step 8 Async DMA)** | `2abfac6` (`v1.0.0`) | `2.93s` *(matrix)* | `4.57s` *(matrix)* | `13.84s` / `15.36s` *(matrix)* | Full-VRAM residency · `ZERO_XID` | `9/9` matrix `PASS` |
| **`1.1.0` (Step 9–10 Fusions)** | `cb684fc` (`v1.1.0`) | **`0.66s`** / `3.06s` | **`2.45s`** / `4.58s` | `11.21s` / `12.37s` *(`2.21s` warm)* | **`143.24 TF` (`86.7%`)** · `908.5 GB/s` · `0.257 kJ` | Q1–Q9 audit · `9/9` matrix `PASS` |
| **`1.2.0` (VRAM Tiers + VK)** | `63db666` (`v1.2.0`) | `3.05s` *(matrix)* | `4.56s` *(matrix)* | `19.79s` / `21.11s` *(matrix)* | 8–24 GB VRAM tiers · `--backend vk` | `9/9` matrix `PASS` · multi-arch host |
| **`1.3.0` (Drake's 6 Laws)** | `ec0189d` (`v1.3.0`) | `5.05s` *(cold CLI)* | `6.59s` *(cold CLI)* | `21.95s` / `23.12s` *(cold CLI)* | Clean-room `om-media` + CI gate chain | `6/6` Drake's Laws `PASS` |
| **`1.4.0` (Proposals + JPEG)** | `547857a` (`v1.4.0`) | `5.05s` *(cold CLI)* | `6.59s` *(cold CLI)* | `22.06s` / `23.23s` *(cold CLI)* | UI Accept/Reject · GPU JPEG init | `9/9` matrix `PASS` |
| **`1.5.0` (Live Quant Kernels)** | `1e0b90f` (`v1.5.0`) | `5.12s` *(cold CLI)* | `6.74s` *(cold CLI)* | `22.68s` / `23.78s` *(cold CLI)* | Live FP8, NVFP4, FA2, DiT Ops, Prompt Cache | `6/6` live GPU suites · Kokoro-82M |
| **`1.6.0` (6 `omega-space`)** | `dcd5fb1` / `f844a15` | *(kernel verified)* | *(kernel verified)* | *(kernel verified)* | Embedded 8.3 KB Bezier font · zero-wake UI | `omc 2.1.7` · `8/8` GPU suites · `29/29` REQS |
| **`1.7.0` (Full Live Wiring)** | `b106719` (`f32a40b`) | **`0.66s`** / `5.14s` | **`2.45s`** / `6.84s` | `22.89s` / `23.93s` *(`2.21s` warm)* | **HMMA FA2 `19.3×` (`75 µs`) · E2E FP8/NVFP4 (`52/53 µs`) · Stream-DMA `1.28×` (`0 ULP`)** | `14/14` static ELFs + `4/4` workers · `13/13` GPU suites + `FP8_LOADER_TEST` · `38/38` REQS · `137/137` units |
| **`1.8.0` (HMMA F16/FP8/NVFP4 + VAE + DMA)** | `d62e316` | **`0.66s`** / `5.11s` | **`2.45s`** / `6.75s` | `22.66s` / `24.05s` *(`2.21s` warm)* | **`243.04 TF` FP16 HMMA · `143.24 TF` BF16→FP32 · `85.92 TF` FP8 · `72.49 TF` NVFP4 · VAE `1.15–1.27×` (`60.7–62.2 dB`)** | **`14/14` static ELFs + `4/4` workers · `20/20` GPU suites + `FP8_LOADER_TEST` · `12/12` `gpu-bench` · `47/47` REQS · `138/138` units** |

> *(Note on matrix timing methodology: `1.0.0–1.2.0` matrix rows measured warm/cached model load inside `gpu_receipt`; starting at `1.3.0` (`ec0189d`), `gpu_receipt` isolated every case in a fresh cold CLI invocation with full disk weight load + prompt encode, adding ~2s cold load to `flux3-klein` and ~9s to `ltx25-22b`. Warm `--daemon` inference remains **`0.66s`** for `flux3-klein 512²` (`34.3×` vs `0.8.0`), **`2.45s`** for `1024²` (`19.6×` vs S0), and **`2.21s`** for `ltx25-22b` (`77.9×` vs `0.8.0`).)*

> [!IMPORTANT]
> **Fair Attribution & Precision Honesty:**
> 1. **Stage 3 (`d1b7aaf`) vs NVIDIA ICD (`eafab26`):** The initial `1.70×` speedup (`18.43s → 10.86s`) combined our `SM_89` compiler optimizations with `+1` shared-memory stride padding. The 2×2 factorial ablation (**Section 7.1**) isolates pure compiler gain on identical padded shaders as **`2.06×` DiT step (`3.19s → 1.54s`)**, **`2.36×` `Q8_0`**, and **`2.82×` `AttnHd128`**.
> 2. **FP32 SIMT Parity vs `BF16`-Input Tensor Core Parity:** **Steps 0–4** compute all GEMMs and attention in `FP32×FP32 → FP32` (`PSNR 59.93–59.99 dB`, `max_diff 3–4/255`). **Steps 5–7** convert matrix inputs to `BF16` for hardware `HMMA.16816.F32.BF16` (`FP32` accumulation), yielding **`45.93–46.33 dB` PSNR** (`MAE 0.438–0.549/255`, zero FP16 overflow risk) — explicitly tracked at every step.

---

## 2. Environment, Methodology, FLOPs Formulas & Reproduction

| Component | Specification |
|---|---|
| **OS / Kernel** | Linux x86-64 (`7.3`, `SMP PREEMPT_DYNAMIC`) |
| **CPU / Host RAM** | 24-thread x86-64 desktop CPU (`PL1 125 W / PL2 156 W`) · `64 GiB` DDR5 RAM |
| **GPU** | `NVIDIA GeForce RTX 4090` (`24 GiB` GDDR6X, `450.00 W` stock TGP, `128` SMs, `512` 4th-gen Tensor Cores, `82.6 TF` FP32 CUDA roof, **`165.15 TF` consumer `AD102` FP32-accum `HMMA` roof** at `2520 MHz` / `~179 TF` at `2730 MHz` boost) |
| **Kernel Driver** | NVIDIA Open Kernel Module `620.85.02` (`/dev/nvidiactl`, `/dev/nvidia0`, `/dev/nvidia-uvm`) |
| **Compiler Provenance** | Current toolchain pin in [release/CURRENT.tsv](../release/CURRENT.tsv): Pure Omega **`omc` `2.1.7`** (`sha256: e0589639a33a7f3abefa8d7de56f1b1ae548695a33b21530be8d82e488907ec9`, built from source). Historical Section 7.2–7.6 (`Step 0 → Step 7`) benchmarks used `omc` `2.1.2` (`db88a7b3...`); all `1.8.0` ELFs, tests, and GPU suites build and pass on `omc 2.1.7`. |
| **FLUX.3 Klein Weights** | `flux3-image-klein-Q8_0.gguf` (`5.8 GiB`) · `Qwen3VL-4B-Instruct-Q8_0.gguf` (`4.0 GiB`) · `flux2-vae.safetensors` (`321 MiB`) |
| **LTX-2.5 22B Weights** | `ltx-2.5-22b-distilled-Q6_K.gguf` (`17 GiB`) · `gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf` (`15 GiB`) · `ltx-2.5-video-vae-conv-bf16.safetensors` (`1.4 GiB`) · `ltx-2.5-audio-vae-bf16.safetensors` (`348 MiB`) |

### Measurement Methodology & Exact FLOPs Formulas

All Step `0–7` benchmarks and `PSNR` comparisons were executed using **100% Pure-Omega static ELF harnesses** (zero Python, zero C, zero libc) on clean commits (`dirty=0`), audited with `journalctl -k` for `ZERO_XID`:
- **GEMM Throughput (`Q8_0`, `Q6_K`, `K0_BF16`):** $\text{TFLOPs} = \frac{2 \cdot M \cdot N \cdot K \cdot \text{iters}}{t_{\mu s} \cdot 10^6}$ (strictly standard `2·M·N·K` multiply-accumulate ops; dequantization, `FP32→BF16` packing, and SMEM swizzle ops are **not** inflated into FLOPs).
- **Attention Throughput (`AttnHd128`):** $\text{TFLOPs} = \frac{4 \cdot H \cdot T^2 \cdot D \cdot \text{layers}}{t_{\mu s} \cdot 10^6}$ (`2·H·T²·D` for $QK^T$ + `2·H·T²·D` for $PV$; softmax `exp2`/reduce ops excluded).
- **Clock Stabilization:** Standalone microbenchmarks issue a pre-timing warmup loop (`500 → 2,500` dispatches as kernels sped up `13×`) to guarantee steady-state `P0` boost clocks (`2,715–2,745 MHz`) before the first timed dispatch (see Postmortem `#14`).
- **Energy Integration:** Sampled via `nvidia-smi --query-gpu=power.draw,clocks.gr,temperature.gpu,clocks_throttle_reasons.active` at `150 ms` intervals across each warm window: $E_{\text{kJ/img}} = \frac{1}{N_{\text{imgs}}} \sum P_i \Delta t_i / 1000$.

### Exact Reproduction Commands (`1.8.0` / `effb2e1`)

```bash
# 1. Verify pinned omc 2.1.7 compiler & bootstrap Pure-Omega build coordinator (zero make, zero .sh)
echo "e0589639a33a7f3abefa8d7de56f1b1ae548695a33b21530be8d82e488907ec9  omc-x86_64" | sha256sum -c
./omc-x86_64 --target x86linux --out build < build.om && chmod 0755 build

# 2. Full 1.8.0 verification, receipt audit, release gate, host/GPU suites & live kernel microbenchmarks
./build check && ./build receipts && ./build release-gate && ./build test && ./build gpu-workers && ./build vk-workers && ./build test-gpu && ./bin/gpu-bench

# 3. Verify zero userspace shared libraries across ./build, all 14 auto-built ELFs, and both direct sm_89 workers
for b in build omegapulsar omegapulsar-ui omegapulsar-drm omegapulsar-rec \
  bin/spv2mp4 bin/om-media bin/gpu-bench bin/tts-synth bin/pulsar-doctor \
  bin/sbom-gen bin/pack-tar bin/propose-edit bin/auto-tune bin/vlm-critic \
  bin/omega-flux3-worker bin/omega-ltx25-worker; do ldd "$b"; done

# 4. FLUX.3 Klein 512x512 & 1024x1024 4-step (cold CLI; use --daemon or interactive REPL for warm VRAM)
./omegapulsar --model flux3-klein --size 512x512 --steps 4 --seed 42 \
  "a glowing crystal prism on dark obsidian, studio lighting"
./omegapulsar --model flux3-klein --size 1024x1024 --steps 4 --seed 42 \
  "a glowing crystal prism on dark obsidian, studio lighting"

# 5. LTX-2.5 22B 512x512 9-frame I2V 8-step + MP4 verification
./omegapulsar --model ltx25-22b --init out/0409.png --size 512x512 --frames 9 --steps 8 --seed 42 \
  "slow cinematic orbit around a glowing crystal prism on dark obsidian, subtle light refractions, studio lighting"
./bin/spv2mp4 out/0415.spv out/0415.mp4 && ./bin/spv2mp4 --verify out/0415.mp4
```

---

## 3. Chronological Userspace Elimination & Direct-to-Silicon `SM_89` Stack

```mermaid
flowchart LR
    S0["Stage 0: Clean Userspace<br/>(8541b09)<br/>pw-play/aplay + libvulkan.so.1 +<br/>NVIDIA ICD + C/X11 + Makefile"]
    S1["Stage 1: Zero Loader &amp; Audio<br/>(eafab26)<br/>Pure-OM ALSA/Pulse WAV +<br/>Direct 2-sym ICD loader"]
    S2["Stage 2: Zero Userspace<br/>(105686a · 0.8.0)<br/>Pure-OM NVRM/UVM/QMDv3 +<br/>SPIR-V -&gt; SM_89 SASS<br/>5/5 Static ELFs"]
    S3["Stage 3: Tuned FP32<br/>(d1b7aaf)<br/>6-Bar + List Sched +<br/>4x Unroll + 0 Bank Conflicts"]
    S4["Steps 1-7: Direct TC Silicon<br/>(f705ae0 -&gt; 20b4dad · 784a499)<br/>SHFL + Regalloc + 4x4 + HMMA +<br/>FA2 + TC VAE + Zero Makefile"]

    S0 --> S1 --> S2 --> S3 --> S4
```

### Per-Binary Dependency Audit (`14/14` Auto-Built Static ELFs + `4/4` GPU Workers)

All **`14/14` auto-built binaries** in `./build test` plus `./build` and **`2/2` direct `sm_89` workers** are static Pure-Omega ELFs (`not a dynamic executable`, zero `PT_INTERP`, zero `.so` dependencies). The **`2` opt-in Vulkan 1.1 bridge workers** (`./build vk-workers`, `--backend vk`) intentionally link `libvulkan.so.1` via [`vk_link_std.om`](../src/gpu/vk_link_std.om) for universal fallback:

| Binary | Stage 0 (`8541b09`) | Stage 2 (`0.8.0`) | **Current (`1.8.0` · `effb2e1`)** | Final Size |
|---|---|---|---|---:|
| **`./build`** (`build.om`) | `Makefile` + `./build` (`/bin/sh` workers) | Same | **Static ELF (`not a dynamic executable`)** — 0 `make`, 0 `/bin/sh` | `86 KiB` |
| **`./omegapulsar`** (CLI) | Static ELF (0 libs) | Static ELF (0 libs) | **Static ELF (`not a dynamic executable`)** — `--daemon`, `--check`, `--auto-tune`, `--audio-only` | `143 KiB` |
| **`./omegapulsar-ui`** (Studio) | Static ELF + `execve(pw-play/aplay)` | **Static ELF** — ALSA/PipeWire WAV ([08_canvas_gallery.om](../src/ui/08_canvas_gallery.om)) | **Static ELF (`not a dynamic executable`)** — `05_plat_common.om` + `05b_dirty_tile.om` zero-wake, embedded Bezier font, TTS+mux | `652 KiB` |
| **`./omegapulsar-drm`** (Direct UI) | — | — | **Static ELF (`not a dynamic executable`)** — direct `/dev/dri/card*` + `evdev` + ALSA (`0` sockets) | `670 KiB` |
| **`./omegapulsar-rec`** (Recorder) | — | — | **Static ELF (`not a dynamic executable`)** — offscreen UI + H.264/AAC-LC `.mp4`/`.spv` recorder | `800 KiB` |
| **`./bin/spv2mp4`** (AV Mux) | Static ELF (0 libs) | Static ELF (0 libs) | **Static ELF (`not a dynamic executable`)** — Pure-OM H.264 + FLAC + MP4 ([src/img/10_mp4_av.om](../src/img/10_mp4_av.om)) | `107 KiB` |
| **`./bin/om-media`** (Media CLI) | — | — | **Static ELF (`not a dynamic executable`)** — `encode`, `audio`, `master`, `mix`, `inspect`, `diff`, `grid`, `grade`, `jpg`, `svg2png` | `612 KiB` |
| **`./bin/gpu-bench`** (Benchmarks) | — | — | **Static ELF (`not a dynamic executable`)** — live RTX 4090 `FP8`/`NVFP4`/`FA2`/`DiT Ops` microbenchmarks | `336 KiB` |
| **`./bin/tts-synth`** (Voice TTS) | — | — | **Static ELF (`not a dynamic executable`)** — Pure-OM Kokoro-82M voice synthesis CLI | `51 KiB` |
| **`./bin/pulsar-doctor`** (Doctor) | — | — | **Static ELF (`not a dynamic executable`)** — Pure-OM toolchain/device/manifest health check | `27 KiB` |
| **`./bin/sbom-gen`** (SBOM) | — | — | **Static ELF (`not a dynamic executable`)** — strict SPDX 2.3 SBOM generator | `30 KiB` |
| **`./bin/pack-tar`** (Packer) | — | — | **Static ELF (`not a dynamic executable`)** — deterministic POSIX ustar release packer (`0` `/bin/sh`) | `29 KiB` |
| **`./bin/propose-edit`** (Edit Queue) | — | — | **Static ELF (`not a dynamic executable`)** — masked proposal edit generator for UI queue | `56 KiB` |
| **`./bin/auto-tune`** (Scorer) | — | — | **Static ELF (`not a dynamic executable`)** — closed-loop visual/audio parameter tuner | `65 KiB` |
| **`./bin/vlm-critic`** (Critic) | — | — | **Static ELF (`not a dynamic executable`)** — local quality critic & region-note scorer | `42 KiB` |
| **`./bin/omega-flux3-worker`** | Dynamic ELF (`libvulkan.so.1` + C/X11) | Static ELF (`767 KiB`) | **Static ELF (`not a dynamic executable`)** — direct `/dev/nvidia*` + HMMA FA2 + FP8/NVFP4 + Stream-DMA | `843 KiB` |
| **`./bin/omega-ltx25-worker`** | Dynamic ELF (same as above) | Static ELF (`752 KiB`) | **Static ELF (`not a dynamic executable`)** — direct `/dev/nvidia*` + Q6_K/FP8/NVFP4 + Stream-DMA | `897 KiB` |
| **`./bin/omega-{flux3,ltx25}-vk-worker`** | — | — | **Opt-in Vulkan 1.1 bridge (`libvulkan.so.1`)** — `--backend vk` universal SPIR-V 1.3 fallback (`788 KiB` / `840 KiB`) | `788 / 840 KiB` |

> [!NOTE]
> **Why `libc`, `libm`, `libpthread`, `libX11`, `libxcb`, and `ld-linux-x86-64.so.2` vanished simultaneously at Stage 2:** `omegapulsar`, `omegapulsar-ui` (native Pure-Omega Wayland `wl_shm` + UNIX socket client), and `bin/spv2mp4` were already zero-libc static ELFs. Dynamic C/X11 libraries entered the process tree *only* transitively via `libGLX_nvidia.so.0` on the two GPU workers. Replacing the Vulkan ICD with direct Linux `ioctl`/`mmap` submission (originally in `src/gpu/vk_rt.om`, now modularized across [`nvrm_ctx.om`](../src/gpu/nvrm_ctx.om) and [`qmd_v3.om`](../src/gpu/qmd_v3.om)) removed `PT_INTERP` and every `DT_NEEDED` entry across the entire native stack.

### Direct-to-Silicon Ada `SM_89` Kernel-Boundary Contract (`src/gpu/` Modular Stack)

In `1.0.0–1.7.0`, the original `src/gpu/vk_rt.om` monolith (`5,967` LOC) was refactored into clean single-responsibility `src/gpu/` units: [`nvrm_ctx.om`](../src/gpu/nvrm_ctx.om) (`750` LOC), [`sm89_enc.om`](../src/gpu/sm89_enc.om) (`858` LOC), [`sm89_regalloc.om`](../src/gpu/sm89_regalloc.om) (`469` LOC), [`sm89_sched.om`](../src/gpu/sm89_sched.om) (`892` LOC), [`spv_sm89_cc.om`](../src/gpu/spv_sm89_cc.om) (`2,564` LOC), [`qmd_v3.om`](../src/gpu/qmd_v3.om) (`787` LOC), [`spv_flash_attn.om`](../src/gpu/spv_flash_attn.om) (`1,188` LOC), [`spv_fp8.om`](../src/gpu/spv_fp8.om) (`189` LOC), [`spv_nvfp4.om`](../src/gpu/spv_nvfp4.om) (`290` LOC), [`spv_dit_ops.om`](../src/gpu/spv_dit_ops.om) (`488` LOC), [`stream_dma.om`](../src/gpu/stream_dma.om) (`1,027` LOC), [`fp8_loader.om`](../src/gpu/fp8_loader.om) (`768` LOC), and [`nvfp4_loader.om`](../src/gpu/nvfp4_loader.om) (`942` LOC):

1. **NVRM & UVM Bootstrap ([`nvrm_ctx.om`](../src/gpu/nvrm_ctx.om)):** Opens `/dev/nvidiactl`, `/dev/nvidia0`, and `/dev/nvidia-uvm` via raw `ioctl`s; allocates `NV01_ROOT_CLIENT`, `NV01_DEVICE_0`, `NV20_SUBDEVICE_0`, `FERMI_VASPACE_A`, `VOLTA_USERMODE_A` doorbell BAR, and `AMPERE_CHANNEL_GPFIFO_A` (`0xC56F`, 376-byte `NV_CHANNEL_ALLOC_PARAMS` ABI `620.85`); binds Compute subchannel 1 (`ADA_COMPUTE_A = 0xC9C0`) and Copy subchannel 4 (`AMPERE_DMA_COPY_B = 0xC7B5`), plus non-blocking hardware semaphore fence queries for dual-engine Stream-DMA overlap.
2. **VRAM, Coherent Staging & Stream-DMA ([`nvrm_ctx.om`](../src/gpu/nvrm_ctx.om), [`stream_dma.om`](../src/gpu/stream_dma.om), [`fp8_loader.om`](../src/gpu/fp8_loader.om), [`nvfp4_loader.om`](../src/gpu/nvfp4_loader.om)):** Allocates GDDR6X arenas (`WORK`, `WT`, `LORA`) with **2 MiB huge pages** (`pg = 2,097,152`); maps `STAGE` as **CPU-cached coherent SYSMEM** (`NVOS32_ATTR_COHERENCY_CACHED = 0x3a000000`, `mode = 2`, `~5 GB/s`); keeps command/QMD/CB0/code/semaphore rings uncached (`mode = 0`); double-buffers PCIe H2D transfers (`2 × 16 MiB` default) with zero-FP32-expansion `F8_E4M3` and `NVFP4` (`E2M1`+`E4M3`) Safetensors weight loading.
3. **QMDv3.00 Hardware Chaining & Dynamic SMEM Carveout ([`qmd_v3.om`](../src/gpu/qmd_v3.om)):** Packs 512 B CB0 and 256 B `NVC9C0_QMDV03_00` via 2 contiguous `mapwrite` calls; sets `SM_GLOBAL_CACHING_ENABLE` (bit `640`), `REGISTER_COUNT_V = round_up(scMaxReg + 3, 8)` (accounting for Volta/Ada's 2 hidden PC GPRs), dynamic SMEM carveout `sm_cfg` at QMD bits `[567:562]` & `[662:657]` (`9` = `32 KiB`, `17` = `64 KiB`, `26` = `100 KiB` / `99 KiB` usable user SMEM), chains `QMD[0..N-2]` via `DEPENDENT_QMD0` (`0x13` at byte 64, or `vk_cmd_nobar` for independent dispatches), and signals completion on `QMD[N-1]` via `RELEASE0` (`FE_SYSMEMBAR`).
4. **In-Memory SPIR-V 1.3 → 128-Bit `SM_89` SASS Compiler ([`sm89_enc.om`](../src/gpu/sm89_enc.om), [`sm89_regalloc.om`](../src/gpu/sm89_regalloc.om), [`sm89_sched.om`](../src/gpu/sm89_sched.om), [`spv_sm89_cc.om`](../src/gpu/spv_sm89_cc.om), [`spv_flash_attn.om`](../src/gpu/spv_flash_attn.om), [`spv_fp8.om`](../src/gpu/spv_fp8.om), [`spv_nvfp4.om`](../src/gpu/spv_nvfp4.om), [`spv_dit_ops.om`](../src/gpu/spv_dit_ops.om)):** Compiles all ~35 studio kernels + `HMMA` `O(N)` FlashAttention-2, `FP8`, `NVFP4`, and shared DiT ops directly in RAM in **`~4 ms` total** (zero external tools, zero heap allocations inside compiler passes — static `global` tables with `bound N` ceilings and 64-bit `ulong` bitmask DAG scheduling).

---

## 4. Silicon-Verified Ada `SM_89` ISA & Control-Word Reference

Every 128-bit `SM_89` instruction consists of four 32-bit words `(w0, w1, w2, w3)`. All encodings below were verified directly on RTX 4090 silicon (`0 Xid`) in the historical `src/gpu/vk_rt.om` bring-up (`0.8.0`) and modularized across [`sm89_enc.om`](../src/gpu/sm89_enc.om), [`spv_sm89_cc.om`](../src/gpu/spv_sm89_cc.om), and [`spv_asm.om`](../src/gpu/spv_asm.om) (`ext = 200..213`):

### 4.1 64-Bit Scheduler Control Word (`w3` — `sc_sched(delay, wr, rd, wt)`)

| `w3` Bitfield | Purpose | Verified `SM_89` Notes |
|---|---|---|
| `[12:9]` (`delay`, `1..15`) | Fixed issue stall cycles | `1` for independent ops / chained `HMMA`; `5` for ALU/FMA/INT→ISETP/FFMA→SEL; `6` for CB0 & `BAR.SYNC`; `8` for `IMAD.WIDE`; `13` for `ISETP`; `15` (`14 + queue`) for `HMMA → ALU/STG` |
| `[13]` (`yield = 0x2000`) | Warp-scheduler yield hint | Required on `BAR.SYNC`, `BSSY`, `BSYNC` (`0x000fec00`); global yield on arbitrary ops caused `Xid 13` |
| `[16:14]` (`wr_bar`, `0..5`, `7=none`) | Write dependency scoreboard | Partitioned when `scHasHmma=1`: **`bar0..1`** = global `LDG`, **`bar2..3`** = `LDSM`/`MUFU`/`SHFL` |
| `[19:17]` (`rd_bar`, `0..5`, `7=none`) | Read dependency scoreboard | **`bar4..5`** tracks source address/data regs of decoupled ops (`LDG/LDS/STS/STG/LDSM/MUFU`) |
| `[25:20]` (`wt_mask`, 6-bit mask) | Scoreboard wait mask | Bit `b` waits on barrier `b`; `sc_clear_bars` drains before `BAR.SYNC` / branches |
| `[29:26]` (`reuse`, 4-bit mask) | Operand register-cache reuse | Bit `26` (`reuse_a`) enabled on back-to-back `HMMA.16816` sharing `Ra` across dual `Rb` halves |

### 4.2 Silicon-Verified `SM_89` Opcodes Added Across Steps 0–7

| Instruction | `w0` Opcode | Key Word Encodings (`w1`, `w2`) | Verified Ada Latency / Hardware Behavior |
|---|---:|---|---|
| **`BSSY` / `BSYNC`** | `0x7945` / `0x7941` | `w0 \|= (b & 15) << 16`, `w2 = 0x03800000`, `yield=0x2000` | Structured ITS warp reconvergence across divergent `OpSelectionMerge` / `OpLabel` |
| **`BAR.SYNC 0x0`** | `0x7b1d` | `w1=0, w2=0`, `w3 = sc_sched(6, 7, 7, wt) \| 0x2000` | **6-cycle activation threshold** (`d=1..5` races `LDS [RZ+imm]`; `d=6..11` passes `20/20`) |
| **`SHFL.BFLY` (imm)** | `0x7f89` | `w1 = ((c & 0x1fff) << 8) \| ((b & 31) << 21) \| (3 << 26)`, `w2 = 0x000e0000` | Decoupled (`wr_bar`, `rd_bar`); replaces 5/7 intra-warp `BAR.SYNC`s |
| **`SHFL.BFLY` (reg)** | `0x7389` | `w1 = Rb & 0xff`, `w2 = Rc & 0xff` | Variable-stride warp butterfly reduction |
| **`LDG.E.128`** | `0x7381` | `w1 = (off24 & 0xffffff) << 8`, `w2 = 0x001e0d00` | 16-byte global load into 4-aligned quad `Rd..Rd+3`; L1+L2 cached; honors signed 24-bit byte offset |
| **`LDS.128`** | `0x7984` | `w1 = (off24 & 0xffffff) << 8`, `w2 = 0x00000c00` | 16-byte SMEM load into 4-aligned quad `Rd..Rd+3` (`~23` cyc latency) |
| **`STS.128`** | `0x7388` | `w1 = sq \| ((off24 & 0xffffff) << 8)`, `w2 = 0x00000c00` | 16-byte SMEM store from 4-aligned quad `sq..sq+3`; direct-quad zero-`MOV` path |
| **`PRMT` (imm / reg)** | `0x7816` / `0x7216` | `w1 = sel_imm` (or `Rb`), `w2 = Rc & 0xff` | Byte permute: `0x7632` packs `2×FP32 → BF16×2`; `0x7650..3` injects `0x4B000000 \| u` (zero-`I2F` dequant) |
| **`MUFU.EX2`** | `0x7308` | `w1 = s1`, `w2 = subop << 10` (`GLSL.std.450 Exp2 = 29`) | Hardware `2^x` SFU op (`wr=bar2..3`) for online FlashAttention-2 softmax |
| **`LDSM.16.M88.{2,4}`** | `0x783b` | `w1 = (off24 & 0xffffff) << 8`, `w2 = 0x0100` (`.2`) / `0x0200` (`.4`) | Warp-cooperative SMEM matrix load; non-transposed `.M88.4` loads **two** `16×8` GGUF `[N,K]` `Rb` fragments in 1 insn |
| **`LDSM.16.MT88.4`** | `0x783b` | `w1 = (off24 & 0xffffff) << 8`, `w2 = 0x4200` (`trans=1`) | Transposed warp-cooperative SMEM matrix load for FlashAttention-2 `V_j` tiles |
| **`HMMA.16816.F32.BF16`** | `0x723c` | `w0 \|= (Rd<<16)\|(Ra<<24)`, `w1 = Rb`, `w2 = 0x00041800 \| Rc` | `m16n8k16` BF16→FP32 Tensor Core MMA; `1`-cyc chained `Rc==Rd` forwarding; **consumer `AD102` 2-cyc issue queue** (`scRegRdy = max(cyc, scTcRdy) + 15`) |

---

## 5. Complete Engineering Postmortem — All 18 Problems & Silicon Traps

### Part A — Direct-to-Silicon `sm_89` Bring-Up (Stage 2 · `105686a`)

| # | Symptom / Failure | Hardware Root Cause (`sm_89`) | Pure-Omega Fix |
|---:|---|---|---|
| **1** | Non-deterministic `Q8_0` mismatches in `vk_gguf_test` | `LDS` tracked write barrier (`wr`) on `Rd` but not read barrier (`rd`) on address reg `R0`; next `SHF.L R0` clobbered `R0` mid-stall. | Tracked `rd_bar` for source GPRs on every decoupled op (`LDS/LDG/STS/STG/LDSM/MUFU/I2F/F2I/F2F`). |
| **2** | `Q4_K` GPU hang + `Xid 13: Out Of Range Register` | Volta/Ada reserves **2 extra GPRs** per thread for hardware PC (`hw_reserved_gprs = 2`). | Set `REGISTER_COUNT_V = round_up(scMaxReg + 3, 8)`. |
| **3** | `AttnHd128` failed at `step=31` | Volta+ ITS allowed divergent `if (d < st)` lanes to reach `BAR.SYNC` split across paths. | Emitted structured `BSSY` (`0x7945`) on `OpSelectionMerge` and `BSYNC` (`0x7941`) on merge `OpLabel`. |
| **4** | `Qwen3-VL` upload crawled at `17 MB/s` | `STAGE` SYSMEM used uncached coherency (`0x1a000000`). | Switched `STAGE` (`mode=2`) to `NVOS32_ATTR_COHERENCY_CACHED` (`0x3a000000`) → `~5 GB/s` (`~300×`). |
| **5** | `flux3-klein` output pure noise (`F3_W_OUT = 0.0`) | (a) Unchained `SEND_PCAS_A` lacked L1/L2 serialization; (b) `SwiGLU` `exp(-g) = +Inf` turned `OpFDiv` NR into `NaN`. | (a) `DEPENDENT_QMD0` + `RELEASE0` chaining; (b) finite-exponent predicate guard on `OpFDiv` returning `0.0` for `±Inf`. |

### Part B — Stage 3 FP32 Tuning Traps (`d1b7aaf`)

| # | Puzzle / Regression | Silicon Diagnostic Method | Root Cause & Pure-Omega Fix |
|---:|---|---|---|
| **6** | Phase 1 ALU tuning saved only `0.83s` (`27.33s → 26.50s`) | Per-`PROG` profiling + `nvidia-smi` (`182 W / 450 W` @ `2745 MHz`). | `96.2%` of warm time sat in non-ALU walls (`Q8_0` bank conflicts + `AttnHd128` barriers). |
| **7** | `AttnHd128` burned `1,408 ms` (`1.41s/step`) | Counted `9 × 1,056 = 9,504` barriers/CTA; `sc_bar` emitted 6 insns (`MEMBAR+NOP+BAR+NOP+MEMBAR+NOP`). | Collapsed to single `BAR.SYNC` (`0x7b1d`) → **`1,408 → 500 ms` (`2.82×`)**. |
| **8** | False leads falsified on silicon | 3s A/B microbenches + `journalctl -k` Xid audit. | Rejected global `0x2000` yield (`Xid 13`), unverified `0x780c` `ISETP.imm` (hang), QMD bit 198 (`-355 ms`), `LDG 0x000e0900` (`591 vs 497 ms`). |
| **9** | Cross-pipe `SM_89` 5-cycle latency traps | 3-way bisect in `vk_gemm_test` hang + `vk_dit_test` `step=12`. | Both `INT/MOV → ISETP` and `FFMA → INT SEL` require **5 cycles** (not 4) on Ada `SM_89`. |
| **10** | 4× unrolled `Q8_0` (`672→360` insns) froze at **`260 ms`** | Set inner-loop trip count `32 → 0`: outer = `93 ms`, inner = `167 ms` invariant to SASS. | **16-way SMEM bank conflict** (`32 % 32 == 0`). Padding row strides `+1` (`33/65/129/17`) dropped inner **`167 → 3 ms` (`55×`)**. |

### Part C — Direct Tensor Core, FlashAttention-2 & VAE Hardware Traps (Steps 1–7 · `f705ae0 → 20b4dad`)

| # | Puzzle / Regression / Discovery | Silicon Evidence | Root Cause & Pure-Omega Fix |
|---:|---|---|---|
| **11** | `OpBitwiseXor` (`200`) unhandled in Step 1 (`vk_gguf_test FAIL step=09`) | Standalone `vk_gguf_test` immediately flagged missing SPIR-V op. | Replaced `OpBitwiseXor(150, 16)` with `OpISub(16, 150)` (`op 130`) in `spv_gguf.om` → `PASS`. |
| **12** | `BAR.SYNC` + immediate `LDS [RZ+imm]` race in Step 2 (`7517cc8`) | Swept `delay=0..15`, `yield=0/0x2000` on RTX 4090: `d=1..5` failed `0/5`; `d=6..11` passed `20/20`. | Ada `BAR.SYNC` requires `delay >= 6` with `yield=0x2000`. Updated `sc_bar` `delay 5 → 6` (`0` extra insns). |
| **13** | Hidden Ada **`1 KiB` system SMEM reservation** in Step 4 (`e886a6a`) | `4 × 16,384 B = 65,536 B` silently ran at `3 CTAs/SM` under `sm_cfg=17` (`64 KiB`); earlier `sm_cfg=9` throttled `Q6_K` to **1 CTA/SM**. | Ada reserves `1,024 B/SM` (`sm_cfg=17` exposes only `63 KiB`). Dynamic `sm_cfg=26` (`100 KiB` = `99 KiB` usable) unlocked `4 CTAs/SM` (`Q8_3K 22→16 ms`, `Q6K_4K 19→13 ms`). |
| **14** | `bench_study` P8→P0 idle boost-clock ramp distortion | First run clocked `121 ms` vs `68 ms` P0; after Step 5's `13×` `Q8_0` speedup, `500` warmups finished before boost locked. | Raised warmup dispatches `40 → 500 → 2,500` so `P0` (`2,730 MHz`) locks before timing begins. |
| **15** | **Negative result:** `256 MiB` `STAGE` regressed cold load **`+688 ms`** | Benchmarked `16 / 32 / 256 MiB` on `flux3-klein` cold `load_ld`. | `256 MiB` thrashed CPU L3 cache + triggered ~65k minor page faults. Optimal was **`32 MiB` (`2 × 16 MiB` async ping-pong DMA, `-1.5s`)**, parked cleanly on local branch `io-async-stage` so `main` stays pure kernel/compiler study. |
| **16** | Consumer `AD102` half-rate FP32-accum `HMMA` (`165.15 TF`) + **2-cycle issue queue hazard** (`b77ea9b`) | Standalone `HMMA.16816.F32.BF16` roof = **`161.0 TF`** (`97.5%` of `165.15 TF`, half the `330.3 TF` FP16-accum rate). Back-to-back `HMMA` → immediate softmax extract hit a 1-cycle stale read on `S_hi`. | `N` independent `HMMA`s issued at `delay=1` enter the 2-cyc pipe at `t=0,2,...,2(N-1)`, completing at `14+N`. Modeled `scTcRdy` (`tc_st=max(cyc,scTcRdy); scTcRdy=tc_st+2; scRegRdy=tc_st+15`) in `vk_rt.om` (`0` change to `Q8_0`/`Q6_K` SASS). |
| **17** | Occupancy vs latency-hiding reversal (`Q6_K 72r > 64r`, `AttnHd128 128r > 136r`) | `Q6_K` 3-quad `LDSM` `72r` (`3 CTAs/SM`, `61.84 TF`) beat 2-quad `64r` (`4 CTAs/SM`, `55.37 TF`) by **`+11.7%`**; trimming 5 loop scalars dropped `AttnHd128` `136 → 128r` (`4 CTAs/SM` = `100%` RF), cutting `T=1056` by **`18.4%`**. | On Ada `SM_89`, hiding `23`-cyc `LDSM` SMEM latency beats +1 CTA on `Q6_K`, while hitting exact `128r` (`65,536/65,536` regs, `4×24 KiB = 96 KiB <= 99 KiB`) maximizes FlashAttention-2 throughput (`127.2 TF`). |
| **18** | False `rd_bar` address collisions & `8×` uncoalesced epilogue in `K0_BF16` (`20b4dad`) | SASS dump showed `IMAD.WIDE R0` stalling on `LDSM [R0]` (`wt=0x30`, ~20 cyc/tile); direct HMMA stores scattered 32 lanes across 8 rows (`12.5%` cache-line efficiency). | Rotating `{R2:R3, R4:R5, R0:R1}` preferring `scBarRd==0` removed 100% of `wt` stalls; involutive 32-bank SMEM epilogue swizzle `col64 ^ (((row32 & 3)<<3) \| ((row32>>2)&1))` achieved 100% 128 B coalesced stores → **`143.23 TFLOPs`**. |

---

## 6. Compiler Passes & Emitted `SM_89` SASS Evolution (`0.8.0` → `d1b7aaf` → `20b4dad`)

Across Stages 2–3 and Steps 1–7, the compiler grew from a linear-scan bring-up emitter (`3,104` LOC in historical `src/gpu/vk_rt.om`) to a multi-pass optimizing Tensor Core `SM_89` compiler (`5,967` LOC before modularization into [`sm89_enc.om`](../src/gpu/sm89_enc.om), [`sm89_regalloc.om`](../src/gpu/sm89_regalloc.om), [`sm89_sched.om`](../src/gpu/sm89_sched.om), and [`spv_sm89_cc.om`](../src/gpu/spv_sm89_cc.om)):
1. **Pass 1.5 Critical-Path Basic-Block List Scheduler (`ada_sched_bb`):** 64-bit `ulong` bitmask DAG per basic block; hoists `LDG` (`200`), `MUFU`/`FDiv` (`30`), `I2F`/`F2F` (`20`); sinks `STS`/`STG` (`1`).
2. **Pass 1.75 & Live-Range / Buddy-Quad Register Allocator (`e770053`, `50798c6`):** Dynamic CB0/scratch packing (`R14→R10`), loop-aware `OpVariable` recycling, SMEM affine offset folding, dying-source early release with anti-WAR selection, and quad preservation (`pen += 16` when `scHasHmma=1`) so scalar temps pack into opened quads without fragmenting 4-aligned `HMMA`/`LDG.128`/`LDSM` quads.
3. **Disjoint 6-Barrier Hardware Scoreboard & 2-Cycle `HMMA` Queue (`d1b7aaf`, `50798c6`, `b77ea9b`, `20b4dad`):** When `scHasHmma=1`, global `LDG.E.128` rotates across `bar0..1`, SMEM `LDSM`/`MUFU`/`SHFL` across `bar2..3`, and address/source reads across `bar4..5` with `scBarRd==0` preference — overlapping global `tile` prefetches with `tile - 1` `LDSM + HMMA` at zero false stalls.
4. **Zero-`I2F` Magic-Bias Dequant & In-Register `C → Ra` Softmax Packing (`50798c6`, `b77ea9b`):** `PRMT` injects quantized bytes directly into IEEE-754 `0x4B000000 | u` (`2^23 + u`) + Sterbenz-exact `FADD`, bypassing Ada's narrow 16-wide `I2F` pipe; FlashAttention-2 packs `m16n8` `S_lo`/`S_hi` softmax probabilities directly into `HMMA.16816` `Ra` fragments in registers (`8× IADD3 +0x8000` + `4× PRMT 0x7632`, **0 SMEM, 0 `BAR.SYNC`, 0 shuffles**).

### Emitted Inner-Loop `SM_89` SASS Progression

```text
[Stage 2 · 0.8.0 untuned Q8_0]:     32 iters = 672+ insns, ~6,880 cyc + 16-way bank conflicts -> 167 ms inner (1.9 TF)
[Stage 3 · d1b7aaf 4x unroll Q8_0]: 8 iters  = 360 insns,  ~400 cyc, 0 bank conflicts         -> 3 ms inner, 93 ms outer (6.0 TF)
[Step 4 · e886a6a 4x4 FP32 Q8_0]:   LDG.E.128 + LDS.128, 82.1% pure FFMA, 56r, sm_cfg=26      -> 16 ms total (24.2-29.0 TF)
[Step 5-7 · 20b4dad Tensor Cores]:  Double-buffered 16 KiB XOR-swizzled SMEM, 1 BAR.SYNC/K=32:
  ; tile prefetch (bar0..1) overlapped behind tile-1 LDSM (bar2..3) + HMMA (2-cyc TC pipe):
  LDG.E.128         R_a0..3, [R2:R3 + off]       (wr=bar0, rd=bar4)
  LDSM.16.M88.4     R_ra0..3, [R_sa + 0]         (wr=bar2, rd=bar5)
  LDSM.16.M88.4     R_rb0..3, [R_sb + 0]         (wr=bar3, rd=bar5) ; loads TWO 16x8 Rb halves!
  HMMA.16816.F32.BF16 R_c0..3, R_ra, R_rb0..1, R_c0 (delay=1, wt=bar2|3, Ra.reuse)
  HMMA.16816.F32.BF16 R_c4..7, R_ra, R_rb2..3, R_c4 (delay=1)       ; 1-cyc chained TC issue
  -> Q8_0: 5 ms (72.8-80.6 TF) | Q6_K: 5 ms (61.8 TF) | AttnHd128: 6 ms (127.2 TF) | K0_BF16: 143.23 TF!
```

---

## 7. Verified Benchmark Suite, 2×2 Ablation & `Step 0 → Step 7` Study

### 7.1 Stage 3 2×2 Factorial Ablation — Pure `SM_89` Compiler vs SMEM Padding (`d1b7aaf`)

| Compiler \ Shader Strides (`flux3 512²` Cold / `Q8_3K` / `AttnHd128`) | **Unpadded (`32/64/128/16`)** | **Padded (`33/65/129/17`)** | **Padding Gain Alone** |
|---|---:|---:|---:|
| **`0.8.0` Untuned Compiler (`7174a55`)** | `27.33s` (`5.60s/st`) · `322 ms` · `1,408 ms` | `17.42s` (`3.19s/st`) · `151 ms` · `1,411 ms` | `1.57×` E2E (`2.13×` `Q8_3K`) |
| **`d1b7aaf` Tuned Compiler** | `22.75s` (`4.52s/st`) · `173 ms` · `500 ms` | **`10.86s` (`1.54s/st`) · `64 ms` · `500 ms`** | `2.09×` E2E (`2.70×` `Q8_3K`) |
| **Pure Compiler Gain Alone** | `1.20×` E2E · `2.82×` `Attn` | **`1.60×` E2E · `2.06×` DiT · `2.36×` `Q8_3K` · `2.82×` `Attn`** | **Combined: `2.52×` E2E · `5.03×` `Q8_3K`** |

---

### 7.2 Complete `Step 0 → Step 7` Apples-to-Apples Progression (RTX 4090, `dirty=0`, `omc 2.1.2`)

```mermaid
xychart-beta
    title "FLUX.3 Klein 512x512 4-Step Warm Runtime (Seconds - Lower is Better)"
    x-axis ["0.8.0 P1", "S0 Base", "S1 shB", "S2 SHFL", "S3 Reg", "S4 4x4", "S5 HMMA", "S6 FA2", "S7 VAE"]
    y-axis "Seconds" 0 --> 24
    bar [22.61, 6.85, 6.61, 5.68, 5.78, 3.48, 2.55, 1.52, 1.02]
```

```mermaid
xychart-beta
    title "FLUX.3 Klein 1024x1024 4-Step Warm Runtime (Seconds - Lower is Better)"
    x-axis ["S0 Base", "S1 shB", "S2 SHFL", "S3 Reg", "S4 4x4", "S5 HMMA", "S6 FA2", "S7 VAE"]
    y-axis "Seconds" 0 --> 50
    bar [48.00, 47.20, 34.21, 34.06, 25.03, 21.86, 5.31, 3.06]
```

```mermaid
xychart-beta
    title "LTX-2.5 22B I2V 512x512 9f 8-Step Cold Runtime (Seconds - Lower is Better)"
    x-axis ["NVIDIA ICD", "0.8.0 Base", "S0 Base", "S2 SHFL", "S4 4x4", "S5 HMMA", "S6 FA2", "S7 VAE"]
    y-axis "Seconds" 0 --> 180
    bar [155.88, 172.19, 93.97, 72.42, 39.36, 37.13, 32.84, 29.63]
```

```mermaid
xychart-beta
    title "Peak Sustained Pure-Omega SM_89 Kernel Throughput (TFLOPs - Higher is Better)"
    x-axis ["S0 Q8", "S1 shB", "S4 Q8 4x4", "S5 Q6K TC", "S5 Q8 TC", "S6 FA2 1024", "S7 K0_BF16", "AD102 Roof"]
    y-axis "TFLOPs" 0 --> 180
    bar [5.68, 8.42, 28.99, 61.84, 80.58, 127.2, 143.23, 165.15]
```

| Step | ID | Commit | `Q8_3K` (`TF`) | `Q6K_4K` (`TF`) | `ATTN` (`33×`) | `F3 512²` Cold | `F3 512²` Warm (`step` / `vae`) | `F3 1024²` Warm (`step` / `vae`) | `LTX 512² 9f` Cold *(Warm)* | `PSNR` vs `0405` (`maxd`) | `Xid` |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | `BASE` | `73d1d1e` | `68 ms` (`5.68`) | `156 ms` (`2.20`) | `500 ms` | `10,418 ms` | `6,851 ± 39 ms` (`1,549` / `623`) | `47,999 ms` (`11,292` / `2,654`) | `93.97s` *(`90.15s`)* | `59.99 dB` (`4`) | `0` |
| **1** | `#1` | `f705ae0` | `46 ms` (`8.42`) | `105 ms` (`3.27`) | `502 ms` | `10,212 ms` | `6,612 ms` (`1,488` / `618`) | `47,202 ms` (`11,086` / `2,676`) | — | `59.99 dB` (`4`) | `0` |
| **2** | `#4` | `7517cc8` | `44 ms` (`8.79`) | `105 ms` (`3.27`) | `275 ms` | `9,415 ms` | `5,676 ms` (`1,252` / `611`) | `34,214 ms` (`7,839` / `2,709`) | `72.42s` *(`PASS`)* | `59.93 dB` (`3`) | `0` |
| **3** | `#5` | `e770053` | `43 ms` (`8.99`) | `101 ms` (`3.40`) | `276 ms` | `9,337 ms` | `5,779 ms` (`1,281` / `616`) | `34,064 ms` (`7,813` / `2,652`) | — | `59.93 dB` (`3`) | `0` |
| **4** | `#13` | `e886a6a` | `16 ms` (`24.16`) | `13 ms` (`26.43`) | `275 ms` | `7,033 ms` | `3,476 ms` (`704` / `624`) | `25,031 ms` (`5,556` / `2,653`) | `39.36s` *(`PASS`)* | `59.93 dB` (`3`) | `0` |
| **5** | `#14` | `50798c6` | `5 ms` (`72.85`) | `5 ms` (`61.84`) | `271 ms` | `6,823 ms` | `2,550 ms` (`474` / `606`) | `21,857 ms` (`4,769` / `2,634`) | `37.13s` *(`PASS`)* | `46.33 dB` (`49`) | `0` |
| **6** | `#9` | `b77ea9b` | `5 ms` (`72.80`) | `5 ms` (`60.74`) | `6 ms` (`6.21`) | `5,540 ms` | `1,522 ms` (`222` / `611`) | `5,308 ms` (`621` / `2,657`) | `32.84s` *(`PASS`)* | `45.97 dB` (`45`) | `0` |
| **7** | **`#11`** | **`20b4dad`** | **`5 ms` (`70.68`)** | **`5 ms` (`60.67`)** | **`6 ms` (`6.19`)** | **`4,563 ms`** | **`1,016 ± 13 ms` (`220` / `137`)** | **`3,061 ± 54 ms` (`647` / `474`)** | **`29.63s` *(`25.95s` · `PASS`)*** | **`45.93 dB` (`60`)** | **`0`** |

---

### 7.3 Step 7 Per-Kernel `K0_BF16` & VAE Breakdowns (`be918fc` → `20b4dad`)

#### Standalone `K0_BF16` Tensor-Core GEMM Microbenchmark (`64r`, `4 CTAs/SM`, `16 KiB` `sm_cfg=26`, `ip=1213`)

| Workload Shape (`2·M·N·K·iters`) | Step 6 (`16×16` SIMT) | **Step 7 (`64×64` `HMMA.16816`)** | Speedup |
|---|---:|---:|---:|
| `Flux2 Conv` (`10× 4096×512×4608`, `193.27 GF`) | `32,406 us` (`5.96 TF`) | **`2,303 us` (`83.92 TF`)** *(cold-L2: `3,155 us`)* | **`14.07×`** |
| `Flux2 Up` (`10× 16384×256×2304`, `193.27 GF`) | `32,124 us` (`6.02 TF`) | **`2,381 us` (`81.17 TF`)** *(cold-L2: `3,707 us`)* | **`13.49×`** |
| `LTX 3D Conv` (`5× 4096×512×13824`, `289.91 GF`) | `48,317 us` (`6.00 TF`) | **`2,506 us` (`115.69 TF`)** *(cold-L2: `3,109 us`)* | **`19.28×`** |
| **`Square Peak` (`5× 4096×4096×4096`, `687.20 GF`)** | `~114,532 us` (`6.00 TF`) | **`4,798 us` (`143.23 TFLOPs`)** *(cold-L2: `125.84 TF`)* | **`23.87×` (`79.2%` AD102 TC peak)** |

#### `Flux2 VAE` & `LTX-2.5` 3D Video VAE GPU Decode Isolation

| VAE Kernel / Stage | `Flux2 512²` Before → After | Speedup | `Flux2 1024²` Before → After | Speedup | `LTX 512² 9f` Before → After | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **`K0_BF16` GEMM** | `419.6 → 33.5 ms` | **`12.52×`** | `1,661.7 → 131.9 ms` | **`12.60×`** | `1,100.1 → 81.4 ms` (`270` calls) | **`13.52×`** |
| **`K7_AttnHd512`** (`FA2` `Br=16 Bc=32 D=512`) | `23.7 → 1.11 ms` | **`21.39×`** | `362.2 → 16.35 ms` | **`22.15×`** | — | — |
| **`K3_GroupNorm`** (`1024` thr, `2×SHFL`, 0-div) | `86.4 → 18.5 ms` | **`4.66×`** | `346.3 → 77.0 ms` | **`4.50×`** | — | — |
| **`Im2col` (`K2` 3×3 / `Conv3D` coalesced)** | `38.9 → 25.6 ms` | **`1.52×`** | `148.1 → 100.9 ms` | **`1.47×`** | `140.8 → 76.3 ms` | **`1.85×`** |
| **Batched GPU Decode Total** | **`561.3 → 96.8 ms`** | **`5.80×`** | **`2,469.9 → 335.2 ms`** | **`7.37×`** | **`1,209.4 → 214.1 ms`** *(load: `2.94→1.62s`)* | **`5.65×`** |

- **`flux3 512²` Cold Breakdown (`20b4dad`):** `init = 30.9 ms`, `load_ld = 2,084.7 ms`, `load_vae = 1,514.3 ms`, `cold_step = 206.6 ms/step`, total = **`4,563.0 ms`**. Warm (`n=3`, seeds `43–45`): **`1,015.98 ± 12.75 ms`** (`step = 219.63 ± 2.41 ms`, `vae+PNG = 137.46 ± 3.19 ms`, down from `40.1%` → **`13.5%`** of warm total).
- **`flux3 1024²` Warm (`n=3`, seeds `42–44`):** **`3,061.45 ± 53.73 ms`** (`step = 646.89 ± 11.63 ms`, `vae+PNG = 473.90 ± 17.59 ms`, down from `50.1%` → **`15.5%`** of warm total).
- **`ltx25-22b` `512²` 9f I2V Breakdown (`20b4dad`):** Cold **`29,627.8 ms`** (`gemma = 4,151.5 ms`, `dit = 2,934.6 ms/step`, `vae+wav = 1,779.7 ms`, `mp4 = 145.7 ms`, `VERIFY PASS`); prompt-cached warm 2nd clip **`25,946.2 ms`**.

---

### 7.4 Register, Occupancy & SMEM Progression (`Step 2 → Step 7`)

| Kernel | CTA Threads | Step 2 `regs` | Step 3 (`#5`) | Step 4 (`#13`) | Step 5 (`#14`) | Step 6 (`#9`) | **Step 7 (`#11` · `regs` / `Occ` / `SMEM` / `ip`)** |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Q8_0` GEMM** | `256` | `64` | `40` | `56` | `64` | `64` | **`64` (`4 CTAs/SM`, `66.7%` warp · `16 KiB` `cfg=26` · `637`)** |
| **`Q6_K` GEMM** | `256` | `56` | `40` | `64` | `72` | `72` | **`72` (`3 CTAs/SM`, `50.0%` warp · `16 KiB` `cfg=26` · `768`)** |
| **`K0_BF16` GEMM** | `256` | `48` | `40` | `40` | `40` | `40` | **`64` (`4 CTAs/SM`, `100%` RF · `16 KiB` `cfg=26` · `1213`)** |
| **`AttnHd128`** | `128` | `40` | `32` | `32` | `32` | `128` | **`128` (`4 CTAs/SM`, `100%` RF · `24 KiB` `cfg=26` · `1356`)** |
| **`K7_AttnHd512`** | `128` | — | — | — | — | — | **`128` (`2 CTAs/SM`, `48 KiB` `cfg=26`)** |
| **`Q4_K` / `RMSNorm` / `Conv3D`** | `256` | `64/40/40` | `48/32/24` | `48/32/24` | `48/32/24` | `48/32/24` | **`48` (`5 CTAs`) / `32` (`6 CTAs`) / `24` (`6 CTAs`)** |

---

### 7.5 Quantitative Parity, Verification Matrix & Power/Energy Safety

#### Pixel Parity vs Stage 1 NVIDIA Vulkan ICD (`out/0405.png`, `flux3-klein` `512²`, seed `42`, `786,432` RGB channels)

| Commit / Precision Tier | MAE (`/255`) | RMSE (`/255`) | Max Delta | Exact Bytes | **PSNR** |
|---|---:|---:|---:|---:|---:|
| **`0.8.0` (`0409.png`)** — FP32 `FMUL+FADD` | `0.0673` | `0.2613` | `6` | `93.31%` | `59.79 dB` |
| **`d1b7aaf` (`0414.png`) / `S0–S4`** — FP32 `FFMA` | **`0.0645`** | **`0.2552`** | **`3–4`** | **`93.58%`** | **`59.93–59.99 dB`** |
| **Step 5 (`50798c6`)** — `BF16→FP32` TC GEMMs | `0.514` | — | `49` | `63.47%` | `46.33 dB` |
| **Step 6 (`b77ea9b`)** — + `BF16→FP32` TC FlashAttn-2 | `0.5493` | — | `45` | `62.11%` | `45.97 dB` |
| **Step 7 (`20b4dad`)** — + `BF16→FP32` TC `K0_BF16` & `AttnHd512` | **`0.4383`** | **`1.2877`** | `60` | **`72.35%`** | **`45.93 dB`** |

#### Verification Gates (`20b4dad` & `784a499`)
- `./build release-gate`: **`PASS`** (`17/17` checks + `16/16` mutants) · `./build test`: **`PASS`** (`OS_CROSS_COMPILE_TEST 3/3`, `PURE_OMEGA_VK_GEMM max_err_u32_ulp=0`, `PURE_OMEGA_VK_GGUF PASS`, `PURE_OMEGA_TEST PASS`).
- Extended GPU Parity Suites: `PURE_OMEGA_VK_DIT PASS`, `PURE_OMEGA_VK_CONV3D PASS`, `PURE_OMEGA_VK_PARITY PASS (15/15 diffusion kernels)`, `K0_BF16 16/16 shapes (max_err=0.000000, 0 NaN)`, `K7_Attn512 6/6 shapes (<=1.65e-4)`, `AttnHd128 6/6 edge/extreme shapes (0.000000 BF16 err, 0 NaN)`, `spv2mp4 --verify PASS`, **`ZERO_XID`**.

#### Power Efficiency, Energy-per-Image & Firmware Safety (`150 ms` `nvidia-smi` Sampling)

| Workload (`flux3-klein` / `ltx25-22b` on RTX 4090) | Pre-Tuning (`0.8.0`) | Step 0 (`d1b7aaf`) | **Step 7 (`20b4dad`)** | Improvement |
|---|---:|---:|---:|---|
| **`512²` Warm Time / Mean Power / Energy** | `22.61s` · `~182 W` · `~4.11 kJ` | `6.85s` · `341.7 W` · `2.317 kJ` | **`1.016s` · `252.2 W` (`384.8 W` pk) · `0.257 kJ`** | **`9.02×` less energy vs S0 (`16×` vs `0.8.0`)** |
| **`1024²` Warm Time / Mean Power / Energy** | — | `48.00s` | **`3.061s` · `354.4 W` (`413.0 W` pk) · `1.087 kJ`** | **`15.68×` faster · `66.1°C` max, `0` thermal throttle** |
| **`ltx25-22b` 9f I2V Cold / Peak Power / Energy** | `172.19s` | `93.97s` | **`29.63s` · `125.2 W` pk (`108.9 W` avg) · `3.041 kJ`** | **`52.7°C` max** *(PCIe-stream limited!)* |

> [!IMPORTANT]
> **Hardware Safety Guarantee:** Direct `/dev/nvidia*` submission does **not** bypass GPU safety limits. Stock TGP (`450.00 W`), voltage/clock curves, fan control, thermal slowdown (`86°C`), and thermal shutdown (`91°C`) are enforced in silicon by NVIDIA GSP firmware and `nvidia.ko`. Higher instantaneous utilization finishes compute `6–22×` sooner, slashing total electricity and heat dissipated per render by **`9–16×`** with **`0 µs`** of thermal or hardware-slowdown throttling.

---

### 7.6 Step 8: Double-Buffered Async `STAGE` DMA & Full-VRAM `ltx25-22b` Residency (`f4236b4`, `e30f7f9`)

Following the 7 pure compute/compiler steps, Step 8 eliminated the remaining PCIe weight-streaming and cold-load bottlenecks without altering any shader math (**bit-exact `0 ULP`** output parity):

1. **Step 8a — Double-Buffered Async `STAGE` DMA + Lazy Flux2 VAE Encoder (`f4236b4`):**
   - Ported `io-async-stage` onto the 4-file `sm_89` stack (`nvrm_ctx.om`, `qmd_v3.om`, `vk_diff_rt.om`, `flux2_vae.om`, `flux3_vk.om`, `qwen3_vk.om`, `flux3_worker.om` preserving 2-pass Auto-CFG).
   - Replaced synchronous staging with `2 × 16 MiB` (`32 MiB`) ping-pong coherent sysmem `STAGE` DMA + `256 KiB` `pread` streaming + lazy Flux2 VAE encoder upload (skipped on pure `t2i`).
   - **RTX 4090 `flux3-klein` `512²` (4 steps):** cold **`4.56s → 3.015s`** (`-1.55s`), warm **`1.002s`**, Auto-CFG & `--ref` `PIXEL_VERIFY --nonflat PASS`, **`ZERO_XID`**.
2. **Step 8b — Full-VRAM `ltx25-22b` DiT + Video/Audio VAE Residency (`e30f7f9`, `ISS-04`):**
   - Rebalanced the 24 GiB `ltx25` VRAM arena (`16,768 / 24,576 MiB` allocated, **`> 5.1 GiB` free headroom**):
     - `WORK = 1,024 MiB` (activations/scratch)
     - `WT = 13,664 MiB` (all 48 `Q6_K` DiT blocks `12,523 MiB` + 86-tensor Video VAE `776 MiB` + 28-tensor Audio VAE `60 MiB` permanently resident)
     - `LORA = 2,048 MiB` (Gemma-4 12B + connector streaming scratch, `0 B` of DiT VRAM retained)
     - `STAGE = 32 MiB` (`2 × 16 MiB` coherent sysmem ping-pong DMA)
   - Eliminated the `8 × 17 GiB ≈ 136 GiB` per-step PCIe re-streaming loop while preserving **bit-exact `0 ULP`** `.spv` SHA-256 (`16cb02d379fb...5601a1`), **`ZERO_XID`**, `RELEASE_GATE 17/17 + 16/16 PASS`, and `PURE_OMEGA_VK_GEMM 0 ULP PASS`.

| Workload (`ltx25-22b` I2V, `512×320`, 9f, 8 steps, RTX 4090) | Step 7 (`20b4dad`) | **Step 8b (`e30f7f9`)** | Speedup |
|---|---:|---:|---:|
| **Cold** (full load + Gemma-4 + 8 DiT + VAE) | `28,562 ms` | **`10,624 ms`** | **`2.69×`** |
| ↳ 8 DiT denoising steps only | `22,453 ms` | **`2,850 ms`** (`356 ms/step`) | **`7.88×`** |
| **Warm `--pipe` (new prompt, seed 43)** | `28,562 ms` | **`7,116 ms`** | **`4.01×`** |
| **Warm `--pipe` (same prompt)** | `28,562 ms` | **`3,324 ms`** | **`8.59×`** |
| **Dual-stream `--audio`** (`spv2mp4 --verify PASS`) | — | `11,344 ms` cold / **`3,823 ms`** warm | — |

---

### 7.7 Step 9: Post-`1.0.0` Pure-Win Kernel Fusions (`#7`, `#16–#20`), Longer HD Clips (`#24–#25`) & Full Quality Audit (`Q1–Q7`) (`2abfac6 → df8b510`)

Following `1.0.0`, four clean-commit RTX 4090 cycles (`2abfac6`, `a8e9384`, `9dcbe06`, `29fa308` — each backed by an immutable `9/9 PASS` `dirty=0` receipt in `evidence/`) closed every quality gap (`Q1–Q7` `7/7 DONE`) and landed the highest-ROI pure-win performance fusions:

1. **Zero-Risk `0 ULP` Host/Sync & Temporal-Tiled 3D VAE (`2abfac6`, receipt `gpu-gate-2abfac6.c75cee268e41.tsv` — `9/9` bit-for-bit identical SHA-256 vs `ca47f33`):**
   - **`#16`:** Replaced per-token/per-row synchronous DMAs in `flux3_worker.om` (`fw_upload_flux3_rope` `2,112–8,256× → 2×`, row-by-row VAE `vk_download` `512–1,024× → 1×`, batched prompt/txt/latent staging).
   - **`#17`:** Raised QMD batch flush cap `64`/`128` → `2048` across `flux3_vk.om`, `vk_ops.om`, `qwen3_vk.om`, and `vk_diff_rt.om`; pre-resolved all 43 FLUX.3 block tensor indices into `f3BlkTi`; replaced bit-by-bit `png_crc32` with a 256-entry LUT and hoisted Adler32 `rem 65521` per 64 KiB block.
   - **`#18`:** Precomputed the exact 3-phase 16-tap Hann-windowed sinc table (`l2aPolyTab`, 48 taps) for BigVGAN-v2's `16→24 kHz` resampler (eliminating `~2.1M` software `f64` trig calls) and expanded `l2aPcm`/`l2aMel` to `10.9 s`.
   - **`#24`:** Added temporal-tiled 3D Video VAE decoding (`chunkT <= 5`, stride `3`, 8-frame cross-fade) in `ltx25_worker.om` and shrunk `L2V_W_A/B/R/TMP` (`576 → 464 MiB`), cutting `ltx25` `WORK` VRAM from `2,816 → 2,144 MiB` (**`-672 MiB` net VRAM saved**).
2. **Full Quality Audit `Q1–Q7` (`a8e9384` + `9dcbe06`, receipts `gpu-gate-a8e9384.*` & `gpu-gate-9dcbe06.*`, `7/7 VISUALLY_VERIFIED`):**
   - **`Q1` + `Q2` + `Q3` (`flux3-klein`):** Raised Qwen3-VL prompt cap `128 → 512` tokens (`48 MiB` `F3_W_TXT`, batched layer downloads, closing `<|im_end|>` preserved); loaded all `151,387` `tokenizer.ggml.merges` into a 512K exact BPE merge-rank hash table (`qb_bpe_word`); added `--sampler dpmpp_2m` (1× DiT/step variable-step Adams-Bashforth 2 reusing `fwV1`) and deterministic `±0.5` LSB TPDF dithering before `F32 → u8` rounding.
   - **`Q4` + `Q5` + `Q6/#25` + `Q7` (`ltx25-22b`):** Wired `wioNeg` through `worker_io.om` + `gt_encode_buf`, routed negative/uncond embeddings through both 8-block video & audio connectors (`1024` tokens) with dual-stream CFG; added 2-stage `1024×640` HD refine (Catmull-Rom 2× spatial latent upsample + 3-step distilled refine `0.421875 → 0.0`, `288 MiB` `L2V_W_IM` eliminating warm HD→SD state bleed); added autoregressive latent-space I2V chaining up to `max_frames=256` (`10.67 s` @ 24 fps) with concatenated BigVGAN-v2 audio and pre-clamp `F32` temporal-tile blending (`lxwTailF32`).
3. **Kernel Fusions `#7`, `#19`, `#20` (`29fa308`, receipt `gpu-gate-29fa308.d6eac6eb5803.tsv`):**
   - **`#7`:** Added `emit_dit_qknorm_rope128` (4→1 dispatches/block = `-114` dispatches/step) and `emit_dit_res_gate_add` (2→1 = `-38` dispatches/step) across all 38 FLUX.3 blocks.
   - **`#19`:** Added `emit_gguf_q6_k_gemm_bias` (`buf 17 = bias_va`, zero extra push constants or K-loop registers) + `vko_disp_wt_bias`, eliminating `~4,224+` separate `ltx_add_dit_bias` dispatches per 8-step LTX-2.5 clip.
   - **`#20`:** Added GPU `emit_g4_save_layer_t` performing RMSNorm + direct `[49,3840] → [3840,49]` transposed scatter into `LTX_W_HIST`, removing `49×2×T` sync DMAs and the full CPU transpose.

4. **Step 10 Pure-Win Completions (`#20`, `#8`, `#7`, `#21`, `#6`):**
   - **`#20` (Complete):** Added GPU `emit_g4_rope` (NeoX RoPE `hd=256/512`) and `emit_g4_attn` (unscaled causal GQA `hd=256/512`, 8-warp `SHFL.BFLY`) + batched `g4_embed_tokens` + precomputed sliding/global RoPE tables, eliminating the entire CPU Gemma-4 attention bottleneck (`ltx25` warm new-prompt **`6.79s → 4.81s` (`-1.98s`, `1.41×`)**).
   - **`#8` (Complete):** Added `vk_cmd_submit_async` / `vk_cmd_wait_async` (`qmd_v3.om`, `vk_ops.om`) and double-buffered `VK_BUF_LORA` (`2 × 1 GiB`) so Copy Engine (`0xC7B5`) streams chunk `c+1` (4 Gemma-4 layers) and projection tile `t+1` (`192.67 MiB`) concurrently while Compute Engine (`0xC9C0`) executes chunk `c` / tile `t` (`ltx25` cold start **`13.71s → 8.70s`**, `8.46s` via daemon).
   - **`#7` (Complete):** Added load-time contiguous `QKV` weight packing in `flux3_vk.om` + fused `emit_dit_qkv_norm_rope128` (`spv_dit.om`), collapsing 3 QKV GEMMs + 4 Norm/RoPE (`7` dispatches, `3×` `XMOD` reads) into **2 dispatches** (`1` `N=9216` `Q8_0` GEMM + `1` fused split/norm/RoPE; `flux3` warm `512²` **`686 ms`**, **`655 ms`** via daemon).
   - **`#21` (Complete):** Added `vk_cmd_nobar` in `qmd_v3.om` to skip full L1/L2/I$/T$ invalidations and `L1_SYSMEMBAR` on guaranteed-independent dispatches (disjoint AdaLN segments, parallel `attn_out`/`mlp_in`, independent `Q/K/V` and `Q/K` norms/RoPE) across `flux3_vk.om` and `ltx25_vk.om` (`ZERO_XID`, `ltx25` warm new-prompt **`4.75s`**).
   - **`#6` (Complete):** Added persistent warm-VRAM CLI daemon (`--daemon` / `--daemon-stop`) using lock-free portable mailbox IPC (`cache/daemon/<model>.*`), so one-shot `./omegapulsar --agent` calls automatically reuse warm VRAM (**`flux3` `0.66s` (`655 ms`)**, **`ltx25` `2.28s` (`2260 ms`)** wall-clock; clean fallback to direct worker spawn when no daemon is running; `OS_CROSS_COMPILE_TEST 3/3 PASS`).

| Metric (Stock RTX 4090, `sm_89`, `dirty=0`) | `1.0.0` (`ca47f33`) | Step 9 (`29fa308`) | **Step 10 (`#6–#8, #20–#21`)** | Total Improvement vs `1.0.0` |
|---|---:|---:|---:|---|
| **`flux3-klein` `512²` 4-step (warm / `--daemon` 1-shot)** | `1,002 ms` | `689 – 732 ms` | **`655 – 686 ms`** (`0.66s` CLI) | **`1.46–1.53×` faster** *(4.3× vs cold CLI)* |
| **`flux3-klein` `1024²` 4-step (warm)** | `3,061 ms` | `2,467 ms` | **`2,470 – 2,502 ms`** | **`1.24×` faster** (`-591 ms`) |
| **`ltx25-22b` `512×320` 9f cold start** | `13,710 ms` | `13,710 ms` | **`8,460 – 8,700 ms`** | **`1.58–1.62×` faster** (`-5.0s`) |
| **`ltx25-22b` `512×320` 9f warm (video / `--daemon` 1-shot)** | `3,324 ms` | `2,326 ms` | **`2,249 – 2,280 ms`** | **`1.48×` faster** (`-1.08 s`) |
| **`ltx25-22b` `512×320` 9f warm (+ BigVGAN audio)** | `5,010 ms` | `4,573 ms` | **`4,573 ms`** | **`-437 ms`** |
| **`ltx25-22b` `512×320` 9f warm (new prompt)** | `7,116 ms` | `6,791 ms` | **`4,740 – 4,800 ms`** | **`1.50×` faster** (`-2.38 s`) |
| **`ltx25-22b` Max Resolution & Clip Length** | `832×512` · `49f` (`2.0 s`) | `1024×640` HD · `256f` | **`1024×640` HD · `256f` (`10.67 s`)** | **`1.5×` res · `5.2×` length · `-672 MiB` VRAM** |
| **`ltx25-22b` `145f` (`6.04 s`) chained + audio** | Blocked (`49f` cap) | `34.0 s` cold (`24.1 s` warm) | **`24.1 s` warm** | **`VISUALLY_VERIFIED` · `spv2mp4 --verify PASS`** |

---

## 8. Master Optimization Status (`#1–#30`) & Remaining System Bottlenecks

Across `1.0.0–1.7.0` (`b106719` / `8618f16`), all **`#1–#9`**, **`#11`**, **`#13–#14`**, **`#16–#22`**, **`#24–#25`**, and **`#26–#30`** have landed on `main` and passed live RTX 4090 qualification (`13/13` live GPU suites + `FP8_LOADER_TEST`, `9/9` runnable `test-gpu` receipt `b106719`, `38/38` `spec/REQS.tsv`, `14/14` auto-built static ELFs + `4/4` GPU workers). Only precision/compiler architecture options (`#10` BF16 activations, `#12` remaining `UR` uniform datapath, `#15` opt-in TeaCache, `#23` FP16-accum HMMA) and genuinely future hardware/streaming items (`>16 MiB` mmap Safetensors streaming for multi-GB FP8/NVFP4 checkpoints; live silicon qualification on `sm_86`, `sm_120`, AMD RDNA 3/4, Intel Arc Xe2, and Apple Silicon AGX — all `BLOCKED_HARDWARE`) remain.

| Rank | Optimization | Layer | Status & Verified Impact (or Remaining Target) |
|---:|---|---|---|
| **1** | Coalesced `Q8_0`/`Q6_K` `shB` loader | Shader | **`DONE (PASS)` (`f705ae0`, S1):** `Q8_3K 68→46 ms`, `Q6K_4K 156→105 ms` |
| **2** | **Full-VRAM `ltx25-22b` `Q6_K` DiT + VAE residency** | Worker (`ltx25_vk.om`, `ltx25_worker.om`) | **`DONE (PASS)` (`e30f7f9`, S8b):** Cold `28.56s → 10.62s` (`2.69×`), 8 DiT steps `22.45s → 2.85s` (`7.88×`), warm `7.12s` new / **`3.32s`** same prompt, bit-exact `0 ULP` |
| **3** | **Async `2 × 16 MiB` (`32 MiB`) ping-pong `STAGE` + lazy VAE encoder** | Runtime (`nvrm_ctx.om`, `qmd_v3.om`, `vk_diff_rt.om`) | **`DONE (PASS)` (`f4236b4`, S8a):** Cuts `flux3` cold load `4.56s → 3.015s` (`-1.55s`), warm `1.002s` *(note: `256 MiB` regressed `+688 ms`)* |
| **4** | Direct `SHFL.BFLY` (`0x7f89`/`0x7389`) in `AttnHd128`/Norms | Compiler + Shader | **`DONE (PASS)` (`7517cc8`, S2):** `ATTN 502→275 ms`, `1024² -13s`, `ltx25 →72.4s` |
| **5** | Live-range regalloc + anti-WAR reuse (`64→40r`) | Compiler (historical `vk_rt.om` → `sm89_regalloc.om`) | **`DONE (PASS)` (`e770053`, S3):** `+24` free GPRs enabling Steps 4–7 |
| **6** | Persistent warm-VRAM CLI daemon (`--daemon` / `--daemon-stop`) | CLI (`01_rt.om`, `03_config.om`, `05_worker.om`, `06_presets.om`) | **`DONE (PASS · VISUALLY_VERIFIED)`:** Lock-free mailbox IPC in `cache/daemon/` lets one-shot `--agent` CLI calls hit **`0.66s` (`flux3`)** and **`2.28s` (`ltx25`)** (`3.7–4.3×` faster than cold CLI; `OS_CROSS_COMPILE_TEST 3/3 PASS`) |
| **7** | Fused `QKV` GEMM + fused elementwise (`QKV-Norm-RoPE128`, `QK-RMSNorm+RoPE128`, `ResAdd+GateAdd`) | Shaders + Workers (`spv_dit.om`, `flux3_vk.om`) | **`DONE (PASS · VISUALLY_VERIFIED)`:** Load-time contiguous `QKV` packing + `emit_dit_qkv_norm_rope128` (`7 → 2` dispatches/block, `1×` `XMOD` read) + `emit_dit_res_gate_add` (`flux3 512²` **`655–686 ms`**, `1024²` **`2.47s`**) |
| **8** | Async Copy (`0xC7B5`) + Compute (`0xC9C0`) overlap (`2×1 GiB` `LORA` ping-pong) | Runtime + Worker (`qmd_v3.om`, `vk_ops.om`, `ltx25_vk.om`) | **`DONE (PASS · VISUALLY_VERIFIED)`:** `vk_cmd_submit_async`/`vk_cmd_wait_async` overlaps 4-layer Gemma-4 streaming + 12 video/audio projection tiles (`192.67 MiB` each) across Copy & Compute engines (`ltx25` cold **`13.71s → 8.46–8.70s`**) |
| **9** | Direct `SM_89` Tensor-Core Tiled FlashAttention-2 (`AttnHd128`) | Compiler + Shader | **`DONE (PASS)` (`b77ea9b`, S6):** `ATTN 271→6 ms` (`80.5×` vs S0), `1024² 21.86→5.31s` (`127.2 TF`) |
| **10** | `BF16` intermediate activations & KV cache | Shaders + Workers | `PROPOSED` *(deferred — preserves full `FP32` residual quality)* |
| **11** | Direct `SM_89` Tensor-Core `K0_BF16` + `AttnHd512` FA2 + `GroupNorm` + `Conv3D` | Shaders + Runtime | **`DONE (PASS)` (`20b4dad`, S7):** **`143.23 TF`**, `Flux2 VAE 5.8–7.4×`, `512² →1.02s`, `1024² →3.06s`, `ltx25 →29.63s` |
| **12** | Ada Uniform Datapath (`UR0..UR63`, `ULDC`, `UIADD3`) / Loop-Live GPR Reduction | Compiler + Shaders (`sm89_enc.om`, `spv_sm89_cc.om`, `spv_dit.om`, `spv_gguf.om`) | **`PARTIAL (PASS · VISUALLY_VERIFIED)`:** Reloading `M`/`N`/`offC` from `CB0` in `Q6_K` & `Q8_0` epilogues freed 3 loop-live GPRs (`ltx25` warm 9f video **`2.25s → 2.21s`**); full `UR` uniform datapath remains `PROPOSED` |
| **13** | `4×4` Register-Blocked `64×64` FP32 GEMM + `LDG/LDS/STS.128` | Compiler + Shader | **`DONE (PASS)` (`e886a6a`, S4):** `Q8_9K 29.0 TF`, `Q6K_4K 26.4 TF` (`12×`), `ltx25 →39.36s` |
| **14** | Direct `SM_89` Tensor-Core `HMMA.16816.F32.BF16` + `LDSM.16.M88.4` GEMMs | Compiler + Shader | **`DONE (PASS)` (`50798c6`, S5):** `Q8_3K 72.9 TF`, `Q8_9K 80.6 TF`, `Q6K_4K 61.8 TF`, `512² →2.55s` |
| **15** | TeaCache / First-Block Residual Caching *(opt-in approximate)* | Worker (`ltx25_worker.om`) | `PROPOSED` *(deferred — approximate speed-vs-quality tier, strictly opt-in)* |
| **16** | **Batch `flux3_worker.om` sync DMA storms** (`fw_upload_flux3_rope` `2,112–8,256× → 2×`; row-by-row VAE `vk_download` `512–1,024× → 1×`; batched prompt/latent/txt stage DMAs) | Worker (`flux3_worker.om`) | **`DONE (PASS · VISUALLY_VERIFIED)` (`0 ULP` bit-exact):** Combined with `#17`, cuts `flux3 512²` warm `1,002 → 689 ms` (`1.45×`) and `1024²` warm `3,061 → 2,483 ms` (`1.23×`) |
| **17** | **Raise QMD batch flush cap (`64 → 2048`), cache `f3BlkTi`, & 256-entry LUT `png_crc32` + hoisted Adler32** | Workers + Runtime (`flux3_vk.om`, `vk_ops.om`, `qwen3_vk.om`, `vk_diff_rt.om`, `png_out.om`) | **`DONE (PASS)` (`0 ULP` bit-exact):** Submits full steps in 1 GPFIFO doorbell, eliminates 304×/step linear GGUF scans, speeds PNG CRC32/Adler32 (see `#16` combined gains) |
| **18** | **Precompute 3-phase polyphase table in `BigVGAN-v2` `16→24 kHz` resampler** | Audio Worker (`ltx25_audio.om`) | **`DONE (PASS)` (`0 ULP` bit-exact):** 48-tap precomputed `3:2` table eliminates `~2.1M` software `f64` trig calls; expanded `l2aPcm`/`l2aMel` buffers for up to `10.9s` 24 kHz stereo audio |
| **19** | **Fold bias addition into `Q6_K` GEMM epilogue (`buf 17` = `bias_va`)** | Shaders + Worker (`spv_dit.om`, `vk_ops.om`, `ltx25_vk.om`) | **`DONE (PASS · VISUALLY_VERIFIED)`:** Eliminates `~4,224+` separate `ltx_add_dit_bias` dispatches/clip (`ltx25` warm 9f video **`3.32s → 2.33s` (`1.43×`)**, with BigVGAN audio **`5.01s → 4.57s`**) |
| **20** | **Move `Gemma-4 12B` CPU attention, layer-history norm & `[49,3840]` transpose to GPU** (`emit_g4_save_layer_t`, `emit_g4_rope`, `emit_g4_attn`) | Worker (`ltx25_vk.om`) | **`DONE (PASS · VISUALLY_VERIFIED)`:** GPU `emit_g4_save_layer_t` + `emit_g4_rope` + `emit_g4_attn` (unscaled causal GQA `hd=256/512`) + batched `g4_embed_tokens` cut `ltx25` warm new-prompt **`7.12s → 4.75s` (`1.50×`, `-2.37s`)** |
| **21** | **Relax `DEPENDENT_QMD0` full L1/L2 cache flush (`0x13`) between independent kernels** | Runtime (`qmd_v3.om`, `flux3_vk.om`, `ltx25_vk.om`) | **`DONE (PASS · VISUALLY_VERIFIED)` (`ZERO_XID`):** `vk_cmd_nobar` skips `INVALIDATE_SHADER_DATA/TEX/INST` and `L1_SYSMEMBAR` on guaranteed-independent dispatches |
| **22** | **Repack `Q8_0` scales separately for aligned weight loads (`emit_q8_repack_buf` + `emit_gguf_q8_0_split_gemm_buf`)** | Shader + Loader (`spv_gguf.om`, `flux3_vk.om`) | **`DONE (PASS · VISUALLY_VERIFIED)`:** On-GPU 17-word pair repacker splits raw 34B `Q8_0` blocks into aligned 32B quants + 2B fp16 scales at 908 GB/s, cutting 4 unaligned `LDG.E` + 2 `PRMT`s → 3 aligned `LDG.E` (`flux3` warm `512²` **`675 ms`**, `1024²` **`2.45s`**) |
| **23** | **Opt-in `HMMA.16816.F16.F16` (`330.3 TFLOPs` `AD102` roof)** | Compiler + Shaders (`sm89_enc.om`, `spv_sm89_cc.om`, `spv_gguf.om`) | `PROPOSED` *(deferred — accuracy-gated; preserves `FP32` accumulation)* |
| **24** | **Temporal-tiled 3D Video VAE decode + lift `tLat`/`Tv` & `l2aPcm` caps** | Workers (`ltx25_vae.om`, `ltx25_worker.om`, `ltx25_audio.om`, `models/ltx25-22b.tsv`) | **`DONE (PASS · VISUALLY_VERIFIED)`:** `chunkT <= 5` (stride `3`, 8-frame linear cross-fade) cuts `ltx25` `WORK` VRAM `2,816 → 2,112 MiB` (**`-704 MiB`**), lifts `max_frames` `49 → 193` (`Tv <= 4096`, `Ta <= 256`); verified `97f` (`4.04s`) + audio (`spv2mp4 --verify PASS`) |
| **25** | **Autoregressive Latent I2V Chaining** *(reuses `f3dc11b` latent-space 3D VAE I2V)* | Worker (`ltx25_worker.om`, `models/ltx25-22b.tsv`) | **`DONE (PASS · VISUALLY_VERIFIED)`:** Chains segments directly in latent space (`max_frames` `193 → 256` within ADR-0007, concatenated BigVGAN-v2 audio); verified `512×320` **`145f` (`6.04s`)** (`spv2mp4 --verify PASS`) |
| **26** | **`HMMA.16816` `O(N)` VRAM `D=128` Tiled FlashAttention-2** (`emit_flash_attn_hmma128_buf`) | Compiler + Worker ([`spv_flash_attn.om`](../src/gpu/spv_flash_attn.om), `flux3_vk.om`) | **`DONE (PASS)` (`1.7.0` / `2034baa` → `b106719`):** Wired as `mode=2` (`OMEGAPULSAR_FLASH_ATTN`); `vk_flash_attn_hmma_test` live RTX 4090 **`1446 µs → 75 µs` (`19.3×` speedup)** at `T=256, H=4`, `max_abs_err=0.000154`, `4/4` mutants, `ZERO_XID` |
| **27** | **Live `FP8` (`E4M3FN`) & `NVFP4` (`E2M1`+`E4M3`) Safetensors Loaders** | Loaders + Workers ([`fp8_loader.om`](../src/gpu/fp8_loader.om), [`nvfp4_loader.om`](../src/gpu/nvfp4_loader.om), [`spv_fp8.om`](../src/gpu/spv_fp8.om), [`spv_nvfp4.om`](../src/gpu/spv_nvfp4.om)) | **`DONE (PASS)` (`1.6.0–1.7.0`):** End-to-end auto-detect & zero-host-FP32-expansion loading in `flux3_vk.om` (WT0 & WT1/LORA), `ltx25_vk.om`, `flux3_worker.om`, `ltx25_worker.om`; `FP8_LOADER_TEST` (`0.000000` err, `11/11` mutants), `nvfp4_loader_test` (`0.000004` err, `54–94 µs`, `6/6` mutants), `e2e_fp8_nvfp4_ckpt_test` (**`52 µs`** FP8 / **`54 µs`** NVFP4, `0.000000`/`0.000006` err, `5/5` mutants) |
| **28** | **Shared DiT Ops (`RMSNorm` / `RoPE` / `SwiGLU` / `AdaLN-Zero`)** | Shaders + Workers ([`spv_dit_ops.om`](../src/gpu/spv_dit_ops.om), `dit_ops.om`) | **`DONE (PASS)` (`1.6.0–1.7.0`):** Wired across all `4/4` workers; `vk_dit_ops_test` (`1.2e-7..3.6e-7`), `dit_ops_wiring_test` (`6/6` mutants), `./bin/gpu-bench` (`54.92/88.81/50.42/58.63 µs`, `9/9` `PASS`) |
| **29** | **Dual-Engine Async Copy (`0xC7B5`) + Compute (`0xC9C0`) `Stream-DMA` Overlap** | Runtime + Workers ([`stream_dma.om`](../src/gpu/stream_dma.om), [`nvrm_ctx.om`](../src/gpu/nvrm_ctx.om)) | **`DONE (PASS)` (`1.7.0` / `2034baa` → `b106719`):** Double-buffered H2D+compute fence/epoch state machine + non-blocking hardware semaphore fence queries; `stream_dma_overlap_test` live RTX 4090 **`18686 µs → 14603 µs` (`1.28×`)**, **`0 ULP` error**, `5/5` mutants; `stream_dma_wiring_test` (`<=16384 MiB` auto-trigger, `5/5` mutants) |
| **30** | **Zero-`/bin/sh` `pack-tar`, Embedded Bezier Font & Zero-Wake UI (`13/13` GPU Suites)** | Core + UI (`tools/pack_tar.om`, `03b_embedded_font.om`, `05_plat_common.om`, `05b_dirty_tile.om`) | **`DONE (PASS)` (`1.6.0–1.7.0`):** Pure-OM deterministic POSIX ustar `bin/pack-tar` (`0` `/bin/sh`), `8.3 KB` embedded filled Bezier Noto Sans font (`0` `/usr/share/fonts` opens), live Wayland & DRM zero-wake `IDLE` (`tmo=-1`) + `16×16` dirty-tile damage (exact `UI_STATE idle 216044363868063878`), and `13/13` live RTX 4090 GPU suites + `FP8_LOADER_TEST` |

### Completed Execution Order (`1.0.0 → 1.7.0`) & Remaining Open Items
1. ~~**Zero-risk `0 ULP` quick-win bundle (`#16 + #17 + #18`):**~~ **`DONE (PASS)`** (`flux3 512²` warm `1.00s → 0.69s`, `1024²` `3.06s → 2.48s`, `BigVGAN-v2` 3-phase LUT).
2. ~~**Full Quality Audit (`Q1–Q7` + `#24` + `#25`):**~~ **`DONE (PASS · VISUALLY_VERIFIED)`** — `flux3` 512-token exact BPE + `DPM++ 2M` + TPDF dithering; `ltx25` `--neg` + connector-matched video/audio CFG + temporal-tiled 3D VAE (`-672 MiB` VRAM) + 2-stage `1024×640` HD refine + autoregressive latent I2V chaining (`max_frames=256`).
3. ~~**Warm compute fusion (`#7 + #19 + #21`):**~~ **`DONE (PASS)`** (`flux3 512²` **`655–686 ms`**, `1024²` **`2.47s`**; `ltx25` warm 9f video **`2.25s`**).
4. ~~**`LTX-2.5` prompt-encoder acceleration (`#20 + #8`) + warm CLI daemon (`#6`):**~~ **`DONE (PASS)`** (`ltx25` cold **`13.71s → 8.46–8.70s`**, warm new-prompt **`7.12s → 4.75s`**, `--daemon` one-shot CLI **`0.66s` `flux3` / `2.28s` `ltx25`**).
5. ~~**Lossless weight-layout & GPR tuning (`#22` + `#12` partial) + seamless `>5 s` long-clip video (`Q8` + `Q9`):**~~ **`DONE (PASS · VISUALLY_VERIFIED)`** — on-GPU split-`Q8_0` repacking (`flux3 1024²` **`2.45s`**, `512²` **`675 ms`**), `Q6_K`/`Q8_0` epilogue `CB0` reload (`ltx25` warm 9f **`2.21s`**), `Q8` multi-frame latent overlap conditioning (`2–3` clean latent frames), and `Q9` MultiDiffusion temporal windows (`145f` `6.04 s` clip, `spv2mp4 --verify PASS`).
6. ~~**`1.6.0–1.7.0` Direct Kernel, Loader, Stream-DMA & Studio Foundations (`#26–#30`):**~~ **`DONE (PASS)`** — `HMMA` `O(N)` FlashAttention-2 (`19.3×`), live `FP8`/`NVFP4` Safetensors loaders (`52/54 µs`), shared DiT ops (`spv_dit_ops.om`), dual-engine `Stream-DMA` overlap (`1.28×`, `0 ULP`), zero-`/bin/sh` `pack-tar`, embedded Bezier font, zero-wake UI, and `13/13` live RTX 4090 GPU suites + `FP8_LOADER_TEST` + clean receipt `b106719` (`9/9` runnable `test-gpu` `PASS`).
7. **Genuinely Remaining Future Items:**
   - **`>16 MiB` `mmap` Safetensors Streaming:** [`fp8_loader.om`](../src/gpu/fp8_loader.om) and [`nvfp4_loader.om`](../src/gpu/nvfp4_loader.om) currently parse from an in-memory buffer with a `16 MiB` (`16,777,216 B`) header ceiling; streaming `mmap` slice loading is needed for multi-GB standalone FP8/NVFP4 checkpoints.
   - **Live Multi-Vendor / Multi-Arch Hardware Bring-Up (`BLOCKED_HARDWARE`):** Direct backends for NVIDIA `sm_86`, Blackwell `sm_120`, AMD RDNA 3/4 (`/dev/kfd`), Intel Arc Xe2 (`DRM_IOCTL_XE_*`), and Apple Silicon AGX (`G13–G16`) are host-verified (`PASS`), awaiting `./build test-gpu` qualification on target silicon.
   - **Deferred Compiler/Precision Options:** Full Ada `UR0..UR63` uniform datapath (`#12` remainder), `BF16` intermediate activations (`#10`), opt-in TeaCache (`#15`), and opt-in `FP16`-accum `HMMA` (`#23`).

### 8.1 Post-`1.0.0` Quality Audit & Fidelity Backlog (`Q1–Q9` — `9/9 DONE`)

Direct code + checkpoint metadata audit (`ltx-2.5-video-vae-conv-bf16.safetensors` verified non-residual decoder, residual encoder, `timestep_conditioning: False`):

| ID | Model | Quality Finding / Upgrade | Source | Impact · Effort | Status |
|---|---|---|---|---|---|
| **`Q1`** | `flux3-klein` | **Fix silent 128-token prompt truncation:** Raised `fw_encode_qwen3_one`, `qw_forward_flux3_8layers`, `F3_W_TXT` (`48 MiB`), and host buffers from `128 → 512` tokens (preserving closing `<\|im_end\|>` template tokens) + batched Qwen3 layer downloads. | `src/gpu/flux3_worker.om`, `src/gpu/qwen3_vk.om`, `src/gpu/flux3_vk.om` | **HIGH** · Low | **`DONE` (`VISUALLY_VERIFIED`)** |
| **`Q2`** | `flux3-klein` | **Exact BPE merge-rank tokenization:** Loaded all `151,387` `tokenizer.ggml.merges` into a 512K merge-rank hash table (`qb_bpe_word`) with greedy fallback; verified crisp `OMEGA PULSAR` neon typography. | `src/gpu/qwen_bpe.om` | **MEDIUM** · Medium | **`DONE` (`VISUALLY_VERIFIED`)** |
| **`Q3`** | `flux3-klein` | **`DPM++ 2M` 2nd-order multistep solver + subtle TPDF dithering:** Added `--sampler dpmpp_2m` (1× DiT/step, variable-step Adams-Bashforth 2 reusing `fwV1`) + deterministic `±0.5` LSB TPDF dithering before `F32 → u8` rounding. | `src/gpu/flux3_worker.om` | **LOW–MED** · Low | **`DONE` (`VISUALLY_VERIFIED`)** |
| **`Q4`** | `ltx25-22b` | **Fix `--neg` & connector-matched video+audio CFG:** Wired `wioNeg` through `worker_io.om` + `gt_encode_buf`, routed negative/uncond embeddings through both 8-block video & audio connectors (`1024` tokens), and applied CFG to both video & audio streams when `cfg > 1.01` + lifted `Tv` clamp `3072 → 4096`. | `src/gpu/worker_io.om`, `src/gpu/gguf_tok.om`, `src/gpu/ltx25_worker.om` | **HIGH** *(when `cfg > 1`)* · Low–Med | **`DONE` (`VISUALLY_VERIFIED`)** |
| **`Q5`** | `ltx25-22b` | **2-stage spatial latent upscale / refine past `832×512`:** Stage-1 base motion pass + Catmull-Rom 2× spatial latent upsample (`lxw_upsample_lat2x`) + 3-step distilled HD refine (`0.421875 → 0.0`) + `288 MiB` `L2V_W_IM` (`WORK = 2,144 MiB`, still `-672 MiB` vs `1.0.0`); verified `1024×640` HD + zero warm HD→SD state bleed. | `src/gpu/ltx25_worker.om`, `models/ltx25-22b.tsv` | **HIGH** · Med–High | **`DONE` (`VISUALLY_VERIFIED`)** |
| **`Q6`** | `ltx25-22b` | **Long-clip coherence via Autoregressive Latent I2V Chaining (`#25`):** Chains segments directly in latent space (conditioning each segment on the previous segment's final denoised latent frame + concatenated BigVGAN-v2 audio) up to `max_frames=256`; verified `145f` (`6.04s`) seamless clip. | `src/gpu/ltx25_worker.om`, `models/ltx25-22b.tsv` | **HIGH** *(>5s clips)* · Low | **`DONE` (`VISUALLY_VERIFIED`)** |
| **`Q7`** | `ltx25-22b` | **Gemma-4 prompt formatting & pre-clamp `F32` temporal-tile blending:** Pre-clamp `F32` temporal-tile blending (`lxwTailF32`) landed; confirmed raw `<bos>` (`2`) matches LTX-2.5's official Gemma text-encoder conditioning. | `src/gpu/ltx25_worker.om` | **LOW–MED** · Low | **`DONE` (`VISUALLY_VERIFIED`)** |
| **`Q8`** | `ltx25-22b` | **Multi-Frame Latent Overlap Conditioning (`>5 s` clips):** Extended `#25` clean conditioning (`ltxCondToks`, `sigma=0`) from `1` latent frame to the last **`2–3` latent frames** (`~0.7–1.0 s` of motion) for HD / fallback chained segments on 24 GB VRAM. | `src/gpu/ltx25_worker.om` | **HIGH** *(>5s clips)* · Low–Med | **`DONE` (`VISUALLY_VERIFIED`)** |
| **`Q9`** | `ltx25-22b` | **Per-Step Overlapping Temporal Windows (MultiDiffusion / FreeNoise):** Runs overlapping 5 s windows (`~50%` overlap, smooth tent weights) at every denoising step for **both video & BigVGAN audio** and decodes the full latent in one continuous temporal-tiled 3D VAE pass; verified `512×512` **`145f` (`6.04 s`)** in `33.97 s` cold with zero visible seam (`spv2mp4 --verify PASS`). | `src/gpu/ltx25_worker.om` | **HIGH** *(>5s clips)* · Medium | **`DONE` (`VISUALLY_VERIFIED`)** |

---

## 9. Threats to Validity, Precision Contract & Scope Limitations

1. **Single-Architecture Live Hardware Scope:** Live GPU execution, receipts (`b106719`), and `SM_89` SASS encodings are qualified exclusively on one `NVIDIA GeForce RTX 4090` (`sm_89`, Ada Lovelace) running Linux x86-64 with NVIDIA Open Kernel Module `620.85.02`. Other architectures (`sm_86`, `sm_120`, AMD RDNA 3/4, Intel Arc Xe2, Apple Silicon AGX) have host-verified foundations (`PASS`) and remain `BLOCKED_HARDWARE` on live silicon (`NOT_RUN` where unexercised).
2. **Numerical Precision Shift (`Steps 0–4` vs `Steps 5–7` / `1.7.0`):** `Steps 0–4` preserve `59.93–59.99 dB` `FP32` parity against NVIDIA's Vulkan ICD; `Steps 5–7` quantize MMA inputs to `BF16` with `FP32` accumulation (`45.93–46.33 dB` PSNR, `MAE 0.438/255`, `72.35%` exact RGB). In `1.7.0`, `HMMA` `FlashAttention-2` (`D=128`) achieves `max_abs_err=0.000154`, live `FP8` / `NVFP4` Safetensors loaders achieve `0.000000` / `0.000004..0.000006` error, and dual-engine `Stream-DMA` overlap preserves `0 ULP` parity. `ltx25-22b` video outputs passed `spv2mp4 --verify` and visual inspection, though frame-by-frame numerical PSNR against Stage 1 video frames has not been computed.
3. **Sample Size, Compiler Pin & Codebase Standards (`1.8.0`):** Historical Step 7 (`20b4dad`) and Step 0 (`73d1d1e`) warm runs report `n=3` mean ± stddev (`CV = 1.25%` at `512²`, `1.76%` at `1024²`), whereas intermediate ablation steps (`Steps 1–6`) report single-run or `n=2–3` means without error bars. Historical `Step 0–7` benchmarks used `omc 2.1.2` (`db88a7b3`), while [release/CURRENT.tsv](../release/CURRENT.tsv) pins **`omc 2.1.7`** (`e0589639a33a7f3abefa8d7de56f1b1ae548695a33b21530be8d82e488907ec9`), verified across **`47/47` `spec/REQS.tsv`** (`SPEC_AUDIT_TEST PASS rows=47`), **`138/138` `src/UNITS.tsv` units / `9` zero-syscall pure leaves** (`LAYER_AUDIT_TEST PASS`), **`3/3` cross-OS compile** (`OS_CROSS_COMPILE_TEST PASS` on `x86linux`, `a64linux`, `a64macos`), **`RELEASE_GATE PASS`** (`18/18`, `17/17` mutants), **`UB_AUDIT_TEST PASS`** (`127/127`), and **`OMC_STANDARD_TEST PASS`** (`0` unbounded `while` loops).
4. **100% Pure-Omega Build, Gates & Packaging (`0` `.sh` / `0` `Makefile` / `0` Python):** Since `1.6.0–1.7.0`, `./build all`, `./build check`, `./build receipts`, `./build release-gate`, `./build test`, `./build report`, and deterministic release packaging via `bin/pack-tar` execute in **100% Pure Omega** (`0` `.sh` scripts, `0` `Makefile`, `0` Python, `0` `/bin/sh` calls).

---

## 10. References & Prior Art

1. **cudapp — Direct Userspace-Free CUDA/NVRM GPU Execution Reference:** Zenodo Record `23677465` (`cudapp-paper.pdf`), https://zenodo.org/records/23677465
2. **NVIDIA Open GPU Kernel Modules (NVRM / UVM / `NVC9C0_QMDV03_00` / `AMPERE_DMA_COPY_B` ABI):** https://github.com/NVIDIA/open-gpu-kernel-modules
3. **FlashAttention-2:** Tri Dao, *"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"*, ICLR 2024 (arXiv:2307.08691).
4. **Omega Language & Compiler (`omc`):** Drake Stapleton, `omega-compiler` (`v2.1.0`–`v2.1.4`), https://github.com/drakestapleton/omega-compiler · https://omegese.com/

---

## 1.7.0 Live RTX 4090 Kernel & Receipt Addendum (`b106719`)

![OmegaPulsar 1.7.0 Direct-to-Silicon Kernel Speedups on RTX 4090](bench-kernels-170.svg)

### Clean-Commit RTX 4090 Receipt (`evidence/gpu-gate-b106719.d9348df32906.tsv`)

- **Receipt:** [`evidence/gpu-gate-b106719.d9348df32906.tsv`](../evidence/gpu-gate-b106719.d9348df32906.tsv) (`git_head=b106719`, `dirty=0`, `suite=full`, `timestamp_utc=2027-01-02T14:07:50Z`, `9/9` runnable `PASS`, `08_f3_lora` `BLOCKED_HARDWARE`, `GPU_FEATURE_MATRIX_TEST PASS` in `1m42s`, `ZERO_XID`).

| Case ID | Model | `bench/HISTORY.tsv` Time | Artifact Bytes | SHA-256 (prefix) | Verdict |
|---|---|---:|---:|---|---|
| `01_f3_base_512` | `flux3-klein` | `5138 ms` | `787072` | `98668408b53b3740` | `PASS` |
| `02_f3_base_1024` | `flux3-klein` | `6842 ms` | `3147060` | `fc5e2c1c334b488a` | `PASS` |
| `03_f3_ref` | `flux3-klein` | `6365 ms` | `787072` | `f541e947da271d5c` | `PASS` |
| `04_f3_mask` | `flux3-klein` | `5435 ms` | `787072` | `ebdab9a835271897` | `PASS` |
| `05_f3_mask_ref` | `flux3-klein` | `5611 ms` | `787072` | `3c0f0fa4352f8c3f` | `PASS` |
| `06_f3_neg_autocfg` | `flux3-klein` | `8313 ms` | `787072` | `6d3c4e13c311295c` | `PASS` |
| `07_f3_up2x` | `flux3-klein` | `5316 ms` | `3147060` | `cfe6c77f80f4220b` | `PASS` |
| `08_f3_lora` | `flux3-klein` | — | `0` | `none` | `BLOCKED_HARDWARE` |
| `09_ltx_t2v` | `ltx25-22b` | `22889 ms` | `2278768` | `74b80bbb003c9700` | `PASS` |
| `10_ltx_i2v` | `ltx25-22b` | `23927 ms` | `2278768` | `f7b6a499badbba85` | `PASS` |

### Live `./bin/gpu-bench` Microbenchmarks (`--iters 20`, `9/9` `PASS`)

Measured directly on RTX 4090 (`sm_89`) via `./bin/gpu-bench --run --iters 20` (alongside the `b106719` baseline recorded in `README.md` / `docs/LAWS-STATUS.tsv`):

| Kernel | `M × N × K` | Iters | `b106719` Recorded (`µs/iter`) | Live Re-Run (`µs/iter`) | Verdict |
|---|---|---:|---:|---:|---|
| `fp8_gemm` | `64 × 64 × 128` | `20` | `86.17` | `84.63` | `PASS` |
| `nvfp4_gemm` | `64 × 64 × 128` | `20` | `94.29` | `95.41` | `PASS` |
| `flash_attn_noncausal` | `64 × 64 × 32` | `20` | — | `155.77` | `PASS` |
| `flash_attn_causal` | `64 × 64 × 32` | `20` | — | `151.00` | `PASS` |
| `flash_attn_d128` | `128 × 128 × 128` | `20` | `520.79` | `500.25` | `PASS` |
| `ditop_rmsnorm` | `16 × 128 × 1` | `20` | `54.92` | `53.21` | `PASS` |
| `ditop_rope` | `32 × 64 × 1` | `20` | `88.81` | `48.94` | `PASS` |
| `ditop_swiglu` | `2048 × 1 × 1` | `20` | `50.42` | `48.84` | `PASS` |
| `ditop_adaln_zero` | `16 × 128 × 1` | `20` | `58.63` | `79.49` | `PASS` |

### Verified `1.7.0` Kernel & Loader Measurements (`13/13` Live RTX 4090 Suites + `FP8_LOADER_TEST`)

| Optimization / Gate | Workload & Configuration | Measured Result | Accuracy / Mutants |
|---|---|---|---|
| **HMMA `FlashAttention-2` (`D=128`)** (`vk_flash_attn_hmma_test`) | `spv_flash_attn.om` `emit_flash_attn_hmma128_buf` (`mode=2` in `flux3_vk.om`, `O(N)` VRAM, `T=256, H=4`) | **`1446 µs → 75 µs`** (**`19.3×` speedup**) | `max_abs_err=0.000154` · `0` transpose · `4/4` mutants · `ZERO_XID` |
| **Live `FP8` & `NVFP4` Safetensors Loaders** (`e2e_fp8_nvfp4_ckpt_test`, `nvfp4_loader_test`, `FP8_LOADER_TEST`) | Auto-detect & zero-host-FP32-expansion across `flux3_vk.om` (`WT0` & `WT1/LORA`), `ltx25_vk.om`, `flux3_worker.om`, `ltx25_worker.om` | **`52 µs`** (`FP8`) · **`54–94 µs`** (`NVFP4`) | `fp8_err=0.000000` · `nvfp4_err=0.000004..0.000006` · `11/11` + `6/6` + `5/5` mutants |
| **Dual-Engine Stream-DMA Overlap** (`stream_dma_overlap_test`) | `AMPERE_DMA_COPY_B` (`0xC7B5`) + `ADA_COMPUTE_A` (`0xC9C0`) async double-buffered H2D+compute (`32 MiB` / `8` layers, `stream_dma.om` + `nvrm_ctx.om`) | **`18686 µs → 14603 µs`** (**`1.28×`** in `b106719`; live re-run `32595 → 28103 µs`) | `0 ULP` error · `5/5` mutants · `7` overlap cycles |

---

## 1.8.0 Waves 1–3 Summary (`4fae07a` → `effb2e1`)

Across three `1.8.0` waves (`omc 2.1.7`, `14/14` auto-built static ELFs + `4/4` GPU workers, `138/138` `src/UNITS.tsv` units with `9` pure leaves, `47/47` `spec/REQS.tsv` `SPEC_AUDIT_TEST PASS rows=47`, `20/20` live RTX 4090 GPU suites + `FP8_LOADER_TEST PASS` `ZERO_XID`, `12/12` live `./bin/gpu-bench PASS`, `RELEASE_GATE PASS` `18/18` + `17/17` mutants, `UB_AUDIT_TEST PASS` `127/127`, `OMC_STANDARD_TEST PASS`, `OS_CROSS_COMPILE_TEST PASS` `3/3`), OmegaPulsar broke the `165.15 TF` AD102 FP32-accum ceiling and consolidated multi-vendor IR codegen:

| Wave | Commit | Milestone & Modules | Verified Live RTX 4090 Measurements & Mutants |
|---|---|---|---|
| **Wave 1** | `4fae07a` | **1-Cycle `HMMA.16816.F16.F16` + Tensor-Core `FP8` & `NVFP4`** | `HMMA.16816.F16.F16` GEMM: **`224.25 TF`** (`4096³`), **`233.99–243.04 TF`** (`4096×4096×8192`), **`269.5 TF`** steady-state K-loop slope (`max_abs_err=0.0000`, `5/5` mutants). Tensor-Core `HMMA FP8 (E4M3FN)`: **`85.92 TF`** (**`47.60×`** vs scalar on `2048³`, `max_err=0.000000`, `4/4` mutants). Tensor-Core `HMMA NVFP4 (E2M1+E4M3)`: **`72.49 TF`** (**`37.25×`** vs scalar on `2048³`, `max_abs_err=0.000000`, `4/4` mutants). |
| **Wave 2** | `1cc77f4` | **Shared `spv_hmma_tile.om` + Live `SM_89` Quant Routing + `12/12` `gpu-bench`** (`src/gpu/spv_hmma_tile.om`, `dit_runtime.om`, `flux3_vk.om`, `ltx25_vk.om`, `spv_ir.om` → `spv_agx_cc.om`) | Extracted zero-syscall Layer-3 `src/gpu/spv_hmma_tile.om` (`-502` duplicated lines across `spv_fp8.om`/`spv_nvfp4.om`, `spv_hmma_tile_test PASS`, `5/5` mutants); wired live `SM_89` HMMA FP8 & NVFP4 auto-routing with seamless `K<32` & Vulkan 1.1 fallback (`live_hmma_quant_wiring_test PASS`, `6/6` mutants); expanded live `./bin/gpu-bench` to **`12/12 PASS`**; wired `spv_ir.om` → `spv_agx_cc.om`. |
| **Wave 3** | `effb2e1` | **`HMMA` F16 VAE GEMM + Live `ltx25` `Stream-DMA` Overlap + `4/4` `spv_ir.om` Backends** (`spv_diff_a.om`, `flux2_vae.om`, `ltx25_vae.om`, `ltx25_vk.om`, `spv_dit.om`, `spv_{sm120,rdna3,xe2,agx}_cc.om`) | Overflow-saturated 1-cycle `HMMA.16816.F16.F16` VAE GEMM (**`60.7–62.2 dB`** PSNR, **`1.15×–1.27×`** on `4096×1024×4608`, `5/5` mutants); live ping-pong `Stream-DMA` overlap in `ltx25_vk.om` (**`1.42×–2.40×`** H2D overlap, **`-0.91 s`** on live `ltx25-22b` 25f+audio with **100% bit-exact SHA-256**, `5/5` mutants); canonical `spv_ir.om` wired across **all `4/4` non-`sm89` vendor backends** (`SM120`, `RDNA3`, `XE2`, `AGX`; `spv_ir_all_backends_test PASS 4/4, 7/7 mutants`); `-478` duplicate `Q6_K` lines removed from `spv_dit.om`. |
