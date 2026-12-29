<div align="center">

# Expert Cache v5

**Run 26B–35B sparse MoE models at full speed on an 8 GiB laptop GPU.**

Rebased onto upstream [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`e7cf04479`) · Rolling Prefill · GPU/CPU Hybrid Cache · Direct Q8/Q4 Flash Attention · MTP Drafter Sharing

[![Base: llama.cpp](https://img.shields.io/badge/llama.cpp-e7cf04479-blue?style=flat-square)](https://github.com/ggml-org/llama.cpp/commit/e7cf04479)
[![Backend: CUDA](https://img.shields.io/badge/backend-CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white)](docs/build.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square)](LICENSE)

[Highlights](#highlights) · [How It Works](#how-it-works) · [Benchmarks](#benchmarks) · [What's New in v5](#whats-new-in-v5) · [Launch Profiles](#launch-profiles) · [Env Vars](#environment-variables) · [Build](#build)

</div>

---

> [!NOTE]
> **Disclosure:** This fork (based on upstream commit `e7cf04479`) was developed and benchmarked with AI assistance across `src/`, `ggml/`, `common/`, and `tests/`.

## Highlights

Measured on an **RTX 4060 Laptop GPU (8 GiB VRAM)** + **16 GiB RAM** with thermal-controlled runs (`<= 56°C` start temp):

| Model | Prefill (`pp4096`) | Decode (`tg`) | vs Upstream |
|:------|:------------------:|:-------------:|:------------|
| **Gemma 4 26B-A4B** (`UD-Q4_K_XL` + MTP) | **959.73 t/s** | **95.70 t/s** (`tg256`) | **+10.7%** prefill · **+28.3%** decode |
| **Qwen4 35B-A3B** (`UD-Q3_K_XL` + MTP) | **568.47 t/s** | **70.50 t/s** (`tg128`) | **+82.5%** prefill · **14.2x** decode |
| **Inkling-2-Mini** (`UD-Q3_K_XL`, `4500 MiB`) | **459.26 t/s** | **33.85 t/s** (`tg128`) | **+6.6%** decode · **87.7%** hit rate |

> [!TIP]
> On **Qwen4 35B-A3B**, v5 with rolling prefill jumps from **213 → 568 t/s** (`pp4096`, **+167%**) and **56 → 70.5 t/s** (`tg128`) compared to Expert Cache v4.5.

---

## How It Works

Expert Cache v5 keeps hot routed experts resident in VRAM and seamlessly cooperates with the CPU for rare misses—without wasting compute, VRAM, or CUDA graph captures.

```mermaid
flowchart LR
    T["Input Tokens / Prompt"] --> Q{"Batch Size?"}
    Q -->|"Large Prefill"| R["Rolling Prefill Engine\n(Borrows cache VRAM layer-by-layer)"]
    R --> G["RAM Guard (MemAvailable)\nAuto-evict pool tail vs backup_buf"]
    Q -->|"Decode / MTP"| C{"VRAM Expert Cache\n(CRF + Admit Ratio + Loop Weight)"}
    C -->|"Hit (~80-88%)"| K["CUDA Kernels\n(Scale Fold + Merged gate_up GLU)"]
    C -->|"Miss < cpu_min_miss"| U["Async Upload\n(Pinned 4 MiB Stage + Prefetch)"]
    U --> K
    C -->|"Miss >= cpu_min_miss"| N["NEG_ID (-1) Slot Reclaim"]
    N --> S{"All IDs = -1?"}
    S -->|"Yes"| X["Skip CPU Split &\nCUDA Graph skip0 UID"]
    S -->|"No"| CPU["CPU NVFP4 8x8 Repack\n+ Inline Scale Multiply"]
    CPU --> K
    X --> K
    K --> FA["Direct Q8/Q4 MMA Flash Attn\n(+ Shared F16 Borrow for MTP)"]
```

---

## Benchmarks

### Methodology
- **Hardware**: NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB` VRAM), `16 GiB` host RAM, `-t 10 -tb 10`.
- **Tool**: `llama-benchy 0.4.0` (`--runs 2 --exact-tg --skip-coherence`).
- **Thermal Control**: GPU cooled to `<= 56°C` before every server launch and `<= 58°C` between runs via `cooldown.sh` so later runs never suffer heat-soak throttling.
- **Baselines**:
  - `Stock`: original unpatched baseline (`2850 MiB`).
  - `Upstream`: clean upstream `llama.cpp` (`e7cf04479`) with `--moe-cache-mib` and `-fit off`.
  - `v4.5`: previous `expert-cache-v4.5` branch (`fb8cded1b`).
  - `v5`: `expert-cache-v5` (`b5402c4b8` + `0d6c381f1`).

---

### Gemma 4 26B-A4B (`UD-Q4_K_XL` + MTP Q4_0, `Q8_0` KV)

| Test | Stock (`2850 MiB`) | Upstream (`3050 MiB`) | v4.5 (`3050 MiB`) | **v5 (`3050 MiB`)** | v5 vs Upstream |
|:-----|-------------------:|----------------------:|------------------:|--------------------:|---------------:|
| `pp512` (t/s) | 378.54 | 260.14 | 301.97 | **312.36** | **+20.1%** |
| `pp2048` (t/s) | 794.60 | 811.28 | 818.69 | **826.30** | **+1.9%** |
| `pp4096` (t/s) | 930.55 | 866.70 | 913.87 | **959.73** | **+10.7%** |
| `tg128` @ `pp4096` (t/s) | 68.74 | 68.79 | **101.23** | 93.06 | **+35.3%** |
| `tg256` @ `pp512` (t/s) | 75.73 | 74.60 | 91.95 | **95.70** | **+28.3%** |

### Qwen4 35B-A3B (`UD-Q3_K_XL`, MTP `n-max=2`, `Q4_0` KV)

| Test | Upstream (`cpu95`, `3500 MiB`) | v4.5 (`3500 MiB`) | **v5 (`3250 MiB`, rolling)** | v5 vs v4.5 |
|:-----|-------------------------------:|------------------:|-----------------------------:|-----------:|
| `pp512` (t/s) | 122.16 | 71.56 | **183.64** | **+156.6%** |
| `pp2048` (t/s) | 234.75 | 121.82 | **315.39** | **+158.9%** |
| `pp4096` (t/s) | 311.56 | 213.08 | **568.47** | **+166.8%** |
| `tg128` @ `pp512` (t/s) | 4.49 | 28.37 | **60.00** | **+111.5%** |
| `tg128` @ `pp2048` (t/s) | 4.23 | 48.80 | **67.25** | **+37.8%** |
| `tg128` @ `pp4096` (t/s) | 4.96 | 56.09 | **70.50** | **+25.7%** |

### Inkling-2-Mini (`UD-Q3_K_XL`, `Q8_0` KV)

| Test | Upstream (`3200 MiB`) | Upstream opt (`4500 MiB`) | v5 (`3200 MiB`, rolling) | **v5 opt (`4500 MiB`, no roll)** |
|:-----|----------------------:|--------------------------:|-------------------------:|---------------------------------:|
| `pp512` (t/s) | 130.42 | **177.05** | 154.60 | 172.54 |
| `pp2048` (t/s) | 328.38 | **417.41** | 353.98 | 412.31 |
| `pp4096` (t/s) | 375.01 | **472.98** | 155.12 | 459.26 |
| `tg128` @ `pp512` (t/s) | 24.84 | 29.38 | 28.27 | **32.45** |
| `tg128` @ `pp2048` (t/s) | 28.32 | 33.51 | 29.74 | **33.56** |
| `tg128` @ `pp4096` (t/s) | 26.96 | 31.76 | 9.45 | **33.85** |

> [!NOTE]
> On `inkling_v5_opt`: **87.68%** cache hit rate with **25,982 / 55,488** empty CPU miss splits completely skipped. On 16 GiB RAM systems, use `LLAMA_ROLLING_PREFILL=0` with `4500 MiB` for Inkling-2-Mini; rolling borrow mode is meant for Qwen4-style large non-looped graphs where it gives **+167%** `pp4096`.

---

## What's New in v5

| Area | Improvements |
|:-----|:-------------|
| **Rolling Prefill** | Layer-major streaming through borrowed cache VRAM (`src/llama-rolling-prefill.{h,cpp}`) for `gemma4`, `qwen4exp`, `inkling2-loop`, and `inkling2`. Automatic `/proc/meminfo` `MemAvailable` guard switches to `evict_pool_tail` to avoid swap cliffs on 16 GiB RAM. |
| **Cache Intelligence** | Host + GPU in-graph parity for `HALF_LIFE`, `ROUTE_BIAS` (+ `MODE` / `SKIP_EDGES`), `RO_PREFILL`, `PROFILE`, `ADMIT_RATIO`, `LOOP_WEIGHT`, `CPU_MIN_MISS`, and `NEG_ID` (`-1` slot reclamation). |
| **Scheduler & Graphs** | Empty CPU miss-split skipping paired with persistent CUDA graph `graph_skip0_uid` views (zero graph recapture). 4 MiB pinned `host_stage_buf`, `LLAMA_EXPERT_PREFETCH=1`, and `LLAMA_MMAP_RANDOM=1`. |
| **CUDA Kernels** | Direct `Q8_0`/`Q4_0` -> `half2` MMA Flash Attention (`D=256`, `D=512`), `GGML_CUDA_FA_SHARED_F16` borrow buffer for MTP drafters (`ggml_flash_attn_ext_set_borrow_f16`), quantized `x_scale`/`gate_scale` folding across all quant types, and merged `gate_up` -> `VIEW` -> `GLU` fusion. |
| **CPU Kernels** | NVFP4 8x8 x86 repack GEMV/GEMM (`arch/x86/repack.cpp`), inline `mul_mat_id` weight-scale multiply, and lock-free threadpool wakeup fast path. |
| **MTP & Speculative** | `llama_model_is_swa_all` + `common_speculative_set_prompt_end` skip all-SWA draft prefill outside the sliding window. Draft KV types default to `same as target`. MTP `backend_greedy` + `use_dev_pending`. |
| **Correctness Fixes** | UE4M3 NaN check `(x & 0x7F) == 0x7F` (`common-float.cuh`), `fattn-tile.cuh` null mask guard, `int64_t` indexing in `rope.cu`, and `inkling2-loop` `rel_pos` snapshot shape guard. |

---

## Launch Profiles

Ready-to-run profiles tuned for **8 GiB VRAM / 16 GiB RAM**:

### Gemma 4 26B-A4B (with MTP)
```sh
LLAMA_MOE_CACHE_PROFILE=models/gemma-4-26B-A4B-unsloth/expert-profile.txt \
LLAMA_MOE_CACHE_HALF_LIFE=256 \
LLAMA_MOE_CACHE_ROUTE_BIAS=0.035 \
LLAMA_MOE_CACHE_ROUTE_BIAS_SKIP_EDGES=1 \
LLAMA_MOE_CACHE_RO_PREFILL=1 \
GGML_CUDA_FA_Q8=1 \
GGML_CUDA_FA_SHARED_F16=1 \
GGML_SCHED_HOIST_INPUTS=1 \
./build/bin/llama-server \
  -m models/gemma-4-26B-A4B-unsloth/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  --model-draft models/gemma-4-26B-A4B-unsloth/mtp-gemma-4-26B-A4B-it-Q4_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-n-ubatch 128 \
  -ngl 99 --n-cpu-moe 26 --moe-cache-mib 3050 --moe-cache-cpu-share 0.95 \
  -c 32768 -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 1024 -t 10 -tb 10 -np 1 -cram 0 -fit off --jinja
```

### Qwen4 35B-A3B (with MTP + Rolling Prefill)
```sh
LLAMA_MOE_CACHE_HALF_LIFE=256 \
LLAMA_MOE_CACHE_ROUTE_BIAS=0.02 \
LLAMA_MOE_CACHE_RO_PREFILL=1 \
GGML_CUDA_FA_VEC_MAX_Q=1024 \
LLAMA_EXPERT_PREFETCH=1 \
LLAMA_ROLLING_PREFILL=1 \
./build/bin/llama-server \
  -m models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 128 \
  -ngl 99 --n-cpu-moe 40 --moe-cache-mib 3250 --moe-cache-cpu-share 0 \
  -c 32768 -fa on -ctk q4_0 -ctv q4_0 -b 8192 -ub 1024 -t 10 -tb 10 -np 1 -cram 0 -fit off --lazy-mode on --jinja
```

### Inkling-2-Mini (4500 MiB cache, rolling disabled)
```sh
LLAMA_MOE_CACHE_HALF_LIFE=256 \
LLAMA_MOE_CACHE_ROUTE_BIAS=0.02 \
LLAMA_MOE_CACHE_RO_PREFILL=1 \
LLAMA_MOE_CACHE_LOOP_WEIGHT=1 \
LLAMA_ROLLING_PREFILL=0 \
./build/bin/llama-server \
  -m models/Inkling-2-Mini/Inkling-2-Mini-UD-Q3_K_XL.gguf \
  -ngl 99 --n-cpu-moe 24 --moe-cache-mib 4500 --moe-cache-cpu-share 0.95 \
  -c 32768 -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 1024 -t 10 -tb 10 -np 1 -cram 0 -fit off --jinja
```

---

## Environment Variables

<details>
<summary><b>Show full environment variable reference (17 knobs)</b></summary>

| Variable | Default | Purpose |
|:---------|:--------|:--------|
| `LLAMA_ROLLING_PREFILL` | `0` | Enable layer-major rolling prefill (`1` recommended on Qwen4) |
| `LLAMA_ROLLING_EVICT` | `-1` (auto) | `0` = host backup buffer, `1` = evict pool tail (auto-evicts when RAM is tight) |
| `LLAMA_MOE_CACHE_PROFILE` | unset | Path to startup expert profile (`expert-profile.txt`) |
| `LLAMA_MOE_CACHE_HALF_LIFE` | unset | Exponential CRF decay half-life (e.g. `256`) |
| `LLAMA_MOE_CACHE_ROUTE_BIAS` | `0` | Optional lossy routing bias toward cached experts |
| `LLAMA_MOE_CACHE_ROUTE_BIAS_SKIP_EDGES` | `0` | Skip routing bias on first/last MoE layers |
| `LLAMA_MOE_CACHE_RO_PREFILL` | `0` | Keep cache read-only during large prefill batches |
| `LLAMA_MOE_CACHE_ADMIT_RATIO` | `0` | Admission ratio required to evict a cached victim |
| `LLAMA_MOE_CACHE_LOOP_WEIGHT` | `0` | Weight CRF updates across looped virtual passes |
| `LLAMA_MOE_CACHE_CPU_MIN_MISS` | `0` | Minimum misses before deflecting to CPU |
| `LLAMA_MOE_CACHE_NEG_ID` | `0` | Use `-1` IDs for CPU-deflected misses to reclaim VRAM slots |
| `LLAMA_EXPERT_PREFETCH` | `0` | Enable background read-ahead for unpinned host experts |
| `LLAMA_MMAP_RANDOM` | `0` | Apply `MADV_RANDOM` and disable sequential mmap prefetch |
| `GGML_CUDA_FA_Q8` | `1` | Direct `Q8_0`/`Q4_0` MMA Flash Attention (`0` = off, `1` = default, `2` = force) |
| `GGML_CUDA_FA_SHARED_F16` | `0` | Enable shared F16 KV borrow buffer for MTP drafters |
| `GGML_CUDA_FA_VEC_MAX_Q` | default | Override max query length for vec Flash Attention kernel |
| `GGML_SCHED_HOIST_INPUTS` | `0` | Hoist shared scheduler inputs across splits |

</details>

---

## Build

Requires CUDA Toolkit and CMake. See [docs/build.md](docs/build.md) for full options.

```sh
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server llama-cli llama-bench -j$(nproc)
```

---

<div align="center">

Built on [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) · Upstream docs in [docs/](docs/) · [MIT License](LICENSE)

</div>
