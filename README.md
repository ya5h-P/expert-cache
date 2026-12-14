<div align="center">

# llama.cpp — Expert Cache v4

**Run 14–28 GB+ Mixture-of-Experts models up to 97.4 tok/s on Gemma 4 26B-A4B and 63–64 tok/s on Qwen4 35B-A3B (even at 256k context) on an 8 GB GPU.**

*Upstream `llama.cpp` · 11-File Engine &amp; CUDA Patchset · Zero Cold-Start Thrash · SM 8.9 Tuned*

[![Upstream: llama.cpp 32da68d0](https://img.shields.io/badge/Upstream-llama.cpp%2032da68d0-4c8bf5?logo=github&logoColor=white)](https://github.com/ggml-org/llama.cpp)
[![CUDA: SM 8.9+](https://img.shields.io/badge/CUDA-SM%208.9%2B-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-f5b759.svg)](LICENSE)

[Highlights](#highlights) · [Benchmarks](#benchmarks) · [Quick Start](#quick-start) · [Technical Architecture](#technical-architecture)

</div>

---

**Expert Cache v4** builds on upstream `llama.cpp`'s native `llama_moe_cache` (`--moe-cache-mib` and `--moe-cache-cpu-share`) with an expanded patchset across `llama.cpp` and `ggml` that eliminates PCIe upload thrashing, skips empty CPU miss splits in-place, pre-warms hot experts at startup, cuts FlashAttention F16 K/V dequant scratch for `q4_0` contexts, and steers borderline router picks toward GPU-resident experts—achieving up to **`97.35 tok/s`** on **Gemma 4 26B-A4B** and **`62.8–64.4 tok/s`** on **Qwen4 35B-A3B** (with `1,950 MiB` MoE cache even at **`256k` context**) on an 8 GB laptop GPU.

> [!NOTE]
> **Disclosure:** This branch (`expert-cache-v4`, based on upstream commit `32da68d0`) was developed and benchmarked with AI assistance. Changes span 11 files across `src/` and `ggml/`.

---

## Highlights

###  TinyLFU-Style Admission Gate & Token-Weighted CRF
- **No Blind Evictions:** Incoming cache misses are only admitted if their decayed Combined Recency & Frequency (`CRF`) score exceeds the selected eviction victim's score; colder one-hit wonders run on the CPU instead of polluting VRAM or stalling PCIe.
- **Batch-Aware Frequency Updates:** During speculative verification (`n_tokens > 1`), an expert's CRF increases by the exact number of tokens in the ubatch that selected it rather than a flat `+1`, keeping core experts protected across MTP verify batches.

###  Startup Profile Pre-Warming & Tunable Decay
- **Zero-Wait Warm Start (`LLAMA_MOE_CACHE_PROFILE`):** Pre-loads the top-ranked experts from an `expert-profile.txt` frequency profile directly into GPU cache slots and seeds their initial CRF scores at startup, lifting cold-start hit rates and cutting initial PCIe uploads by **59%**.
- **Runtime Decay Tuning (`LLAMA_MOE_CACHE_HALF_LIFE`):** Adjusts the exponential CRF half-life (default `128` tokens; `256` tuned for Gemma 4) without recompiling.

###  Cache-Aware Decode Routing (`LLAMA_MOE_CACHE_ROUTE_BIAS`)
- **Selection-Only Bias:** Adds a small configurable bias `δ` to `selection_probs` for GPU-cached experts during decode (`n_tokens <= 8`) right before `top-k` selection.
- **True Router Weights Preserved:** The underlying `probs` tensor used to weight the chosen experts' outputs remains untouched, swapping only borderline ties while keeping perplexity intact.

###  Zero-Overhead Empty CPU Split Skip & In-Place Merge
- **Skip Empty CPU Splits (`should_skip_split`):** When `MOE_CACHE_CPU_SHARE > 0` leaves zero misses for the CPU on a layer (~86.7% of layers on Qwen4, ~22.6% on Gemma 4), `ggml_backend_sched` skips the CPU split altogether, suppresses the preceding GPU→CPU input prefetch, skips the `zero_buf` H2D copy, and switches `build_experts` to `ggml_add_inplace` so `ggml_graph_view` skips the merge `ADD` node cleanly without invalidating CUDA graphs—lifting Qwen4 `CPU_SHARE=0.95` `tg256` decode from **`29.4–38.4` to `46.5–50.2 tok/s`**.

###  Lighter Sync & Pinned D2H Readback
- **Event-Based Readback & Single-Sync Copy:** Replaces full `cudaStreamSynchronize` during D2H expert-ID readback (`ids_buf` in pinned `CUDA_Host`) with a per-device `ggml_backend_event_t`, and reorders `callback_copy` before fallback `ggml_backend_synchronize(split_backend)` to halve redundant decode synchronizations.

###  Routing & Prefill Controls
- **Edge-Layer & Read-Only Prefill Guards:** `LLAMA_MOE_CACHE_ROUTE_BIAS_SKIP_EDGES=1` disables router bias on first/last layers (improving Gemma 4 hit rate to `90.90%` with `22.58%` skipped CPU splits), `LLAMA_MOE_CACHE_RO_PREFILL=1` prevents prefill batches (`> 8` tokens) from evicting decode slots, and `LLAMA_MOE_CACHE_ROUTE_BIAS_MODE=mul`, `LLAMA_MOE_CACHE_ADMIT_RATIO`, and `LLAMA_MOE_CACHE_CPU_MIN_MISS` offer fine-grained admission tuning.

###  Long-Context Qwen4 VRAM & Prefill Optimizations
- **No F16 K/V Dequant Scratch (`GGML_CUDA_FA_VEC_MAX_Q=1024`):** Lets Ada's quantized-KV vector FlashAttention kernel handle `q4_0` KV beyond `Q->ne[1] = 2`, cutting `ctx_tgt + ctx_dft` compute buffers at `256k` from `846.3 + 537.5 MiB` → **`346.3 + 49.1 MiB`** (**`~980 MiB` VRAM saved**, doubling `256k` MoE cache to `1,950 MiB`).
- **Engine & Tokenizer Support:** Caps QSA `kpool` reserve scratch (`LLAMA_QSA_RESERVE_NEW_MAX`, default `512`, always-on), skips NextN/MTP layers (`il >= n_layer`) in `ctx_tgt`'s MoE cache, adds `LLAMA_EXPERT_PREFETCH=1` (`madvise(MADV_WILLNEED)` next host expert during `copy_experts` prefill, trimming `pp2048` TTFT ~4.5%), `LLAMA_MMAP_RANDOM=1` for `mmap` thrash control, and native `qwen4` pre-tokenizer support.

###  Native Upstream Synergy
- **Prefill / Decode Split:** Small batches (`n_tokens <= 32`) execute hybrid GPU-cached + CPU-miss evaluation concurrently; large prefill batches (`n_tokens >= 32`) offload full `MUL_MAT_ID` to the GPU and copy cached experts **GPU-to-GPU** from `moe_cache`.
- **SM 8.9 (Ada Lovelace) Tuning:** Built with `-DCMAKE_CUDA_ARCHITECTURES=89` for native `MMVQ`/`MMVF` dispatch and Ada FlashAttention Stream-K + vector quantized-KV kernels, paired with `--spec-draft-n-ubatch 128` to reclaim ~240 MiB of drafter compute VRAM for extra expert slots.

---

## Benchmarks

Measured on **NVIDIA GeForce RTX 4060 Laptop GPU** (8 GB VRAM, SM 8.9, 128-bit bus), **Intel Core i7-13620H** (10 cores), 16 GB RAM, running **Gemma 4 26B-A4B** (`UD-Q4_K_XL`, 14 GB) + **MTP Q4_0** drafter (`DRAFT_N=4`) at **32k context** (`-c 32768 -fa on -ctk q8_0 -ctv q8_0 -ub 1024 -np 1`).

### `llama-benchy` Head-to-Head (Headline Results)

Apples-to-apples comparison across normal `--n-cpu-moe 22` (no MoE cache), stock upstream `32da68d0` `--moe-cache-mib`, **Expert Cache v3** (baseline rows), and **Expert Cache v4** (updated callout below); all cached configs run with `--n-cpu-moe 26 --moe-cache-mib 2850 --moe-cache-cpu-share 0.95 --spec-draft-n-ubatch 128`:

| Configuration | `pp512` | `tg128 @ pp512` | `tg512 @ pp512` | `pp2048` | `tg128 @ pp2048` | `tg512 @ pp2048` | Decode Hit Rate | Decode Uploaded |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal (`--n-cpu-moe 22`, no cache) | `460.97` / `527.42` | `51.22 tok/s` | `43.33 tok/s` | `851.06` / `1053.69` | `41.15 tok/s` | `40.30 tok/s` | — | — |
| Stock upstream (`--moe-cache-mib 2850`) | `508.20` / `472.89` | `71.70 tok/s` | `64.10 tok/s` | `769.85` / `958.87` | `67.27 tok/s` | `59.66 tok/s` | `67.20%` | `44,341 MiB` |
| Expert Cache v3 (`ROUTE_BIAS=0`, lossless) | `443.36` / `441.06` | `56.23 tok/s` | `66.19 tok/s` | `846.48` / `1033.49` | `66.90 tok/s` | `54.89 tok/s` | `65.38%` | `14,717 MiB` |
| **Expert Cache v3 (`ROUTE_BIAS=0.02`, default)** | `495.07` / `404.66` | **`94.36 tok/s`** | **`91.90 tok/s`** | `896.31` / `837.53` | **`79.86 tok/s`** | **`79.56 tok/s`** | **`85.54%`** | **`2,587 MiB`** |
| **Expert Cache v3 (`ROUTE_BIAS=0.04`, max hit)** | `398.12` / `443.03` | `81.74 tok/s` | `89.68 tok/s` | `1005.60` / `824.73` | `73.77 tok/s` | `76.62 tok/s` | **`91.88%`** | **`1,340 MiB`** |

* **Why `0.02` beats `0.04` on decode speed:** At `85.54%` hit rate (`0.02`), only ~1.1 misses/layer remain and most overlap behind GPU compute. Pushing bias to `0.04` raises hit rate to `91.88%` but drifts the target slightly from the unbiased MTP drafter (`mean accepted len` drops `3.18` → `3.02`), requiring ~5.9% more verify steps.
* **Expert Cache v4 (`Gemma 4`, `ROUTE_BIAS=0.035`, `SKIP_EDGES=1`, `RO_PREFILL=1` + event sync / in-place skip-split):** Adding `LLAMA_MOE_CACHE_ROUTE_BIAS_SKIP_EDGES=1` and the shared sync/skip-split patches reached **`97.35 / 95.11 tok/s`** at `pp512` (`pp512`: `529.65 / 497.95 tok/s`), **`86.42 / 91.27 tok/s`** at `pp2048` (`pp2048`: `951.67 / 899.74 tok/s`), **`90.90%`** decode hit rate, **`2,071 MiB`** uploaded (`2,070.59 MiB`), and **`22.58%`** CPU splits skipped (`7,862 / 34,814`).

<details>
<summary><strong>Reproduce with <code>llama-benchy</code></strong></summary>

```bash
uvx llama-benchy \
  --base-url http://127.0.0.1:8080/v1 \
  --model gemma-4-26b-a4b-qat \
  --pp 512 2048 --tg 128 512 --exact-tg --runs 2 --format md
```
*(Run with a local `--book-url` serving repo documentation text across 2 runs per point after warmup.)*

</details>

### Long-Generation Throughput & Perplexity Validation (`2 × 1,024` Tokens: Code + Prose)

| Configuration | Code (`1024` tok) | Prose (`1024` tok) | Decode Hit Rate | Decode Uploaded | Eval PPL (`-b 4 -ub 4`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Stock upstream (no MoE cache, `--n-cpu-moe 22`) | `46.76 tok/s` *(160t)* | — | — | — | `47.25 +/- 5.76` |
| Stock upstream (`--moe-cache-mib 2400 --moe-cache-cpu-share 0.5`) | `49.19 tok/s` *(160t)* | — | `56.97%` | `34,505 MiB` *(320t)* | — |
| **Expert Cache v3 — Lossless (`ROUTE_BIAS=0`)** | `81.19 tok/s` | `79.04 tok/s` | `68.39%` | `7,335 MiB` | `46.73 +/- 5.66` |
| Expert Cache v3 (`ROUTE_BIAS=0.005`) | `87.42 tok/s` | `84.11 tok/s` | `75.69%` | `4,451 MiB` | `43.61 +/- 5.23` |
| Expert Cache v3 (`ROUTE_BIAS=0.01`) | `86.61 tok/s` | `86.71 tok/s` | `80.21%` | `3,497 MiB` | `43.24 +/- 5.21` |
| **Expert Cache v3 (`ROUTE_BIAS=0.02`, default)** | **`100.05 tok/s`** | **`93.52 tok/s`** | **`85.65%`** | **`2,189 MiB`** | **`38.34 +/- 4.49`** |
| **Expert Cache v3 (`ROUTE_BIAS=0.04`, max hit)** | **`102.50 tok/s`** | **`95.94 tok/s`** | **`91.99%`** | **`1,139 MiB`** | `40.24 +/- 4.64` |

*(Note: Treat `ROUTE_BIAS` as a speed/quality knob rather than a guaranteed accuracy improvement. Perplexity impact is non-monotonic and corpus/domain-dependent—on independent markdown/docs corpora, `0.02` did not always reproduce the lowest PPL—though keeping `probs` unbiased prevents catastrophic perplexity collapse. Use `ROUTE_BIAS=0` for exact lossless routing.)*

### Long-Prompt Prefill (`1,907` Tokens, `-ub 1024`, `cache_prompt: false`)

| Phase | Throughput | Latency | GPU-to-GPU Cache Reuse |
| :--- | ---: | ---: | :--- |
| **Cold Prefill** *(first run after startup)* | `568.43 tok/s` | `3,354.8 ms` | `6,296` experts (`10,043.47 MiB` total across runs) |
| **Warm Prefill** *(page cache + MoE cache warm)* | **`955.84 tok/s`** | **`1,995.1 ms`** | Reuses GPU-resident slots without PCIe transfer |

### Qwen4 35B-A3B (`UD-IQ4_XS`, 256 Experts, Embedded `blk.40` MTP, `--lazy-mode on`)

Measured on the same **RTX 4060 Laptop GPU** (`8 GB` VRAM) + **i7-13620H** with `-ngl 99 --n-cpu-moe 40 -c 32768 -fa on -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0 --spec-type draft-mtp --spec-draft-n-max 2`, `HALF_LIFE=256`, `ROUTE_BIAS=0.02`, `RO_PREFILL=1`, `GGML_CUDA_FA_VEC_MAX_Q=1024`, and `expert-profile.txt` pre-warming:

| Configuration (`32k` ctx, `llama-benchy --runs 2`) | `pp512` | `tg128 @ pp512` | `tg256 @ pp512` | `pp2048` | `tg128 @ pp2048` | `tg256 @ pp2048` | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `CPU_SHARE=0` (`MOE_CACHE_MIB=3650`, `PREFETCH=0`) | `98.20 / 91.13` | `60.53 tok/s` | `62.55 tok/s` | `146.33 / 138.36` | `64.39 tok/s` | `61.82 tok/s` | `e2e_ttft @ pp2048`: `13.17–13.42 s` |
| **`CPU_SHARE=0` (`MOE_CACHE_MIB=3700`, `PREFETCH=1`)** | `71.20 / 99.95` | `42.06 tok/s` | `54.87 tok/s` | **`153.57 / 141.40`** | **`64.41 tok/s`** | **`62.84 tok/s`** | `e2e_ttft @ pp2048`: **`12.29–12.44 s`**, **`99.69%`** hit rate (`3,371.88 MiB` uploaded) |
| `CPU_SHARE=0.95` *(before skip-add/zero-fill/event-sync)* | — | — | `29.4–38.4 tok/s` | — | — | — | 84.55% CPU splits skipped (`331.5 MiB` uploaded) |
| **`CPU_SHARE=0.95` *(after, `MOE_CACHE_MIB=3700`)*** | `90.33 / 93.15` | `37.61 tok/s` | `46.47 tok/s` | `134.98 / 172.43` | `47.52 tok/s` | `50.17 tok/s` | `e2e_ttft @ pp2048`: `11.77–14.71 s`; **`98.90%`** hit rate, **`604.50 MiB`** uploaded (**5.58× less** vs `CPU_SHARE=0`), **`86.67%`** CPU splits skipped (`40,113 / 46,280`) |

#### Long-Context VRAM & MoE Cache Scaling (`32k`–`256k`, `GGML_CUDA_FA_VEC_MAX_Q=1024`)

Eliminating full-context `F16` K/V dequant scratch in `fattn.cu` reclaims `128–980 MiB` of VRAM across `32k`–`256k` (`@102 MiB` baseline desktop VRAM, preserving `~470–560 MiB` free headroom during generation):

| Context Preset | `ubatch` / `draft_ub` | `MOE_CACHE_MIB` (Before → After) | Cache Slots | VRAM Used / Free | `llama_moe_cache` Hit Rate |
| :--- | :---: | :--- | ---: | :---: | :--- |
| **`-ctx 32k`** *(default)* | `1024 / 128` | `3,650 → 3,700 MiB` (`+50 MiB`) | `~2,276` *(2,306 @ 3750)* | `7,346 / 512 MiB` *(at 3750)* | `99.23%` (`ctx_dft`: `97.7 → 31.4 MiB`) |
| **`-ctx 64k`** | `1024 / 128` | `3,400 → 3,450 MiB` (`+50 MiB`) | `2,214` *(at 3600)* | `7,536 / 322 MiB` *(at 3600)* | `99.29%` |
| **`-ctx 96k`** | `512 / 64` | `2,850 → 3,250 MiB` (`+400 MiB`) | `1,752 → 1,999` (`+14%`) | `7,332 / 526 MiB` | `99.02% → 99.08%` |
| **`-ctx 128k`** | `512 / 64` | `2,400 → 2,950 MiB` (`+550 MiB`) | `1,475 → 1,814` (`+23%`) | `7,327 / 531 MiB` | `98.88% → 99.12%` |
| **`-ctx 256k`** | `256 / 32` | **`950 → 1,950 MiB` (`+1,000 MiB`)** | **`583 → 1,199` (`+106%`)** | `7,331 / 527 MiB` | **`96.44% → 98.64%`** *(compute `846.3+537.5 → 346.3+49.1 MiB`)* |

---

## Quick Start

### Requirements
- Linux with NVIDIA CUDA Toolkit (`sm_89` or your GPU's native SM architecture)
- CMake, GCC/G++, `nproc`
- Model + drafter GGUF weights (e.g., Gemma 4 26B-A4B `UD-Q4_K_XL` + `mtp-gemma-4-26B-A4B-it-Q4_0.gguf`)

### 1. Build for Your GPU Architecture

```bash
git clone https://github.com/ya5h-P/expert-cache.git
cd expert-cache

cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)" --target llama-server llama-bench llama-cli
```

### 2. Launch `llama-server`

```bash
export LD_LIBRARY_PATH="$PWD/build/bin:/opt/cuda/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
export LLAMA_MOE_CACHE_PROFILE="/path/to/expert-profile.txt"
export LLAMA_MOE_CACHE_HALF_LIFE=256
export LLAMA_MOE_CACHE_ROUTE_BIAS=0.035
export LLAMA_MOE_CACHE_ROUTE_BIAS_SKIP_EDGES=1
export LLAMA_MOE_CACHE_RO_PREFILL=1

./build/bin/llama-server \
  -m /path/to/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  --model-draft /path/to/mtp-gemma-4-26B-A4B-it-Q4_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-n-ubatch 128 \
  --alias gemma-4-26b-a4b-qat \
  --host 127.0.0.1 --port 8080 \
  -ngl 99 --n-cpu-moe 26 \
  --moe-cache-mib 2850 --moe-cache-cpu-share 0.95 \
  -c 32768 -fa on -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 \
  -ub 1024 -t 10 -tb 10 -np 1 -cram 0 --jinja
```

*(Note: `llama-server` defaults to `-lv 3`, so pass `-lv 4` to display `llama_moe_cache` startup and shutdown summary stats including hit rate, uploaded MiB, and skipped CPU splits.)*

> [!TIP]
> **Choosing `LLAMA_MOE_CACHE_ROUTE_BIAS` (Gemma 4):**
> - `0.035` + `LLAMA_MOE_CACHE_ROUTE_BIAS_SKIP_EDGES=1` *(recommended default)*: Highest hit rate + end-to-end balance (`97.35 / 95.11 tok/s` at `pp512`, `86.42 / 91.27 tok/s` at `pp2048`, `90.90%` hit rate, `2,071 MiB` uploaded, `22.58%` CPU splits skipped).
> - `0.02`: Strong MTP alignment (`94.36 / 91.90 tok/s` at `pp512`, `85.54%` hit rate, lowest eval PPL on our benchmark corpus; PPL effect is corpus-dependent).
> - `0`: Exact lossless routing (`65.4%–68.4%` hit rate, **3× less** PCIe traffic than stock).
> - `0.04`: Maximum hit rate (`91.88%`, **33× less** PCIe traffic); ideal without MTP—with MTP, slight target-vs-drafter drift reduces mean accepted length (`3.18` → `3.02`).

<details>
<summary><strong>Launch Qwen4 35B-A3B (`serve-qwen4-35b.sh` flags, 32k–256k context)</strong></summary>

```bash
export LD_LIBRARY_PATH="$PWD/build/bin:/opt/cuda/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
export LLAMA_MOE_CACHE_PROFILE="/path/to/qwen4-expert-profile.txt"
export LLAMA_MOE_CACHE_HALF_LIFE=256
export LLAMA_MOE_CACHE_ROUTE_BIAS=0.02
export LLAMA_MOE_CACHE_RO_PREFILL=1
export GGML_CUDA_FA_VEC_MAX_Q=1024
export LLAMA_EXPERT_PREFETCH=1

./build/bin/llama-server \
  -m /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 128 \
  -ctkd q4_0 -ctvd q4_0 \
  --alias qwen4-35b-a3b \
  --host 127.0.0.1 --port 8080 \
  -ngl 99 --n-cpu-moe 40 \
  --moe-cache-mib 3700 --moe-cache-cpu-share 0 \
  -c 32768 -fa on -ctk q4_0 -ctv q4_0 \
  -ub 1024 -t 10 -tb 10 -np 1 -cram 0 --lazy-mode on --jinja
```

*(For long contexts on 8 GB VRAM with `GGML_CUDA_FA_VEC_MAX_Q=1024`, use `--moe-cache-mib 3450` at `64k`, `3250` with `-ub 512 --spec-draft-n-ubatch 64` at `96k`, `2950` at `128k`, and `1950` with `-ub 256 --spec-draft-n-ubatch 32` at `256k`.)*

</details>

### 3. Test the API

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma-4-26b-a4b-qat","messages":[{"role":"user","content":"Hello!"}]}'
```

---

## Technical Architecture

1. **Global Shared-Pool `moe_cache_lru` & Layer Aliasing:** Layers with matching tensor layouts share a single GPU bank (`884` slots across `26` CPU-resident layers at `--moe-cache-mib 2850` on Gemma 4; up to `~2,276` slots across `40` layers at `--moe-cache-mib 3700` on Qwen4), while skipping NextN/MTP layers (`il >= n_layer`) in `ctx_tgt`'s cache. Virtual/physical layer aliasing (`phys_of`, `aliases`, `first_layer_of`) deduplicates VRAM slots and PCIe uploads for looped/weight-tied MoE architectures, with optional loop-weighted CRF scaling (`LLAMA_MOE_CACHE_LOOP_WEIGHT=1`). Classed LRU lists (`n_class = 14`) bucket slots by `floor(log2(CRF))` and evict by `age / 2^class`.
2. **Admission Gate & CPU Miss Skip:** On a miss not already routed to the CPU share, `plan()` evaluates `ecrf <= vcrf * admit_ratio`. If the incoming expert is colder and a zero-slot is free, admission is rejected and the expert executes on CPU. When a layer has zero CPU misses (`cpu_experts.empty()`), `should_skip_split` skips the CPU split, bypasses GPU→CPU input prefetch and `zero_buf` H2D copy, and runs `ggml_graph_view(..., 1, n_nodes)` past the `ggml_add_inplace` merge node (falling back to an async `zero_buf` copy into `input_cpy` when the consumer is not an in-place `ADD` node 0, still avoiding CPU compute).
3. **Profile Pre-Warming & Pinned/Event Sync:** `expert-profile.txt` rows (`<layer> <expert> <frequency>`) are sorted per device group by descending frequency and uploaded at startup with normalized initial CRF (`1.0–8.0`). During decode, `copy()` reads selected expert IDs into pinned `CUDA_Host` (`ids_buf`) using a per-device `ggml_backend_event_t`, and `callback_copy` runs before fallback `ggml_backend_synchronize`.
4. **Cache-Aware Routing Hook:** Each cached layer allocates a small F32 `[n_expert]` vector (`moe_cache.router_bias-<il>`) synced asynchronously when cache slots change. During decode (`n_tokens <= 8`), `llama-graph.cpp` applies additive or multiplicative (`ROUTE_BIAS_MODE=mul`) bias to `selection_probs` before `ggml_argsort_top_k`, optionally skipping edge layers (`ROUTE_BIAS_SKIP_EDGES=1`) while keeping `probs` untouched.
5. **Quantized-KV & Long-Context Scratch Control:** Setting `GGML_CUDA_FA_VEC_MAX_Q=1024` routes `q4_0` KV queries up to `1024` tokens directly through `fattn-vec` (`cols_per_block=2`) instead of allocating full-context `F16` K/V dequant scratch in `sched_reserve()`, while `LLAMA_QSA_RESERVE_NEW_MAX` caps initial QSA `kpool` reserve buffers and `LLAMA_EXPERT_PREFETCH=1` issues `madvise(MADV_WILLNEED)` on the next layer's host expert tensor during `sched_copy_experts` prefill.

<details>
<summary><strong>Environment Variables &amp; Tuning Knobs</strong></summary>

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLAMA_MOE_CACHE_PROFILE` | *(unset)* | Path to `<layer> <expert> <freq>` text file for startup GPU cache pre-warming |
| `LLAMA_MOE_CACHE_HALF_LIFE` | `128` | CRF exponential decay half-life in tokens (`16`–`4096`; `256` recommended) |
| `LLAMA_MOE_CACHE_ADMIT_RATIO` | `1.0` | Required `ecrf / vcrf` ratio (`1.0`–`100.0`) before evicting a cached slot |
| `LLAMA_MOE_CACHE_LOOP_WEIGHT` | `0` | Set `1` to weight CRF and profile pre-warming frequencies by shared-layer loop alias count (`aliases[phys_il].size()`) for weight-tied/looped MoE models |
| `LLAMA_MOE_CACHE_CPU_MIN_MISS` | `0` | Min misses (`0`–`64`) per layer required before deflecting to CPU |
| `LLAMA_MOE_CACHE_ROUTE_BIAS` | `0` | Decode (`n_tokens <= 8`) selection bias for cached experts (`0.02`–`0.035` recommended, `0` = lossless) |
| `LLAMA_MOE_CACHE_ROUTE_BIAS_MODE` | `add` | Bias mode: `add` or `mul` (`selection_probs * (1 + bias)`) |
| `LLAMA_MOE_CACHE_ROUTE_BIAS_SKIP_EDGES` | `0` | Set `1` to disable router bias on edge layers `0` and `layers.size() - 1` |
| `LLAMA_MOE_CACHE_RO_PREFILL` | `0` | Set `1` to skip cache evictions/uploads on batches `> 8` tokens |
| `GGML_CUDA_FA_VEC_MAX_Q` | `0` *(arch default)* | Max `Q->ne[1]` for quantized-KV `fattn-vec` (`1024` saves up to ~980 MiB `F16` K/V scratch at `256k`) |
| `LLAMA_QSA_RESERVE_NEW_MAX` | `512` | Caps QSA `kpool` `st.n_new` reserve size during `init_full()` |
| `LLAMA_EXPERT_PREFETCH` | `0` | Set `1` to call `madvise(MADV_WILLNEED)` on the next host expert tensor in `sched_copy_experts` |
| `LLAMA_MMAP_RANDOM` | `0` | Set `1` to hint `POSIX_MADV_RANDOM` and skip upfront `POSIX_MADV_WILLNEED` on mmap weights |
| `LLAMA_ARG_MOE_CACHE_MIB` | `0` | Equivalent to `--moe-cache-mib` (`2850` for Gemma 4 32k; `3700` for Qwen4 32k on 8 GB VRAM) |
| `LLAMA_ARG_MOE_CACHE_CPU_SHARE` | `0.0` | Equivalent to `--moe-cache-cpu-share` (`0.95` for Gemma 4; `0` or `0.95` for Qwen4) |
| `LLAMA_ARG_SPEC_DRAFT_N_UBATCH` | `n_ubatch` | Equivalent to `--spec-draft-n-ubatch` (`128` saves ~240 MiB VRAM on Gemma 4 MTP) |

</details>

<details>
<summary><strong>VRAM Budget Breakdown (RTX 4060 Laptop 8 GB, 32k Context)</strong></summary>

| Component | VRAM (MiB) | Notes |
| :--- | ---: | :--- |
| Target GPU weights (`--n-cpu-moe 26`) | `2,956` | 4 full layers + embeddings/attention/shared MLPs |
| GPU MoE Expert Cache (`--moe-cache-mib 2850`) | `~2,860` | 884 shared slots across 26 CPU layers (~34 slots/layer) |
| Target KV Cache (`32k` global + `2k` SWA, `q8_0`) | `553` | `340 MiB` global + `212.5 MiB` SWA |
| Target Compute Buffer (`-ub 1024`) | `542` | Main graph workspace |
| MTP Drafter + Compute (`--spec-draft-n-ubatch 128`) + Runtime | `~740` | Reclaimed ~242 MiB vs default drafter ubatch |
| **Free Headroom** | **`207`** | **`7,651 MiB` total active** out of `7,857 MiB` allocatable |

*(For extra desktop headroom, lower `--moe-cache-mib` to `2600` for ~450 MiB free. For `64k` / `96k` contexts, use `--moe-cache-mib 2200` / `1800`.)*

</details>

<details>
<summary><strong>Modified Files (11-File Patchset Over Upstream <code>32da68d0</code>)</strong></summary>

```text
ggml/include/ggml-backend.h     (+4)         # ggml_backend_sched_set_skip_split_callback API
ggml/src/ggml-backend.cpp       (+108/-9)    # Empty CPU split skip, prefetch suppression, zero-fill & add_inplace skip, callback_copy sync reorder
ggml/src/ggml-cuda/fattn.cu     (+10/-8)     # GGML_CUDA_FA_VEC_MAX_Q knob to avoid full-context F16 K/V dequant scratch
src/llama-context.cpp           (+44)        # Skip-split callback wiring & LLAMA_EXPERT_PREFETCH=1 madvise prefill helper
src/llama-context.h             (+7)         # Prefetch state in copy_experts_info & sched_skip_split declaration
src/llama-graph.cpp             (+6)         # Additive/multiplicative decode router bias before argsort_top_k
src/llama-memory-hybrid-idx.cpp (+9/-1)      # LLAMA_QSA_RESERVE_NEW_MAX kpool reserve cap
src/llama-mmap.cpp              (+4/-2)      # LLAMA_MMAP_RANDOM=1 POSIX_MADV_RANDOM control
src/llama-moe-cache.cpp         (+459/-97)   # Admission gate, event D2H sync, ggml_add_inplace, skip_split, MTP skip, looped-layer aliasing / LOOP_WEIGHT, routing/prefill controls
src/llama-moe-cache.h           (+9)         # Router bias mode, is_route_bias_mul(), should_skip_split & build_experts interface updates
src/llama-vocab.cpp             (+2/-1)      # Native qwen4 pre-tokenizer support
```

</details>

---

## License

[MIT](LICENSE)
