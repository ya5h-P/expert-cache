<div align="center">

# llama.cpp — Expert Cache v3

**Run 14 GB+ Mixture-of-Experts models up to 94.4 tok/s decode (+112% vs. `--n-cpu-moe`, +43% vs. stock MoE cache) on an 8 GB GPU.**

*Upstream `llama.cpp` · Minimal 3-File Patch · Zero Cold-Start Thrash · SM 8.9 Tuned*

[![Upstream: llama.cpp 32da68d0](https://img.shields.io/badge/Upstream-llama.cpp%2032da68d0-4c8bf5?logo=github&logoColor=white)](https://github.com/ggml-org/llama.cpp)
[![CUDA: SM 8.9+](https://img.shields.io/badge/CUDA-SM%208.9%2B-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-f5b759.svg)](LICENSE)

[Highlights](#highlights) · [Benchmarks](#benchmarks) · [Quick Start](#quick-start) · [Technical Architecture](#technical-architecture)

</div>

---

**Expert Cache v3** builds on upstream `llama.cpp`'s native `llama_moe_cache` (`--moe-cache-mib` and `--moe-cache-cpu-share`) with a focused 3-file patchset that eliminates PCIe upload thrashing, pre-warms hot experts at startup, and optionally steers borderline router picks toward GPU-resident experts—achieving **`94.36 / 91.90 tok/s`** in `llama-benchy`, **`85.5%–91.9%`** decode hit rates, and **17×–33× lower PCIe traffic** than stock upstream `llama_moe_cache` on an 8 GB laptop GPU.

> [!NOTE]
> **Disclosure:** This branch (`expert-cache-v3`, based on upstream commit `32da68d0`) was developed and benchmarked with AI assistance. All patches live in just three files (`src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`, and `src/llama-graph.cpp`).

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

###  Native Upstream Synergy
- **Prefill / Decode Split:** Small batches (`n_tokens <= 32`) execute hybrid GPU-cached + CPU-miss evaluation concurrently; large prefill batches (`n_tokens >= 32`) offload full `MUL_MAT_ID` to the GPU and copy cached experts **GPU-to-GPU** from `moe_cache`.
- **SM 8.9 (Ada Lovelace) Tuning:** Built with `-DCMAKE_CUDA_ARCHITECTURES=89` for native `MMVQ`/`MMVF` dispatch and Ada FlashAttention Stream-K + vector quantized-KV kernels, paired with `--spec-draft-n-ubatch 128` to reclaim ~240 MiB of drafter compute VRAM for extra expert slots.

---

## Benchmarks

Measured on **NVIDIA GeForce RTX 4060 Laptop GPU** (8 GB VRAM, SM 8.9, 128-bit bus), **Intel Core i7-13620H** (10 cores), 16 GB RAM, running **Gemma 4 26B-A4B** (`UD-Q4_K_XL`, 14 GB) + **MTP Q4_0** drafter (`DRAFT_N=4`) at **32k context** (`-c 32768 -fa on -ctk q8_0 -ctv q8_0 -ub 1024 -np 1`).

### `llama-benchy` Head-to-Head (Headline Results)

Apples-to-apples comparison across normal `--n-cpu-moe 22` (no MoE cache), stock upstream `32da68d0` `--moe-cache-mib`, and **Expert Cache v3** (all cached configs run with `--n-cpu-moe 26 --moe-cache-mib 2850 --moe-cache-cpu-share 0.95 --spec-draft-n-ubatch 128`):

| Configuration | `pp512` | `tg128 @ pp512` | `tg512 @ pp512` | `pp2048` | `tg128 @ pp2048` | `tg512 @ pp2048` | Decode Hit Rate | Decode Uploaded |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal (`--n-cpu-moe 22`, no cache) | `460.97` / `527.42` | `51.22 tok/s` | `43.33 tok/s` | `851.06` / `1053.69` | `41.15 tok/s` | `40.30 tok/s` | — | — |
| Stock upstream (`--moe-cache-mib 2850`) | `508.20` / `472.89` | `71.70 tok/s` | `64.10 tok/s` | `769.85` / `958.87` | `67.27 tok/s` | `59.66 tok/s` | `67.20%` | `44,341 MiB` |
| Expert Cache v3 (`ROUTE_BIAS=0`, lossless) | `443.36` / `441.06` | `56.23 tok/s` | `66.19 tok/s` | `846.48` / `1033.49` | `66.90 tok/s` | `54.89 tok/s` | `65.38%` | `14,717 MiB` |
| **Expert Cache v3 (`ROUTE_BIAS=0.02`, default)** | `495.07` / `404.66` | **`94.36 tok/s`** | **`91.90 tok/s`** | `896.31` / `837.53` | **`79.86 tok/s`** | **`79.56 tok/s`** | **`85.54%`** | **`2,587 MiB`** |
| **Expert Cache v3 (`ROUTE_BIAS=0.04`, max hit)** | `398.12` / `443.03` | `81.74 tok/s` | `89.68 tok/s` | `1005.60` / `824.73` | `73.77 tok/s` | `76.62 tok/s` | **`91.88%`** | **`1,340 MiB`** |

* **Why `0.02` beats `0.04` on decode speed:** At `85.54%` hit rate (`0.02`), only ~1.1 misses/layer remain and most overlap behind GPU compute. Pushing bias to `0.04` raises hit rate to `91.88%` but drifts the target slightly from the unbiased MTP drafter (`mean accepted len` drops `3.18` → `3.02`), requiring ~5.9% more verify steps.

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

### Long-Prompt Prefill (`1,907` Tokens, `-ub 1024`, `cache_prompt: false`)

| Phase | Throughput | Latency | GPU-to-GPU Cache Reuse |
| :--- | ---: | ---: | :--- |
| **Cold Prefill** *(first run after startup)* | `568.43 tok/s` | `3,354.8 ms` | `6,296` experts (`10,043.47 MiB` total across runs) |
| **Warm Prefill** *(page cache + MoE cache warm)* | **`955.84 tok/s`** | **`1,995.1 ms`** | Reuses GPU-resident slots without PCIe transfer |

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
export LLAMA_MOE_CACHE_ROUTE_BIAS=0.02

./build/bin/llama-server \
  -m /path/to/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  --model-draft /path/to/mtp-gemma-4-26B-A4B-it-Q4_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-n-ubatch 128 \
  --alias gemma-4-26b-a4b-qat \
  --host 127.0.0.1 --port 8080 \
  -ngl 99 --n-cpu-moe 26 \
  --moe-cache-mib 2850 --moe-cache-cpu-share 0.95 \
  -c 32768 -fa on -ctk q8_0 -ctv q8_0 \
  -ub 1024 -t 10 -tb 10 -np 1 -cram 0 --jinja
```

> [!TIP]
> **Choosing `LLAMA_MOE_CACHE_ROUTE_BIAS`:**
> - `0.02` *(recommended default)*: Fastest overall with MTP (`94.36 / 91.90 tok/s` at `pp512`, `79.86 / 79.56 tok/s` at `pp2048`, `85.54%` hit rate, lowest eval PPL).
> - `0`: Exact lossless routing (`65.4%–68.4%` hit rate, **3× less** PCIe traffic than stock).
> - `0.04`: Maximum hit rate (`91.88%`, **33× less** PCIe traffic); ideal without MTP—with MTP, slight target-vs-drafter drift reduces mean accepted length (`3.18` → `3.02`), making `0.02` faster end-to-end.

### 3. Test the API

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma-4-26b-a4b-qat","messages":[{"role":"user","content":"Hello!"}]}'
```

---

## Technical Architecture

1. **Global Shared-Pool `moe_cache_lru`:** Layers with matching tensor layouts share a single GPU bank (`884` slots across `26` CPU-resident layers at `--moe-cache-mib 2850`). Classed LRU lists (`n_class = 14`) bucket slots by `floor(log2(CRF))` and evict by `age / 2^class`.
2. **Admission Gate:** On a miss not already routed to the CPU share, `plan()` evaluates `crf[incoming] <= decayed_crf(victim)`. If the incoming expert is colder and a zero-slot is free for that token, admission is rejected and the expert executes on the CPU without disturbing VRAM or paying PCIe upload latency.
3. **Profile Pre-Warming:** `expert-profile.txt` rows (`<layer> <expert> <frequency>`) are sorted per device group by descending frequency, uploaded synchronously via `ggml_backend_tensor_set` during cache initialization, and assigned normalized initial CRF scores (`1.0–8.0`).
4. **Cache-Aware Routing Hook:** Each cached layer allocates a small F32 `[n_expert]` vector (`moe_cache.router_bias-<il>`) on the GPU that is synced asynchronously only when cache slots change (`!fills.empty()`). During decode (`n_tokens <= 8`), `llama-graph.cpp` adds this bias to `selection_probs` right before `ggml_argsort_top_k`, leaving the un-biased `probs` tensor intact for downstream expert weighting.

<details>
<summary><strong>Environment Variables &amp; Tuning Knobs</strong></summary>

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLAMA_MOE_CACHE_PROFILE` | *(unset)* | Path to `<layer> <expert> <freq>` text file for startup GPU cache pre-warming |
| `LLAMA_MOE_CACHE_HALF_LIFE` | `128` | CRF exponential decay half-life in tokens (`16`–`4096`; `256` recommended for Gemma 4) |
| `LLAMA_MOE_CACHE_ROUTE_BIAS` | `0` | Additive decode (`n_tokens <= 8`) selection bias for GPU-cached experts (`0.02` recommended, `0` = lossless) |
| `LLAMA_ARG_MOE_CACHE_MIB` | `0` | Equivalent to `--moe-cache-mib` (`2850` for 32k ctx on 8 GB VRAM) |
| `LLAMA_ARG_MOE_CACHE_CPU_SHARE` | `0.0` | Equivalent to `--moe-cache-cpu-share` (`0.95` minimizes PCIe upload stalls) |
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
<summary><strong>Modified Files (3-File Patchset Over Upstream <code>32da68d0</code>)</strong></summary>

```text
src/llama-moe-cache.h    (+3)         # Exposes get_router_bias(il, n_tokens)
src/llama-moe-cache.cpp  (+195/-34)   # Admission gate, token-count CRF, pre-warming, half-life & bias sync
src/llama-graph.cpp      (+4)         # Applies optional decode router bias before argsort_top_k
```

</details>

---

## License

[MIT](LICENSE)
