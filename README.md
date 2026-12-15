<div align="center">

# llama.cpp — Expert Cache v4.5

**Run 14–28 GB+ Mixture-of-Experts models up to 97.4 tok/s on Gemma 4 26B-A4B (94.1 / 83.6 tok/s at pp2048 / pp4096) and 64.8 tok/s decode / 423.6 tok/s server prefill on Qwen4 35B-A3B (even at 256k context) on an 8 GB GPU.**

*Upstream `llama.cpp` · Engine, Rolling Prefill &amp; CUDA Patchset · Zero Cold-Start Thrash · SM 8.9 Tuned*

[![Upstream: llama.cpp 32da68d0](https://img.shields.io/badge/Upstream-llama.cpp%2032da68d0-4c8bf5?logo=github&logoColor=white)](https://github.com/ggml-org/llama.cpp)
[![CUDA: SM 8.9+](https://img.shields.io/badge/CUDA-SM%208.9%2B-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-f5b759.svg)](LICENSE)

[Benchmarks](#benchmarks) · [Quick Start](#quick-start) · [Technical Info](#technical-info)

</div>

---

**Expert Cache v4.5** builds on upstream `llama.cpp`'s native `llama_moe_cache` (`--moe-cache-mib` and `--moe-cache-cpu-share`) with an expanded patchset across `llama.cpp` and `ggml`—including medium-batch sub-batching (`LLAMA_MOE_CACHE_SUBBATCH_MAX`), pinned miss staging, optional layer-major rolling prefill (`llama_rolling_prefill`) with dirty-tracked persistent backup &amp; overlapped restore, direct `D=512` `q8_0` MMA FlashAttention (`GGML_CUDA_FA_Q8`), drafter FA `f16` scratch borrowing (`GGML_CUDA_FA_SHARED_F16`), and scheduler input hoisting (`GGML_SCHED_HOIST_INPUTS`)—achieving up to **`97.35 tok/s`** (`94.09 tok/s @ pp2048`, `83.60 tok/s @ pp4096`) on **Gemma 4 26B-A4B** and **`62.8–64.8 tok/s`** decode / **`423.6 tok/s`** server `pp8192` (`599–692 tok/s` standalone prefill) on **Qwen4 35B-A3B** (with `1,950 MiB` MoE cache even at **`256k` context**) on an 8 GB laptop GPU.

> [!NOTE]
> **Disclosure:** This branch (`expert-cache-v4.5`, based on upstream commit `32da68d0`) was developed and benchmarked with AI assistance across `src/`, `ggml/`, and `tests/`.

---

## Benchmarks

Measured on **NVIDIA GeForce RTX 4060 Laptop GPU** (8 GB VRAM, SM 8.9, 128-bit bus), **Intel Core i7-13620H** (10 cores), 16 GB RAM.

### Gemma 4 26B-A4B — `llama-benchy` Head-to-Head (`32k` Context)

Running **Gemma 4 26B-A4B** (`UD-Q4_K_XL`, 14 GB) + **MTP Q4_0** drafter (`DRAFT_N=4`) at **32k context** (`-c 32768 -fa on -ctk q8_0 -ctv q8_0 -ub 1024 -np 1`). All cached configs use `--n-cpu-moe 26 --moe-cache-mib 2850 --moe-cache-cpu-share 0.95 --spec-draft-n-ubatch 128`:

| Configuration | `pp512` | `tg128 @ pp512` | `tg512 @ pp512` | `pp2048` | `tg128 @ pp2048` | `tg512 @ pp2048` | Decode Hit Rate | Decode Uploaded |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal (`--n-cpu-moe 22`, no cache) | `460.97` / `527.42` | `51.22 tok/s` | `43.33 tok/s` | `851.06` / `1053.69` | `41.15 tok/s` | `40.30 tok/s` | — | — |
| Stock upstream (`--moe-cache-mib 2850`) | `508.20` / `472.89` | `71.70 tok/s` | `64.10 tok/s` | `769.85` / `958.87` | `67.27 tok/s` | `59.66 tok/s` | `67.20%` | `44,341 MiB` |
| Expert Cache v3 (`ROUTE_BIAS=0`, lossless) | `443.36` / `441.06` | `56.23 tok/s` | `66.19 tok/s` | `846.48` / `1033.49` | `66.90 tok/s` | `54.89 tok/s` | `65.38%` | `14,717 MiB` |
| **Expert Cache v3 (`ROUTE_BIAS=0.02`, default)** | `495.07` / `404.66` | **`94.36 tok/s`** | **`91.90 tok/s`** | `896.31` / `837.53` | **`79.86 tok/s`** | **`79.56 tok/s`** | **`85.54%`** | **`2,587 MiB`** |
| **Expert Cache v3 (`ROUTE_BIAS=0.04`, max hit)** | `398.12` / `443.03` | `81.74 tok/s` | `89.68 tok/s` | `1005.60` / `824.73` | `73.77 tok/s` | `76.62 tok/s` | **`91.88%`** | **`1,340 MiB`** |

* **Why `0.02` beats `0.04` on decode speed:** At `85.54%` hit rate (`0.02`), only ~1.1 misses/layer remain and most overlap behind GPU compute. Pushing bias to `0.04` raises hit rate to `91.88%` but drifts the target slightly from the unbiased MTP drafter (`mean accepted len` drops `3.18` → `3.02`), requiring ~5.9% more verify steps.
* **Expert Cache v4 (`Gemma 4`, `ROUTE_BIAS=0.035`, `SKIP_EDGES=1`, `RO_PREFILL=1` + event sync / in-place skip-split):** Adding `LLAMA_MOE_CACHE_ROUTE_BIAS_SKIP_EDGES=1` and the shared sync/skip-split patches reached **`97.35 / 95.11 tok/s`** at `pp512` (`pp512`: `529.65 / 497.95 tok/s`), **`86.42 / 91.27 tok/s`** at `pp2048` (`pp2048`: `951.67 / 899.74 tok/s`), **`90.90%`** decode hit rate, **`2,071 MiB`** uploaded (`2,070.59 MiB`), and **`22.58%`** CPU splits skipped (`7,862 / 34,814`).
* **Expert Cache v4.5 (`Gemma 4`, + direct `D=512` `q8_0` MMA FA, shared FA `f16` scratch &amp; hoisted inputs, `--runs 1`):** Measured `pp2048` = **`895.39 tok/s`** / `tg128 @ pp2048` = **`94.09 tok/s`** and `pp4096` = **`982.85 tok/s`** / `tg128 @ pp4096` = **`83.60 tok/s`** (**`+20.5%`** vs `69.36 tok/s` pre-v4.5 at 4k), with target/drafter compute buffers down to **`428.30 / 23.25 MiB`** (`493 MiB` free VRAM).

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

### Qwen4 35B-A3B (`UD-IQ4_XS`, 256 Experts, Embedded `blk.40` MTP, `--lazy-mode on`)

Measured with `-ngl 99 --n-cpu-moe 40 -c 32768 -fa on -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0 --spec-type draft-mtp --spec-draft-n-max 2`, `HALF_LIFE=256`, `ROUTE_BIAS=0.02`, `RO_PREFILL=1`, `GGML_CUDA_FA_VEC_MAX_Q=1024`, and `expert-profile.txt` pre-warming:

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

#### Optional Module: Rolling Layer-Major Prefill (`LLAMA_ROLLING_PREFILL=1`, Qwen4)

Standalone optional runtime module (`llama_rolling_prefill`) that flips prompts at or above `min(n_ubatch, 256)` tokens (overridable via `LLAMA_ROLLING_PREFILL_MIN_TOKENS`) to **layer-major execution** — streaming each host-mmapped expert layer once across all ubatches in the batch via a 2-slot double-buffered GPU ring borrowed from `llama_moe_cache` (`0` extra weight VRAM), then restoring the warm decode MoE cache profile cleanly afterward. Byte-for-byte identical outputs vs. standard prefill (safe no-op on architectures without a rolling graph builder, such as Gemma 4):

| Benchmark (`Qwen4 35B-A3B`, `-b 8192 -ub 1024`) | Before (`LLAMA_ROLLING_PREFILL=0`) | After (`LLAMA_ROLLING_PREFILL=1`, v4.5) | Speedup | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **`llama-benchy` `pp2048`** *(server + MTP)* | `167.27 t/s` (`12.25 s`) | **`168.73 ± 4.35 t/s`** (`12.14 s`) | `1.01×` *(1.48× vs initial rolling)* | Medium-batch sub-batching fixes `13`-tok split; `tg128 = 57.44 t/s` |
| **`llama-benchy` `pp4096`** *(server + MTP)* | `138.01 ± 2.01 t/s` (`29.68 s`) | **`329.18 ± 7.01 t/s`** (`12.45 s`) | **`2.39×`** | Rolling `1,024`-tok tail (`min_tokens = 256`); **`tg128 = 64.76 ± 3.90 t/s`** |
| **`llama-benchy` `pp8192`** *(server + MTP)* | `136.48 ± 0.77 t/s` (`60.02 s`) | **`423.63 ± 12.36 t/s`** (`19.35 s`) | **`3.10×`** | Persistent dirty-tracked backup + async overlapped restore; `tg128 = 54.38 t/s` |
| **`llama-completion` `4,225` tok** | `245.67 tok/s` (`17.20 s`) | **`599.01 tok/s`** (`7.05 s`) | **`2.44×`** | `diff` 0 vs. baseline (`out_4k_base.txt`); compute `1024.14 MiB` |
| **`llama-completion` `8,028` tok** | `276.95 tok/s` (`28.99 s`) | **`692.30 tok/s`** (`11.60 s`) | **`2.50×`** | `diff` 0 vs. baseline; `31.07 tok/s` decode (`98.87%` hit rate) |

### Perplexity & Prefill Validation (Gemma 4 26B-A4B)

<details>
<summary><strong>Long-Generation Throughput &amp; Perplexity Validation (<code>2 × 1,024</code> Tokens: Code + Prose)</strong></summary>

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

</details>

<details>
<summary><strong>Long-Prompt Prefill (<code>1,907</code> Tokens, <code>-ub 1024</code>, <code>cache_prompt: false</code>)</strong></summary>

| Phase | Throughput | Latency | GPU-to-GPU Cache Reuse |
| :--- | ---: | ---: | :--- |
| **Cold Prefill** *(first run after startup)* | `568.43 tok/s` | `3,354.8 ms` | `6,296` experts (`10,043.47 MiB` total across runs) |
| **Warm Prefill** *(page cache + MoE cache warm)* | **`955.84 tok/s`** | **`1,995.1 ms`** | Reuses GPU-resident slots without PCIe transfer |

</details>

---

## Quick Start

### Prerequisites
- Linux with an NVIDIA GPU + CUDA Toolkit (`86` for RTX 30xx, `89` for RTX 40xx, `120` for RTX 50xx)
- `cmake`, `gcc`/`g++`, and `nproc`
- Model + drafter GGUF weights (e.g., Gemma 4 26B-A4B `UD-Q4_K_XL` + `mtp-gemma-4-26B-A4B-it-Q4_0.gguf`)

### 1. Clone & Build

```bash
git clone https://github.com/ya5h-P/expert-cache.git
cd expert-cache

# Replace 89 with your GPU's SM architecture (e.g. 86 for RTX 30xx, 89 for RTX 40xx, 120 for RTX 50xx)
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)" --target llama-server llama-bench llama-cli
```

### 2. Start `llama-server`

Copy-paste to run **Gemma 4 26B-A4B + MTP** on an 8 GB GPU (`32k` context):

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

*(Tip: `llama-server` defaults to `-lv 3`. Pass `-lv 4` if you want to see `llama_moe_cache` startup and shutdown summary stats—hit rate, uploaded MiB, and skipped CPU splits.)*

> [!TIP]
> **Choosing `LLAMA_MOE_CACHE_ROUTE_BIAS` (Gemma 4):**
> - `0.035` + `LLAMA_MOE_CACHE_ROUTE_BIAS_SKIP_EDGES=1` *(recommended default)*: Best overall speed + hit rate (`97.35 / 95.11 tok/s` at `pp512`, `86.42 / 91.27 tok/s` at `pp2048`, `90.90%` hit rate, `2,071 MiB` uploaded, `22.58%` CPU splits skipped).
> - `0.02`: Strong MTP alignment (`94.36 / 91.90 tok/s` at `pp512`, `85.54%` hit rate, lowest eval PPL on our benchmark corpus; PPL effect is corpus-dependent).
> - `0`: Exact lossless routing (`65.4%–68.4%` hit rate, **3× less** PCIe traffic than stock).
> - `0.04`: Maximum hit rate (`91.88%`, **33× less** PCIe traffic); ideal without MTP—with MTP, slight target-vs-drafter drift reduces mean accepted length (`3.18` → `3.02`).

<details>
<summary><strong>Launch Qwen4 35B-A3B (<code>serve-qwen4-35b.sh</code> flags, 32k–256k context)</strong></summary>

```bash
export LD_LIBRARY_PATH="$PWD/build/bin:/opt/cuda/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
export LLAMA_MOE_CACHE_PROFILE="/path/to/qwen4-expert-profile.txt"
export LLAMA_MOE_CACHE_HALF_LIFE=256
export LLAMA_MOE_CACHE_ROUTE_BIAS=0.02
export LLAMA_MOE_CACHE_RO_PREFILL=1
export GGML_CUDA_FA_VEC_MAX_Q=1024
export LLAMA_EXPERT_PREFETCH=1
export LLAMA_ROLLING_PREFILL=1

./build/bin/llama-server \
  -m /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 128 \
  -ctkd q4_0 -ctvd q4_0 \
  --alias qwen4-35b-a3b \
  --host 127.0.0.1 --port 8080 \
  -ngl 99 --n-cpu-moe 40 \
  --moe-cache-mib 3700 --moe-cache-cpu-share 0 \
  -c 32768 -fa on -ctk q4_0 -ctv q4_0 \
  -b 8192 -ub 1024 -t 10 -tb 10 -np 1 -cram 0 --lazy-mode on --jinja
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

## Technical Info

### Key Optimizations

- **TinyLFU-Style Admission Gate & Token-Weighted CRF:** Incoming cache misses are only admitted if their decayed Combined Recency & Frequency (`CRF`) score exceeds the selected eviction victim's score; colder one-hit wonders run on the CPU instead of polluting VRAM or stalling PCIe. During speculative verification (`n_tokens > 1`), an expert's CRF increases by the exact number of tokens in the ubatch that selected it rather than a flat `+1`, keeping core experts protected across MTP verify batches.
- **Startup Profile Pre-Warming & Tunable Decay:** `LLAMA_MOE_CACHE_PROFILE` pre-loads top-ranked experts from `expert-profile.txt` directly into GPU cache slots and seeds initial CRF scores at startup, lifting cold-start hit rates and cutting initial PCIe uploads by **59%**. `LLAMA_MOE_CACHE_HALF_LIFE` adjusts exponential CRF decay (default `128` tokens; `256` tuned for Gemma 4) at runtime.
- **Cache-Aware Decode Routing (`LLAMA_MOE_CACHE_ROUTE_BIAS`):** Adds a small configurable bias `δ` to `selection_probs` for GPU-cached experts during decode (`n_tokens <= 8`) right before `top-k` selection, while leaving `probs` (used to weight chosen experts' outputs) completely untouched.
- **Zero-Overhead Empty CPU Split Skip & In-Place Merge (`should_skip_split`):** When `MOE_CACHE_CPU_SHARE > 0` leaves zero misses for the CPU on a layer (~86.7% of layers on Qwen4, ~22.6% on Gemma 4), `ggml_backend_sched` skips the CPU split altogether, suppresses the preceding GPU→CPU input prefetch, skips the `zero_buf` H2D copy, and switches `build_experts` to `ggml_add_inplace` so `ggml_graph_view` skips the merge `ADD` node cleanly without invalidating CUDA graphs—lifting Qwen4 `CPU_SHARE=0.95` `tg256` decode from **`29.4–38.4` to `46.5–50.2 tok/s`**.
- **Lighter Sync & Pinned D2H Readback:** Replaces full `cudaStreamSynchronize` during D2H expert-ID readback (`ids_buf` in pinned `CUDA_Host`) with a per-device `ggml_backend_event_t`, and reorders `callback_copy` before fallback `ggml_backend_synchronize(split_backend)` to halve redundant decode synchronizations.
- **Edge-Layer & Read-Only Prefill Guards:** `LLAMA_MOE_CACHE_ROUTE_BIAS_SKIP_EDGES=1` disables router bias on first/last layers (improving Gemma 4 hit rate to `90.90%` with `22.58%` skipped CPU splits), `LLAMA_MOE_CACHE_RO_PREFILL=1` prevents prefill batches (`> 8` tokens) from evicting decode slots, and `LLAMA_MOE_CACHE_ROUTE_BIAS_MODE=mul`, `LLAMA_MOE_CACHE_ADMIT_RATIO`, and `LLAMA_MOE_CACHE_CPU_MIN_MISS` offer fine-grained admission tuning.
- **Long-Context Qwen4 VRAM & Prefill Optimizations:** `GGML_CUDA_FA_VEC_MAX_Q=1024` lets Ada's quantized-KV vector FlashAttention kernel handle `q4_0` KV beyond `Q->ne[1] = 2`, cutting `ctx_tgt + ctx_dft` compute buffers at `256k` from `846.3 + 537.5 MiB` → **`346.3 + 49.1 MiB`** (**`~980 MiB` VRAM saved**, doubling `256k` MoE cache to `1,950 MiB`). Additional engine/tokenizer additions cap QSA `kpool` reserve scratch (`LLAMA_QSA_RESERVE_NEW_MAX`, default `512`, always-on), skip NextN/MTP layers (`il >= n_layer`) in `ctx_tgt`'s MoE cache, add `LLAMA_EXPERT_PREFETCH=1` (`madvise(MADV_WILLNEED)` next host expert during `copy_experts` prefill, trimming `pp2048` TTFT ~4.5%), add `LLAMA_MMAP_RANDOM=1` for `mmap` thrash control, and add native `qwen4` pre-tokenizer support.
- **Native Upstream Synergy:** Small batches (`n_tokens <= 32`) execute hybrid GPU-cached + CPU-miss evaluation concurrently; large prefill batches (`n_tokens >= 32`) offload full `MUL_MAT_ID` to the GPU and copy cached experts **GPU-to-GPU** from `moe_cache`. Built with `-DCMAKE_CUDA_ARCHITECTURES=89` for native `MMVQ`/`MMVF` dispatch and Ada FlashAttention Stream-K + vector quantized-KV kernels, paired with `--spec-draft-n-ubatch 128` to reclaim ~240 MiB of drafter compute VRAM for extra expert slots.
- **Optional Rolling Layer-Major Prefill (`LLAMA_ROLLING_PREFILL=1`):** Decoupled module ([`llama-rolling-prefill.{h,cpp}`](src/llama-rolling-prefill.h)) that streams each layer's host-mmapped experts once across all ubatches of a `qwen4exp` batch (`-b 8192 -ub 1024`) into a 2-slot double-buffered GPU ring borrowed from `llama_moe_cache` (`borrow_tail_slots()`, or dedicated fallback ring), keeping the residual stream GPU-resident with automatic host fallback and preserving the warm MoE cache profile for decode. In v4.5, lowers the default trigger threshold to `min(n_ubatch, 256)` tokens (capturing `llama-server`'s `1,024`-token checkpoint tails), keeps a dirty-tracked host backup of borrowed tail slots across requests (`LLAMA_ROLLING_KEEP_BACKUP=1` via `consume_tail_dirty()`), and overlaps async slot restore (`start_restore()`) with Stage 2 `head` evaluation.
- **Medium-Batch Sub-Batching &amp; Pinned Miss-Upload Staging (`v4.5`):** Caps `n_ubatch_eff` to `<= 8` tokens on causal `9..LLAMA_MOE_CACHE_SUBBATCH_MAX` (default `64`) prompts so `llama-server` checkpoint chunks (e.g., 13-token system prompts) and short turns stay on `llama_moe_cache` instead of streaming 16.64 GiB over PCIe, and routes unpinned `mmap` expert miss uploads in `llama_moe_cache::copy()` through a reusable 16 MiB pinned `CUDA_Host` staging buffer (`upload_staged()`).
- **Direct `q8_0` MMA FlashAttention for `D=512` (`GGML_CUDA_FA_Q8=1/2`, `v4.5`):** Dequantizes `q8_0` K/V tiles on the fly via bit-level `__byte_perm` `int8 → half2` conversion in `flash_attn_load_tile_impl<..., block_q8_0, half2>` across 12 explicit `Q8_0` template instances (verified `4782/4782` passing in `test-backend-ops` for both `GGML_CUDA_FA_Q8=1` and `=2`), eliminating full-context `F16` KV conversion on Gemma 4's global `D=512` layers during decode, MTP verify, and (`=2`) prefill.
- **Shared Drafter FA `f16` Scratch &amp; Scheduler Input Hoisting (`GGML_CUDA_FA_SHARED_F16=1`, `GGML_SCHED_HOIST_INPUTS=1`, `v4.5`):** Flags MTP drafter `FLASH_ATTN_EXT` ops (`cparams.ctx_other != nullptr`) via `ggml_flash_attn_ext_set_borrow_f16()` to borrow the target's idle compute buffer using non-blocking `cudaEventRecord` + `cudaStreamWaitEvent`, and hoists `GGML_TENSOR_FLAG_INPUT` copies to each backend's first split to eliminate mid-buffer VRAM fragmentation (`-15.65 MiB` on Qwen4 32k; Gemma 4 32k target compute `542 → 428.30 MiB`), alongside `#pragma unroll 8` in `fattn-vec.cuh` and `(512, 512, 64)` Ampere `256/256` tile tuning in `fattn-mma-f16.cuh`.

### Architecture

1. **Global Shared-Pool `moe_cache_lru` & Layer Aliasing:** Layers with matching tensor layouts share a single GPU bank (`884` slots across `26` CPU-resident layers at `--moe-cache-mib 2850` on Gemma 4; up to `~2,276` slots across `40` layers at `--moe-cache-mib 3700` on Qwen4), while skipping NextN/MTP layers (`il >= n_layer`) in `ctx_tgt`'s cache. Virtual/physical layer aliasing (`phys_of`, `aliases`, `first_layer_of`) deduplicates VRAM slots and PCIe uploads for looped/weight-tied MoE architectures, with optional loop-weighted CRF scaling (`LLAMA_MOE_CACHE_LOOP_WEIGHT=1`). Classed LRU lists (`n_class = 14`) bucket slots by `floor(log2(CRF))` and evict by `age / 2^class`.
2. **Admission Gate & CPU Miss Skip:** On a miss not already routed to the CPU share, `plan()` evaluates `ecrf <= vcrf * admit_ratio`. If the incoming expert is colder and a zero-slot is free, admission is rejected and the expert executes on CPU. When a layer has zero CPU misses (`cpu_experts.empty()`), `should_skip_split` skips the CPU split, bypasses GPU→CPU input prefetch and `zero_buf` H2D copy, and runs `ggml_graph_view(..., 1, n_nodes)` past the `ggml_add_inplace` merge node (falling back to an async `zero_buf` copy into `input_cpy` when the consumer is not an in-place `ADD` node 0, still avoiding CPU compute).
3. **Profile Pre-Warming & Pinned/Event Sync:** `expert-profile.txt` rows (`<layer> <expert> <frequency>`) are sorted per device group by descending frequency and uploaded at startup with normalized initial CRF (`1.0–8.0`). During decode, `copy()` reads selected expert IDs into pinned `CUDA_Host` (`ids_buf`) using a per-device `ggml_backend_event_t`, stages unpinned `mmap` miss slices through a reusable 16 MiB pinned `CUDA_Host` buffer (`upload_staged()`), and runs `callback_copy` before fallback `ggml_backend_synchronize`.
4. **Cache-Aware Routing Hook:** Each cached layer allocates a small F32 `[n_expert]` vector (`moe_cache.router_bias-<il>`) synced asynchronously when cache slots change. During decode (`n_tokens <= 8`), `llama-graph.cpp` applies additive or multiplicative (`ROUTE_BIAS_MODE=mul`) bias to `selection_probs` before `ggml_argsort_top_k`, optionally skipping edge layers (`ROUTE_BIAS_SKIP_EDGES=1`) while keeping `probs` untouched.
5. **Quantized-KV, Shared Scratch & Hoisted Graph Inputs:** Setting `GGML_CUDA_FA_VEC_MAX_Q=1024` routes `q4_0` KV queries up to `1024` tokens directly through `fattn-vec` (`cols_per_block=2`), while `GGML_CUDA_FA_Q8=1` reads `D=512` `q8_0` K/V tiles directly in `fattn-mma-f16.cuh` without `F16` conversion. When `F16` scratch is needed by an MTP drafter, `GGML_CUDA_FA_SHARED_F16=1` reuses the target's idle compute buffer via CUDA events, `GGML_SCHED_HOIST_INPUTS=1` hoists graph inputs to each backend's first split, `LLAMA_QSA_RESERVE_NEW_MAX` caps initial QSA `kpool` reserve buffers, and `LLAMA_EXPERT_PREFETCH=1` issues `madvise(MADV_WILLNEED)` during `sched_copy_experts`.
6. **Optional Rolling Layer-Major Prefill Module (`llama_rolling_prefill`):** When `LLAMA_ROLLING_PREFILL=1` on a `qwen4exp` prompt with `n_tokens >= min(n_ubatch, 256)`, `decode_rolling_qwen4exp` snapshots per-ubatch KV/Recurrent/QSA/PLE state across the memory contexts, backs up borrowed `llama_moe_cache` tail slots via pinned D2H staging when dirty (`consume_tail_dirty()`), evaluates embed → per-layer across all ubatches with 4-thread parallel host staging + 3-layer `MADV_WILLNEED` lookahead + GPU-resident `res_hc` (auto host fallback under `256 MiB` free headroom) → head, and overlaps async tail-slot restore (`start_restore()`) with Stage 2 `head` evaluation before returning to decode.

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
| `LLAMA_MOE_CACHE_SUBBATCH_MAX` | `64` | Sub-batch causal prompts of `9..N` tokens into `<= 8`-token ubatches (`0` disables) so checkpoint splits stay in `llama_moe_cache` |
| `GGML_CUDA_FA_VEC_MAX_Q` | `0` *(arch default)* | Max `Q->ne[1]` for quantized-KV `fattn-vec` (`1024` saves up to ~980 MiB `F16` K/V scratch at `256k`) |
| `GGML_CUDA_FA_Q8` | `1` | Direct `q8_0` MMA FlashAttention for `D=512`: `1` = small batches `<= 32`, `2` = all batch sizes, `0` = disabled |
| `GGML_CUDA_FA_SHARED_F16` | `1` | Let MTP drafter borrow target's idle compute buffer for FA `f16` K/V conversion via CUDA events (`0` = per-graph fallback) |
| `GGML_SCHED_HOIST_INPUTS` | `1` | Copy `GGML_TENSOR_FLAG_INPUT` tensors in each backend's first split (`0` disables) to eliminate mid-buffer VRAM fragmentation |
| `LLAMA_QSA_RESERVE_NEW_MAX` | `512` | Caps QSA `kpool` `st.n_new` reserve size during `init_full()` |
| `LLAMA_EXPERT_PREFETCH` | `0` | Set `1` to call `madvise(MADV_WILLNEED)` on the next host expert tensor in `sched_copy_experts` |
| `LLAMA_MMAP_RANDOM` | `0` | Set `1` to hint `POSIX_MADV_RANDOM` and skip upfront `POSIX_MADV_WILLNEED` on mmap weights |
| `LLAMA_ARG_MOE_CACHE_MIB` | `0` | Equivalent to `--moe-cache-mib` (`2850` for Gemma 4 32k; `3700` for Qwen4 32k on 8 GB VRAM) |
| `LLAMA_ARG_MOE_CACHE_CPU_SHARE` | `0.0` | Equivalent to `--moe-cache-cpu-share` (`0.95` for Gemma 4; `0` or `0.95` for Qwen4) |
| `LLAMA_ARG_SPEC_DRAFT_N_UBATCH` | `n_ubatch` | Equivalent to `--spec-draft-n-ubatch` (`128` saves ~240 MiB VRAM on Gemma 4 MTP) |
| `LLAMA_ROLLING_PREFILL` | `0` | Set `1` to enable optional layer-major rolling prefill on multi-ubatch Qwen4 prompts |
| `LLAMA_ROLLING_GPU_RESIDUAL` | `1` | Keep rolling `res_hc` stream GPU-resident across layers (`0` forces host fallback) |
| `LLAMA_ROLLING_PREFILL_READERS` | `4` | Worker threads (`1`–`8`) copying host weights into pinned staging buffers |
| `LLAMA_ROLLING_PREFILL_DONTNEED` | `0` | Set `1` to issue `MADV_DONTNEED` on finished mmapped layers (`0` keeps hot pages cached for decode) |
| `LLAMA_ROLLING_KEEP_BACKUP` | `1` | Keep dirty-tracked host backup of borrowed MoE cache tail slots across rolling prefills (`0` frees on `end()`) |
| `LLAMA_ROLLING_PREFILL_MIN_TOKENS` | `min(n_ubatch, 256)` | Minimum batch tokens required to engage rolling prefill |
| `LLAMA_ROLLING_PREFILL_DEBUG` | `0` | Set `1` to log per-stage rolling timings (`snap`, `backup`, `wait`, `alloc`, `compute`, `restore`) |

</details>

<details>
<summary><strong>VRAM Budget Breakdown (Gemma 4 26B-A4B, RTX 4060 Laptop 8 GB, 32k Context)</strong></summary>

| Component | VRAM (MiB) | Notes |
| :--- | ---: | :--- |
| Target GPU weights (`--n-cpu-moe 26`) | `2,956` | 4 full layers + embeddings/attention/shared MLPs |
| GPU MoE Expert Cache + Target KV (`32k` global + `2k` SWA, `q8_0`) | `3,413` | `~2,860 MiB` MoE cache (`884` shared slots) + `~553 MiB` KV cache |
| Target Compute Buffer (`-ub 1024`) | `428.3` | Main graph workspace (down from `542 MiB` via `GGML_SCHED_HOIST_INPUTS=1`) |
| MTP Drafter (`23.25 MiB` compute) + Runtime / CUDA | `~566` | Draft `f16` FA scratch eliminated via `GGML_CUDA_FA_SHARED_F16=1` &amp; `GGML_CUDA_FA_Q8=1` |
| **Free Headroom** | **`493`** | **`7,364 MiB` total active** out of `7,857 MiB` allocatable (`+286 MiB` freed vs pre-v4.5) |

*(For `64k` / `96k` contexts, use `--moe-cache-mib 2200` / `1800`; at `32k`, extra free VRAM also leaves room to bump `--moe-cache-mib` beyond `2850`.)*

</details>

<details>
<summary><strong>Modified Files (42-File Patchset Over Upstream <code>32da68d0</code>, <code>+3,386 / -136</code>)</strong></summary>

```text
ggml/include/ggml-backend.h                                       (+4)        # ggml_backend_sched_set_skip_split_callback API
ggml/include/ggml.h                                               (+6)        # ggml_flash_attn_ext_set_borrow_f16 API
ggml/src/ggml.c                                                   (+8)        # FLASH_ATTN_EXT borrow-f16 op_param helper
ggml/src/ggml-backend.cpp                                         (+144/-9)   # Empty CPU split skip, prefetch suppression, zero-fill/add_inplace skip, hoisted inputs
ggml/src/ggml-cuda/fattn-common.cuh                               (+108/-4)   # Direct block_q8_0 tile loader & shared f16 scratch offsets
ggml/src/ggml-cuda/fattn-mma-f16.cuh                              (+27/-5)    # ggml_cuda_fattn_kv_offs, Q8_0 cases & D=512 ncols=64 tile tuning
ggml/src/ggml-cuda/fattn-vec.cuh                                  (+1/-1)     # #pragma unroll 8 on i_KQ_0 loop
ggml/src/ggml-cuda/fattn.cu                                       (+149/-10)  # GGML_CUDA_FA_VEC_MAX_Q, GGML_CUDA_FA_Q8 & GGML_CUDA_FA_SHARED_F16 event sharing
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-*.cu (12,+12)    # Explicit (512, 512, Q8_0, Q8_0) MMA FlashAttention instantiations
src/CMakeLists.txt                                                (+1)        # Build llama-rolling-prefill.cpp
src/llama-context.{h,cpp}                                         (+456/-2)   # Skip-split wiring, sub-batching, expert prefetch & decode_rolling_qwen4exp
src/llama-graph.{h,cpp}                                           (+21/-3)    # Decode router bias & drafter borrow-f16 hook
src/llama-kv-cache.{h,cpp}                                        (+31)       # State snapshot/restore helpers for rolling prefill
src/llama-memory-hybrid-idx.{h,cpp}                               (+50/-1)    # QSA kpool reserve cap (LLAMA_QSA_RESERVE_NEW_MAX) & rolling snapshot helpers
src/llama-memory-hybrid.{h,cpp}                                   (+34)       # Hybrid memory rolling snapshot helpers
src/llama-memory-recurrent.{h,cpp}                                (+53)       # Recurrent/SSM state snapshot/restore helpers for rolling prefill
src/llama-mmap.cpp                                                (+4/-2)     # LLAMA_MMAP_RANDOM=1 POSIX_MADV_RANDOM control
src/llama-moe-cache.{h,cpp}                                       (+580/-98)  # Admission gate, routing bias, skip_split, pinned staging, borrow/dirty tail API
src/llama-rolling-prefill.{h,cpp}                                 (+1122)     # Optional decoupled rolling layer-major prefill module
src/llama-vocab.cpp                                               (+2/-1)     # Native qwen4 pre-tokenizer support
src/models/{models.h,qwen4exp.cpp}                                (+559)      # Layer-major rolling prefill graph builder for Qwen4
tests/test-backend-ops.cpp                                        (+14)       # Gemma 4 D=512 and D=256 Q8_0 FlashAttention test cases
```

</details>

---

## License

[MIT](LICENSE)
