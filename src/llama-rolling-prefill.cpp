#include "llama-rolling-prefill.h"

#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

static size_t rolling_mem_available() {
#if defined(__linux__)
    std::ifstream f("/proc/meminfo");
    std::string key;
    size_t kib = 0;
    std::string unit;
    while (f >> key >> kib) {
        std::getline(f, unit);
        if (key == "MemAvailable:") {
            return kib * 1024;
        }
    }
#endif
    return 0;
}

using rolling_scales_t = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

static std::vector<ggml_tensor *> rolling_layer_experts(
        const llama_layer & layer,
        const llama_weight_scales * ws = nullptr,
        std::vector<rolling_scales_t> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool rolling_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

} // namespace

struct llama_rolling_prefill::impl {
    static constexpr int32_t max_ring_slots = 2;
    static constexpr int32_t pinned_slot_id = max_ring_slots; // view index for pinned physical layers
    static constexpr int32_t max_view_slots = max_ring_slots + 1;

    struct device_ctx {
        ggml_backend_t backend = nullptr;
        ggml_backend_buffer_type_t buft = nullptr;

        // standalone ring buffer (used only when not borrowing from moe_cache)
        ggml_context_ptr ctx_buf;
        ggml_backend_buffer_ptr buf;

        // unified ring pool (aliased across all quant groups on this device)
        ggml_backend_buffer_t pool_buf = nullptr;
        size_t pool_offset = 0;
        size_t pool_slot_bytes = 0;
        size_t pool_size = 0;
        int32_t n_ring_slots = 0;
        int32_t n_pinned_phys = 0;
        ggml_tensor * pool_tensor = nullptr;
        std::vector<int32_t> streamed_layers; // non-pinned rolling visits on this device
        std::vector<int32_t> upload_order;    // ordered visits needing upload in current begin()
        size_t next_enqueue_idx = 0;
        std::array<int32_t, max_ring_slots> slot_layer = { -1, -1 };
        ggml_backend_event_ptr slot_ready[max_ring_slots];
        ggml_backend_event_ptr slot_done[max_ring_slots];
        std::vector<uint8_t> backup_buf;

        // scalar scale copies on device (if any)
        ggml_context_ptr ctx_scalars;
        ggml_backend_buffer_ptr buf_scalars;

        // async H2D copy backend and pinned double-buffered staging
        ggml_backend_ptr copy_backend;
        ggml_backend_buffer_ptr staging_buf;
        uint8_t * staging_ptr[2] = { nullptr, nullptr };
        size_t chunk_bytes = 32ull * 1024 * 1024;
        size_t staging_stride = 0;
        bool direct_io_ready = false;
        ggml_backend_event_ptr restore_ready;
        ggml_backend_event_ptr restore_done;
        ggml_backend_event_ptr chunk_done[2];
        bool chunk_in_flight[2] = { false, false };
        bool copy_initialized = false;
    };

    struct direct_source {
        int fd = -1;
        size_t file_off = 0;
        size_t file_size = 0;
    };

    struct layer_ctx {
        int32_t id = -1; // device index in devices
        int32_t phys_il = -1;
        int32_t n_expert = 0;
        int32_t phys_use_count = 0; // how many logical layers share this physical layer
        size_t slot_bytes = 0;      // exact padded VRAM bytes needed for this physical layer
        bool pinned = false;
        size_t pinned_offset = 0;   // byte offset relative to d.pool_tensor
        bool pinned_resident = false;
        bool pinned_uploaded = false;
        bool pinned_event_pending = false;
        ggml_backend_event_ptr pinned_ready;
        std::vector<ggml_tensor *> experts;
        std::vector<direct_source> direct_sources;
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
        bool keep_in_cache = true;
        bool use_direct = false;
        mutable bool warmed = false;
    };

    struct copy_task {
        int32_t slot = 0;
        int32_t il = -1;
        bool wait_done = false;
        bool is_restore = false;
    };

    llama_moe_cache * moe_cache = nullptr;
    bool borrowed = false;
    bool keep_backup = true;
    int evict_mode = -1; // -1 = auto, 0 = backup/restore, 1 = always evict borrowed tail
    bool backup_valid = false;
    bool restore_started = false;

    std::vector<device_ctx> devices;
    std::unordered_map<ggml_backend_t, int32_t> dev_idx_of_backend;
    std::vector<layer_ctx> layers;

    ggml_context_ptr ctx_views;
    std::unordered_map<const ggml_tensor *, std::array<ggml_tensor *, max_view_slots>> expert_views;
    std::unordered_map<const ggml_tensor *, std::array<rolling_scales_t, max_view_slots>> scale_views;

    int32_t active_slot = -1;
    bool rolling_active = false;
    std::vector<int32_t> active_visit_order;
    std::vector<int32_t> streamed_layers;
    std::vector<int32_t> layer_rank;
    std::vector<int32_t> layer_dev_rank;

    std::thread worker;
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<copy_task> queue;
    bool stop_worker_flag = false;
    bool worker_failed = false;
    std::exception_ptr worker_exc;

    // parallel reader pool to saturate NVMe/page-cache reads into pinned staging
    int n_readers = 4;
    bool use_dontneed = false;
    size_t direct_align = 4096;
    std::vector<int> direct_fds;
    std::vector<std::thread> reader_threads;
    std::mutex reader_mtx;
    std::condition_variable reader_cv_start;
    std::condition_variable reader_cv_done;
    uint64_t reader_job_id = 0;
    bool reader_stop = false;
    int reader_active = 0;
    bool reader_is_pread = false;
    int reader_fd = -1;
    size_t reader_file_off = 0;
    size_t reader_file_size = 0;
    std::atomic<bool> reader_pread_ok { true };
    uint8_t * reader_dst = nullptr;
    const uint8_t * reader_src = nullptr;
    size_t reader_bytes = 0;

    std::vector<bool> layer_is_last_alias;

    bool debug_stats = false;
    uint64_t stat_direct_bytes = 0;
    uint64_t stat_cached_bytes = 0;
    uint64_t stat_direct_fallbacks = 0;
    int64_t stat_direct_us = 0;
    int64_t stat_cached_us = 0;
    int64_t stat_wait_done_us = 0;
    int64_t stat_sync_us = 0;
    int64_t stat_io_us = 0;
    int64_t stat_submit_us = 0;

    impl(
            const llama_model & model,
            const std::vector<ggml_backend_t> & backends,
            const std::vector<ggml_backend_buffer_type_t> & bufts,
            llama_moe_cache * cache) :
            moe_cache(cache),
            layers(model.layers.size()) {
        size_t cfg_chunk_bytes = 32ull * 1024 * 1024;
        if (const char * env = std::getenv("LLAMA_ROLLING_PREFILL_CHUNK_MIB"); env && env[0] != '\0') {
            const long mib = std::strtol(env, nullptr, 10);
            if (mib >= 4 && mib <= 256) {
                cfg_chunk_bytes = (size_t) mib * 1024 * 1024;
            }
        }
        if (const char * env = std::getenv("LLAMA_ROLLING_PREFILL_READERS"); env && env[0] != '\0') {
            const long r = std::strtol(env, nullptr, 10);
            if (r >= 1 && r <= 16) {
                n_readers = (int) r;
            }
        }
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                const int32_t id = (int32_t) devices.size();
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
                d.chunk_bytes = cfg_chunk_bytes;
                dev_idx_of_backend[d.backend] = id;
            }
        }
        if (devices.empty() || model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || model.hparams.n_expert == 0) {
            return;
        }

        const int32_t n_layer = model.hparams.n_layer();
        std::unordered_map<const ggml_tensor *, int32_t> first_layer_of;
        bool any_layer = false;

        // discover all host-resident MoE layers per device and size one unified ring slot per device
        for (int32_t il = 0; il < n_layer; ++il) {
            std::vector<rolling_scales_t> scales;
            auto experts = rolling_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), rolling_is_host_weight)) {
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device_ctx & d) {
                return ggml_backend_get_device(d.backend) == model.dev_layer(il);
            });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            device_ctx & d = devices[id];
            const size_t align = std::max<size_t>(1, ggml_backend_buft_get_alignment(d.buft));

            layer_ctx & l = layers[il];
            l.id       = id;
            l.n_expert = (int32_t) experts[0]->ne[2];
            l.experts  = experts;
            l.scale_rows.assign(experts.size(), { 0, 0 });
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr && ggml_nelements(s) > 1) {
                        l.scale_rows[ip][k] = ggml_nelements(s) / experts[ip]->ne[2];
                    }
                }
            }

            const auto it_first = first_layer_of.find(experts[0]);
            if (it_first != first_layer_of.end() && rolling_layer_experts(model.layers[it_first->second]) == experts) {
                l.phys_il = it_first->second;
                l.scales  = layers[l.phys_il].scales;
            } else {
                first_layer_of[experts[0]] = il;
                l.phys_il = il;
                l.scales.resize(experts.size());
                size_t slot_need = 0;
                for (size_t ip = 0; ip < experts.size(); ++ip) {
                    const size_t exp_bytes = (size_t) (l.n_expert + 1) * experts[ip]->nb[2]; // +1 for CUDA MMQ padding
                    slot_need += GGML_PAD(exp_bytes, align);
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (l.scale_rows[ip][k] > 0 && scales[ip][k] != nullptr) {
                            l.scales[ip][k].resize(ggml_nelements(scales[ip][k]));
                            ggml_backend_tensor_get(scales[ip][k], l.scales[ip][k].data(), 0, ggml_nbytes(scales[ip][k]));
                            const size_t sbytes = (size_t) (l.n_expert + 1) * (size_t) l.scale_rows[ip][k] * sizeof(float);
                            slot_need += GGML_PAD(sbytes, align);
                        }
                    }
                }
                l.slot_bytes = GGML_PAD(slot_need, align);
                d.pool_slot_bytes = std::max(d.pool_slot_bytes, l.slot_bytes);
            }
            layers[l.phys_il].phys_use_count++;
            any_layer = true;
        }

        if (!any_layer) {
            return;
        }

        // try borrowing a unified tail pool from moe_cache on every active device
        // for looped models (phys_use_count >= 2), request extra VRAM to pin hot looped physical layers
        std::vector<llama_moe_cache::borrow_pool> borrowed_pools;
        if (moe_cache != nullptr) {
            std::unordered_map<ggml_backend_t, size_t> want_bytes;
            for (const device_ctx & d : devices) {
                if (d.pool_slot_bytes > 0) {
                    want_bytes[d.backend] = (size_t) max_ring_slots * d.pool_slot_bytes;
                }
            }
            for (size_t il = 0; il < layers.size(); ++il) {
                const layer_ctx & l = layers[il];
                if (l.id >= 0 && l.phys_il == (int32_t) il && l.phys_use_count >= 2) {
                    want_bytes[devices[l.id].backend] += l.slot_bytes;
                }
            }
            if (moe_cache->borrow_pool_tail(want_bytes, borrowed_pools)) {
                bool all_ok = true;
                std::unordered_map<ggml_backend_t, llama_moe_cache::borrow_pool> by_backend;
                for (const auto & bp : borrowed_pools) {
                    by_backend[bp.backend] = bp;
                }
                for (const device_ctx & d : devices) {
                    if (d.pool_slot_bytes == 0) {
                        continue;
                    }
                    const auto it = by_backend.find(d.backend);
                    if (it == by_backend.end() || it->second.size < d.pool_slot_bytes) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) {
                    borrowed = true;
                    for (size_t id = 0; id < devices.size(); ++id) {
                        device_ctx & d = devices[id];
                        if (d.pool_slot_bytes == 0) {
                            continue;
                        }
                        const auto & bp = by_backend[d.backend];
                        d.n_ring_slots = std::clamp((int32_t) (bp.size / d.pool_slot_bytes), 1, max_ring_slots);
                        d.pool_buf     = bp.buffer;
                        d.pool_offset  = bp.offset;
                        size_t used_bytes = (size_t) d.n_ring_slots * d.pool_slot_bytes;

                        // greedily pin looped physical layers into remaining borrowed VRAM
                        const size_t align = std::max<size_t>(1, ggml_backend_buft_get_alignment(d.buft));
                        for (size_t il = 0; il < layers.size(); ++il) {
                            layer_ctx & pl = layers[il];
                            if (pl.id != (int32_t) id || pl.phys_il != (int32_t) il || pl.phys_use_count < 2) {
                                continue;
                            }
                            const size_t off = GGML_PAD(used_bytes, align);
                            if (off + pl.slot_bytes <= bp.size) {
                                pl.pinned        = true;
                                pl.pinned_offset = off;
                                used_bytes       = off + pl.slot_bytes;
                                d.n_pinned_phys++;
                            }
                        }
                        d.pool_size = used_bytes;
                    }
                } else {
                    moe_cache->release_tail_slots();
                }
            }
        }

        if (!borrowed) {
            // standalone mode: allocate a single unified 2-slot ring buffer per active device
            bool alloc_ok = true;
            for (device_ctx & d : devices) {
                if (d.pool_slot_bytes == 0) {
                    continue;
                }
                const size_t total_required = (size_t) max_ring_slots * d.pool_slot_bytes;
                size_t free_vram = 0, total_vram = 0;
                ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &free_vram, &total_vram);
                if (total_vram > 0 && free_vram < total_required + 256ull * 1024 * 1024) {
                    LLAMA_LOG_WARN("llama_rolling_prefill: insufficient VRAM for standalone buffer (need %.2f MiB, free %.2f MiB); disabling rolling prefill\n",
                        total_required / (1024.0 * 1024.0), free_vram / (1024.0 * 1024.0));
                    alloc_ok = false;
                    break;
                }
                ggml_init_params p = { ggml_tensor_overhead(), nullptr, true };
                d.ctx_buf.reset(ggml_init(p));
                GGML_ASSERT(d.ctx_buf != nullptr);
                ggml_tensor * raw = ggml_new_tensor_1d(d.ctx_buf.get(), GGML_TYPE_I8, (int64_t) total_required);
                ggml_format_name(raw, "rolling.pool");
                d.buf = llama_memory_bufs::alloc_buf(d.ctx_buf.get(), d.buft, false, "Rolling prefill");
                ggml_backend_buffer_clear(d.buf.get(), 0);
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                d.pool_buf     = d.buf.get();
                d.pool_offset  = 0;
                d.pool_size    = total_required;
                d.n_ring_slots = max_ring_slots;
            }
            if (!alloc_ok) {
                for (device_ctx & d : devices) {
                    d.buf.reset();
                    d.ctx_buf.reset();
                    d.pool_buf = nullptr;
                    d.pool_size = 0;
                    d.n_ring_slots = 0;
                }
                for (layer_ctx & l : layers) {
                    l.id = -1;
                }
                return;
            }
        }

        // build per-slot views aliased into each device's unified pool and optional scalar scales on device
        size_t n_views = 0;
        for (const device_ctx & d : devices) {
            if (d.pool_buf != nullptr && d.pool_size > 0) {
                n_views++; // d.pool_tensor
            }
        }
        std::vector<size_t> n_scalars_dev(devices.size(), 0);
        for (size_t il = 0; il < layers.size(); ++il) {
            const layer_ctx & l = layers[il];
            if (l.id < 0 || l.phys_il != (int32_t) il) {
                continue;
            }
            const device_ctx & d = devices[l.id];
            const size_t n_slots_for_layer = l.pinned ? 1 : (size_t) d.n_ring_slots;
            n_views += n_slots_for_layer * l.experts.size();
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (l.scale_rows[ip][k] > 0) {
                        n_views += n_slots_for_layer;
                    } else {
                        ggml_tensor * s = k == LLAMA_MOE_CACHE_SCALE_WEIGHT
                            ? model.w_scales.get(l.experts[ip])
                            : model.w_scales.get_input(l.experts[ip]);
                        if (s != nullptr && ggml_nelements(s) == 1) {
                            n_scalars_dev[l.id]++;
                        }
                    }
                }
            }
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_scalars_dev[id] > 0) {
                ggml_init_params p = { n_scalars_dev[id] * ggml_tensor_overhead(), nullptr, true };
                devices[id].ctx_scalars.reset(ggml_init(p));
                GGML_ASSERT(devices[id].ctx_scalars != nullptr);
            }
        }

        if (n_views > 0) {
            ggml_init_params p = { n_views * ggml_tensor_overhead(), nullptr, true };
            ctx_views.reset(ggml_init(p));
            GGML_ASSERT(ctx_views != nullptr);
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            device_ctx & d = devices[id];
            if (d.pool_buf == nullptr || d.pool_size == 0) {
                continue;
            }
            d.pool_tensor = ggml_new_tensor_1d(ctx_views.get(), GGML_TYPE_I8, (int64_t) d.pool_size);
            ggml_format_name(d.pool_tensor, "rolling.pool.%zu", id);
            void * pool_addr = (uint8_t *) ggml_backend_buffer_get_base(d.pool_buf) + d.pool_offset;
            ggml_backend_tensor_alloc(d.pool_buf, d.pool_tensor, pool_addr);
        }

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_copies;
        for (size_t il = 0; il < layers.size(); ++il) {
            const layer_ctx & l = layers[il];
            if (l.id < 0 || l.phys_il != (int32_t) il) {
                continue;
            }
            device_ctx & d = devices[l.id];
            const size_t align = std::max<size_t>(1, ggml_backend_buft_get_alignment(d.buft));

            std::vector<std::array<ggml_tensor *, max_view_slots>> exp_vs(l.experts.size());
            std::vector<std::array<rolling_scales_t, max_view_slots>> scl_vs(l.experts.size());
            std::vector<rolling_scales_t> scalar_devs(l.experts.size());

            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                ggml_tensor * w = l.experts[ip];
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (l.scale_rows[ip][k] == 0) {
                        ggml_tensor * s = k == LLAMA_MOE_CACHE_SCALE_WEIGHT
                            ? model.w_scales.get(w)
                            : model.w_scales.get_input(w);
                        if (s != nullptr && ggml_nelements(s) == 1) {
                            scalar_devs[ip][k] = ggml_new_tensor_1d(d.ctx_scalars.get(), GGML_TYPE_F32, 1);
                            ggml_format_name(scalar_devs[ip][k], "rolling.scalar.%s.k%d", w->name, k);
                            scalar_copies.emplace_back(scalar_devs[ip][k], s);
                        }
                    }
                }
            }

            auto build_slot_views = [&](int32_t view_slot, size_t base_off, size_t limit_off) {
                size_t rel_off = base_off;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * w = l.experts[ip];
                    ggml_tensor * ev = ggml_new_tensor_3d(ctx_views.get(), w->type, w->ne[0], w->ne[1], l.n_expert);
                    GGML_ASSERT(ev->nb[2] == w->nb[2]);
                    ev->view_src  = d.pool_tensor;
                    ev->view_offs = rel_off;
                    ev->buffer    = d.pool_buf;
                    ev->data      = (uint8_t *) d.pool_tensor->data + rel_off;
                    ggml_backend_buffer_init_tensor(d.pool_buf, ev);
                    ggml_format_name(ev, "rolling.%s.s%d", w->name, view_slot);
                    exp_vs[ip][view_slot] = ev;
                    rel_off += GGML_PAD((size_t) (l.n_expert + 1) * w->nb[2], align);

                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        const int64_t rows = l.scale_rows[ip][k];
                        if (rows > 0) {
                            ggml_tensor * sv = rows == 1
                                ? ggml_new_tensor_1d(ctx_views.get(), GGML_TYPE_F32, l.n_expert)
                                : ggml_new_tensor_2d(ctx_views.get(), GGML_TYPE_F32, rows, l.n_expert);
                            sv->view_src  = d.pool_tensor;
                            sv->view_offs = rel_off;
                            sv->buffer    = d.pool_buf;
                            sv->data      = (uint8_t *) d.pool_tensor->data + rel_off;
                            ggml_backend_buffer_init_tensor(d.pool_buf, sv);
                            ggml_format_name(sv, "rolling.%s.s%d.k%d", w->name, view_slot, k);
                            scl_vs[ip][view_slot][k] = sv;
                            rel_off += GGML_PAD((size_t) (l.n_expert + 1) * (size_t) rows * sizeof(float), align);
                        } else {
                            scl_vs[ip][view_slot][k] = scalar_devs[ip][k];
                        }
                    }
                }
                GGML_ASSERT(rel_off <= limit_off);
            };

            if (l.pinned) {
                build_slot_views(pinned_slot_id, l.pinned_offset, l.pinned_offset + l.slot_bytes);
            } else {
                for (int32_t slot = 0; slot < d.n_ring_slots; ++slot) {
                    build_slot_views(slot, (size_t) slot * d.pool_slot_bytes, (size_t) (slot + 1) * d.pool_slot_bytes);
                }
            }

            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                expert_views[l.experts[ip]] = exp_vs[ip];
                scale_views[l.experts[ip]]  = scl_vs[ip];
            }
        }

        for (device_ctx & d : devices) {
            if (d.ctx_scalars) {
                d.buf_scalars = llama_memory_bufs::alloc_buf(d.ctx_scalars.get(), d.buft, false, "Rolling prefill scalars");
                ggml_backend_buffer_set_usage(d.buf_scalars.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        for (const auto & [dst, src] : scalar_copies) {
            float v = 1.0f;
            ggml_backend_tensor_get(src, &v, 0, sizeof(v));
            ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
        }

        build_schedule(nullptr);

#ifdef __linux__
        {
            const long ps = sysconf(_SC_PAGE_SIZE);
            if (ps > 0 && ((size_t) ps & ((size_t) ps - 1)) == 0) {
                direct_align = std::max<size_t>(4096, (size_t) ps);
            }
        }
#endif
        size_t n_cached_phys = 0;
        size_t n_direct_phys = 0;
        uint64_t cache_budget_bytes = UINT64_MAX;
#ifdef __linux__
        {
            uint64_t host_ram = 0;
            uint64_t mem_avail = 0;
            {
                const long pages = sysconf(_SC_PHYS_PAGES);
                const long page_size = sysconf(_SC_PAGE_SIZE);
                if (pages > 0 && page_size > 0) {
                    host_ram = (uint64_t) pages * (uint64_t) page_size;
                }
            }
            {
                std::ifstream mi("/proc/meminfo");
                std::string key;
                uint64_t val_kb = 0;
                std::string unit;
                while (mi >> key >> val_kb >> unit) {
                    if (key == "MemAvailable:") {
                        mem_avail = val_kb * 1024ull;
                        break;
                    }
                }
            }
            if (mem_avail == 0) {
                mem_avail = host_ram * 3 / 4;
            }

            if (const char * cb_env = std::getenv("LLAMA_ROLLING_PREFILL_CACHE_MIB"); cb_env && cb_env[0] != '\0') {
                const long mib = std::strtol(cb_env, nullptr, 10);
                cache_budget_bytes = mib > 0 ? (uint64_t) mib * 1024ull * 1024ull : 0ull;
            } else if (const char * dn_env = std::getenv("LLAMA_ROLLING_PREFILL_DONTNEED"); dn_env && dn_env[0] != '\0') {
                cache_budget_bytes = (dn_env[0] == '0') ? UINT64_MAX : 0ull;
            } else if (host_ram > 0) {
                const uint64_t reserve = std::max<uint64_t>(2ull << 30, host_ram / 6);
                const uint64_t avail_budget = (mem_avail > reserve) ? (mem_avail - reserve) : 0ull;
                cache_budget_bytes = std::min(avail_budget, host_ram * 60 / 100);
            }

            int direct_mode = -1; // -1 = auto (tail layers), 0 = off, 1 = all layers
            if (const char * dm_env = std::getenv("LLAMA_ROLLING_PREFILL_DIRECT"); dm_env && dm_env[0] != '\0') {
                if (dm_env[0] == '0') {
                    direct_mode = 0;
                } else if (dm_env[0] == '1') {
                    direct_mode = 1;
                }
            }

            uint64_t cached_bytes = 0;
            bool any_evictable = false;
            bool any_want_direct = false;
            std::vector<bool> phys_seen(layers.size(), false);
            for (int32_t il : streamed_layers) {
                const int32_t pil = layers[il].phys_il;
                if (phys_seen[pil]) {
                    continue;
                }
                phys_seen[pil] = true;
                layer_ctx & pl = layers[pil];
                uint64_t lbytes = 0;
                for (const ggml_tensor * w : pl.experts) {
                    lbytes += ggml_nbytes(w);
                }
                if (direct_mode == 1 || (direct_mode != 0 && pl.pinned)) {
                    pl.keep_in_cache = false;
                } else if (cached_bytes + lbytes <= cache_budget_bytes) {
                    pl.keep_in_cache = true;
                    cached_bytes += lbytes;
                    n_cached_phys++;
                    for (const ggml_tensor * w : pl.experts) {
                        if (w->data != nullptr) {
                            const uintptr_t addr = (uintptr_t) w->data;
                            const uintptr_t aligned = addr & ~(uintptr_t) 4095;
                            const size_t len = ggml_nbytes(w) + (addr - aligned);
                            // clear MADV_RANDOM without MADV_SEQUENTIAL so Linux keeps cached prefix resident
                            madvise((void *) aligned, len, MADV_NORMAL);
                        }
                    }
                } else {
                    pl.keep_in_cache = false;
                    any_evictable = true;
                }
                if (direct_mode == 1 || (direct_mode == -1 && !pl.keep_in_cache)) {
                    any_want_direct = true;
                }
            }
            use_dontneed = any_evictable;

            if (direct_mode != 0 && any_want_direct) {
                struct vma_entry {
                    uintptr_t start = 0;
                    uintptr_t end = 0;
                    size_t file_off = 0;
                    std::string path;
                };
                std::vector<vma_entry> vmas;
                std::ifstream maps("/proc/self/maps");
                std::string line;
                while (std::getline(maps, line)) {
                    uintptr_t start = 0, end = 0;
                    size_t off = 0;
                    char perms[8] = {};
                    char dev[16] = {};
                    unsigned long inode = 0;
                    int pos = 0;
                    if (std::sscanf(line.c_str(), "%lx-%lx %7s %zx %15s %lu %n",
                            &start, &end, perms, &off, dev, &inode, &pos) >= 6 && pos > 0) {
                        while (pos < (int) line.size() && line[pos] == ' ') {
                            pos++;
                        }
                        if (pos < (int) line.size() && line[pos] == '/') {
                            vmas.push_back({ start, end, off, line.substr(pos) });
                        }
                    }
                }

                std::unordered_map<std::string, std::pair<int, size_t>> opened;
                auto open_direct = [&](const std::string & path) -> std::pair<int, size_t> {
                    auto it = opened.find(path);
                    if (it != opened.end()) {
                        return it->second;
                    }
                    int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
                    size_t fsize = 0;
                    if (fd >= 0) {
                        struct stat st = {};
                        if (::fstat(fd, &st) == 0 && st.st_size > 0) {
                            fsize = (size_t) st.st_size;
                            direct_fds.push_back(fd);
                        } else {
                            ::close(fd);
                            fd = -1;
                        }
                    }
                    opened[path] = { fd, fsize };
                    return { fd, fsize };
                };

                std::fill(phys_seen.begin(), phys_seen.end(), false);
                for (int32_t il : streamed_layers) {
                    const int32_t pil = layers[il].phys_il;
                    if (phys_seen[pil]) {
                        continue;
                    }
                    phys_seen[pil] = true;
                    layer_ctx & pl = layers[pil];
                    if (!(direct_mode == 1 || (direct_mode == -1 && !pl.keep_in_cache))) {
                        continue;
                    }
                    pl.direct_sources.resize(pl.experts.size());
                    bool all_ok = !pl.experts.empty();
                    for (size_t ip = 0; ip < pl.experts.size(); ++ip) {
                        const ggml_tensor * w = pl.experts[ip];
                        if (w->data == nullptr || w->buffer == nullptr ||
                                std::strcmp(ggml_backend_buffer_name(w->buffer), "CPU_Mapped") != 0) {
                            all_ok = false;
                            break;
                        }
                        const uintptr_t addr = (uintptr_t) w->data;
                        const size_t nbytes = ggml_nbytes(w);
                        bool found = false;
                        for (const auto & v : vmas) {
                            if (addr >= v.start && addr + nbytes <= v.end) {
                                const auto [fd, fsize] = open_direct(v.path);
                                const size_t foff = v.file_off + (size_t) (addr - v.start);
                                if (fd >= 0 && foff + nbytes <= fsize) {
                                    pl.direct_sources[ip] = { fd, foff, fsize };
                                    found = true;
                                }
                                break;
                            }
                        }
                        if (!found) {
                            all_ok = false;
                            break;
                        }
                    }
                    if (all_ok) {
                        pl.use_direct = true;
                        n_direct_phys++;
                    } else {
                        pl.direct_sources.clear();
                    }
                }
            }
        }
#else
        if (const char * dn_env = std::getenv("LLAMA_ROLLING_PREFILL_DONTNEED"); dn_env && dn_env[0] != '\0') {
            use_dontneed = (dn_env[0] != '0');
        }
#endif
        if (const char * kb_env = std::getenv("LLAMA_ROLLING_KEEP_BACKUP"); kb_env && kb_env[0] == '0') {
            keep_backup = false;
        }
        if (const char * ev_env = std::getenv("LLAMA_ROLLING_EVICT_CACHE"); ev_env && ev_env[0] != '\0') {
            evict_mode = (ev_env[0] == '0') ? 0 : 1;
        }
        if (const char * dbg_env = std::getenv("LLAMA_ROLLING_PREFILL_DEBUG"); dbg_env && dbg_env[0] == '1') {
            debug_stats = true;
        }

        if (!streamed_layers.empty()) {
            size_t ring_bytes = 0;
            size_t n_devs = 0;
            int32_t min_slots = max_ring_slots;
            int32_t max_slots = 0;
            int32_t total_pinned = 0;
            for (const device_ctx & d : devices) {
                if (d.n_ring_slots > 0) {
                    n_devs++;
                    min_slots = std::min(min_slots, d.n_ring_slots);
                    max_slots = std::max(max_slots, d.n_ring_slots);
                    total_pinned += d.n_pinned_phys;
                    ring_bytes += d.pool_size;
                }
            }
            LLAMA_LOG_INFO("%s: initialized in %s mode (%zu layers, %zu dev pool(s), %d..%d ring + %d pinned, %.2f MiB %s, readers=%d, cached=%zu, direct=%zu)\n",
                    __func__,
                    borrowed ? "borrow" : "standalone",
                    streamed_layers.size(),
                    n_devs,
                    min_slots,
                    max_slots,
                    total_pinned,
                    ring_bytes / 1024.0 / 1024.0,
                    borrowed ? "borrowed from MoE cache" : "dedicated GPU ring",
                    n_readers,
                    n_cached_phys,
                    n_direct_phys);
        }
    }

    ~impl() {
        stop_worker();
        stop_readers();
#ifdef __linux__
        for (int fd : direct_fds) {
            if (fd >= 0) {
                ::close(fd);
            }
        }
        direct_fds.clear();
#endif
    }

    bool is_available() const {
        return !streamed_layers.empty();
    }

    bool is_layer_streamed(int32_t il) const {
        return il >= 0 && il < (int32_t) layers.size() && layers[il].id >= 0 && devices[layers[il].id].n_ring_slots > 0;
    }

    void build_schedule(const std::vector<int32_t> * visit_order) {
        streamed_layers.clear();
        layer_rank.assign(layers.size(), -1);
        layer_dev_rank.assign(layers.size(), -1);
        layer_is_last_alias.assign(layers.size(), false);
        for (device_ctx & d : devices) {
            d.streamed_layers.clear();
        }
        auto add_layer = [&](int32_t il) {
            if (!is_layer_streamed(il)) {
                return;
            }
            const int32_t r = (int32_t) streamed_layers.size();
            streamed_layers.push_back(il);
            layer_rank[il] = r;
            const layer_ctx & pl = layers[layers[il].phys_il];
            if (!pl.pinned) {
                device_ctx & d = devices[layers[il].id];
                layer_dev_rank[il] = (int32_t) d.streamed_layers.size();
                d.streamed_layers.push_back(il);
            }
        };
        if (visit_order != nullptr && !visit_order->empty()) {
            for (int32_t il : *visit_order) {
                add_layer(il);
            }
        } else {
            for (int32_t il = 0; il < (int32_t) layers.size(); ++il) {
                add_layer(il);
            }
        }
        std::unordered_map<int32_t, int32_t> last_il_for_phys;
        for (int32_t il : streamed_layers) {
            last_il_for_phys[layers[il].phys_il] = il;
        }
        for (const auto & [phys_il, last_il] : last_il_for_phys) {
            (void) phys_il;
            layer_is_last_alias[last_il] = true;
        }
    }

    void ensure_copy_initialized() {
        for (device_ctx & d : devices) {
            if (d.n_ring_slots <= 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (!d.copy_initialized) {
                d.copy_backend.reset(ggml_backend_dev_init(dev, nullptr));
                if (!d.copy_backend) {
                    throw std::runtime_error("llama_rolling_prefill: failed to initialize copy backend");
                }
                ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(dev);
                if (buft_host == nullptr) {
                    buft_host = ggml_backend_cpu_buffer_type();
                }
                d.staging_stride = d.chunk_bytes + 2 * direct_align;
                d.staging_buf.reset(ggml_backend_buft_alloc_buffer(buft_host, 2 * d.staging_stride));
                if (!d.staging_buf) {
                    throw std::runtime_error("llama_rolling_prefill: failed to allocate pinned staging buffer");
                }
                uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(d.staging_buf.get());
                d.staging_ptr[0] = base;
                d.staging_ptr[1] = base + d.staging_stride;
                d.direct_io_ready = (((uintptr_t) base & (direct_align - 1)) == 0);
                for (int s = 0; s < 2; ++s) {
                    d.chunk_done[s].reset(ggml_backend_event_new(dev));
                    d.chunk_in_flight[s] = false;
                }
                d.restore_ready.reset(ggml_backend_event_new(dev));
                d.restore_done.reset(ggml_backend_event_new(dev));
                d.copy_initialized = true;
            }
            for (int32_t s = 0; s < d.n_ring_slots; ++s) {
                if (!d.slot_ready[s]) {
                    d.slot_ready[s].reset(ggml_backend_event_new(dev));
                }
                if (!d.slot_done[s]) {
                    d.slot_done[s].reset(ggml_backend_event_new(dev));
                }
            }
            for (size_t il = 0; il < layers.size(); ++il) {
                layer_ctx & pl = layers[il];
                if (pl.phys_il == (int32_t) il && pl.pinned && pl.id >= 0 && devices[pl.id].backend == d.backend && !pl.pinned_ready) {
                    pl.pinned_ready.reset(ggml_backend_event_new(dev));
                }
            }
        }
        if (n_readers > 1 && reader_threads.empty()) {
            reader_stop = false;
            for (int tid = 1; tid < n_readers; ++tid) {
                reader_threads.emplace_back(&impl::reader_loop, this, tid);
            }
        }
    }

    void stop_readers() {
        if (reader_threads.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(reader_mtx);
            reader_stop = true;
        }
        reader_cv_start.notify_all();
        for (auto & t : reader_threads) {
            if (t.joinable()) {
                t.join();
            }
        }
        reader_threads.clear();
    }

    void copy_slice_for_tid(int tid) {
        if (!reader_is_pread) {
            const size_t n = reader_bytes;
            const size_t per = (n + (size_t) n_readers - 1) / (size_t) n_readers;
            const size_t raw_beg = std::min(n, (size_t) tid * per);
            const size_t raw_end = std::min(n, raw_beg + per);
            if (raw_end > raw_beg) {
                std::memcpy(reader_dst + raw_beg, reader_src + raw_beg, raw_end - raw_beg);
            }
            return;
        }
#ifdef __linux__
        const size_t align = direct_align;
        const size_t n_blocks = reader_bytes / align;
        const size_t per = (n_blocks + (size_t) n_readers - 1) / (size_t) n_readers;
        const size_t b_beg = std::min(n_blocks, (size_t) tid * per);
        const size_t b_end = std::min(n_blocks, b_beg + per);
        if (b_end <= b_beg) {
            return;
        }
        const size_t off = b_beg * align;
        const size_t len = (b_end - b_beg) * align;
        const size_t foff = reader_file_off + off;
        const size_t expected = (foff < reader_file_size) ? std::min(len, reader_file_size - foff) : 0;
        size_t done = 0;
        while (done < expected) {
            const ssize_t ret = ::pread(reader_fd, reader_dst + off + done, len - done, (off_t) (foff + done));
            if (ret > 0) {
                done += (size_t) ret;
            } else if (ret < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
        if (done < expected) {
            reader_pread_ok.store(false, std::memory_order_relaxed);
        }
#endif
    }

    void reader_loop(int tid) {
        uint64_t seen_id = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lock(reader_mtx);
                reader_cv_start.wait(lock, [&] { return reader_stop || reader_job_id > seen_id; });
                if (reader_stop && reader_job_id == seen_id) {
                    break;
                }
                seen_id = reader_job_id;
            }
            copy_slice_for_tid(tid);
            {
                std::lock_guard<std::mutex> lock(reader_mtx);
                if (--reader_active == 0) {
                    reader_cv_done.notify_one();
                }
            }
        }
    }

    void parallel_memcpy(void * dst, const void * src, size_t nbytes) {
        if (reader_threads.empty() || nbytes < 4ull * 1024 * 1024) {
            std::memcpy(dst, src, nbytes);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(reader_mtx);
            reader_is_pread = false;
            reader_dst      = (uint8_t *) dst;
            reader_src      = (const uint8_t *) src;
            reader_bytes    = nbytes;
            reader_active   = (int) reader_threads.size();
            reader_job_id++;
        }
        reader_cv_start.notify_all();
        copy_slice_for_tid(0);
        {
            std::unique_lock<std::mutex> lock(reader_mtx);
            reader_cv_done.wait(lock, [&] { return reader_active == 0; });
        }
    }

    bool parallel_pread(int fd, void * dst, size_t aligned_off, size_t aligned_len, size_t file_size) {
#ifdef __linux__
        if (reader_threads.empty() || aligned_len < 4ull * 1024 * 1024) {
            const size_t expected = (aligned_off < file_size) ? std::min(aligned_len, file_size - aligned_off) : 0;
            size_t done = 0;
            uint8_t * out = (uint8_t *) dst;
            while (done < expected) {
                const ssize_t ret = ::pread(fd, out + done, aligned_len - done, (off_t) (aligned_off + done));
                if (ret > 0) {
                    done += (size_t) ret;
                } else if (ret < 0 && errno == EINTR) {
                    continue;
                } else {
                    break;
                }
            }
            return done >= expected;
        }
        reader_pread_ok.store(true, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(reader_mtx);
            reader_is_pread  = true;
            reader_fd        = fd;
            reader_file_off  = aligned_off;
            reader_file_size = file_size;
            reader_dst       = (uint8_t *) dst;
            reader_bytes     = aligned_len;
            reader_active    = (int) reader_threads.size();
            reader_job_id++;
        }
        reader_cv_start.notify_all();
        copy_slice_for_tid(0);
        {
            std::unique_lock<std::mutex> lock(reader_mtx);
            reader_cv_done.wait(lock, [&] { return reader_active == 0; });
        }
        return reader_pread_ok.load(std::memory_order_relaxed);
#else
        (void) fd; (void) dst; (void) aligned_off; (void) aligned_len; (void) file_size;
        return false;
#endif
    }

    void upload_via_staging(device_ctx & d, ggml_tensor * dst, size_t dst_offset, const void * src_data, size_t total_bytes, bool parallel_src = false, const direct_source * dsrc = nullptr) {
        size_t copied = 0;
        int half = 0;
        const uint8_t * src_bytes = (const uint8_t *) src_data;
        const bool can_direct = (dsrc != nullptr && dsrc->fd >= 0 && d.direct_io_ready);
        while (copied < total_bytes) {
            const size_t chunk = std::min(d.chunk_bytes, total_bytes - copied);
            if (d.chunk_in_flight[half]) {
                const int64_t ts0 = debug_stats ? ggml_time_us() : 0;
                ggml_backend_event_synchronize(d.chunk_done[half].get());
                if (debug_stats) {
                    stat_sync_us += (ggml_time_us() - ts0);
                }
            }
            const int64_t tio0 = debug_stats ? ggml_time_us() : 0;
            size_t head_pad = 0;
            bool direct_ok = false;
            if (can_direct) {
                const size_t cur_off = dsrc->file_off + copied;
                const size_t aligned_off = cur_off & ~(direct_align - 1);
                head_pad = cur_off - aligned_off;
                const size_t aligned_len = (head_pad + chunk + direct_align - 1) & ~(direct_align - 1);
                if (aligned_len <= d.staging_stride) {
                    direct_ok = parallel_pread(dsrc->fd, d.staging_ptr[half], aligned_off, aligned_len, dsrc->file_size);
                }
                if (!direct_ok) {
                    stat_direct_fallbacks++;
                }
            }
            if (!direct_ok) {
                head_pad = 0;
                if (parallel_src) {
                    parallel_memcpy(d.staging_ptr[half], src_bytes + copied, chunk);
                } else {
                    std::memcpy(d.staging_ptr[half], src_bytes + copied, chunk);
                }
            }
            const int64_t ts1 = debug_stats ? ggml_time_us() : 0;
            ggml_backend_tensor_set_async(d.copy_backend.get(), dst, d.staging_ptr[half] + head_pad, dst_offset + copied, chunk);
            ggml_backend_event_record(d.chunk_done[half].get(), d.copy_backend.get());
            if (debug_stats) {
                stat_io_us += (ts1 - tio0);
                stat_submit_us += (ggml_time_us() - ts1);
            }
            d.chunk_in_flight[half] = true;
            half ^= 1;
            copied += chunk;
        }
    }

    void download_via_staging(device_ctx & d, const ggml_tensor * src, size_t src_offset, void * dst_data, size_t total_bytes) {
        for (int h = 0; h < 2; ++h) {
            if (d.chunk_in_flight[h]) {
                ggml_backend_event_synchronize(d.chunk_done[h].get());
                d.chunk_in_flight[h] = false;
            }
        }
        uint8_t * dst_bytes = (uint8_t *) dst_data;
        struct pending { size_t off; size_t len; };
        pending inflight[2] = {};
        size_t issued = 0;
        size_t copied = 0;

        auto issue_next = [&](int h) {
            if (issued >= total_bytes) {
                return;
            }
            const size_t chunk = std::min(d.chunk_bytes, total_bytes - issued);
            ggml_backend_tensor_get_async(d.copy_backend.get(), src, d.staging_ptr[h], src_offset + issued, chunk);
            ggml_backend_event_record(d.chunk_done[h].get(), d.copy_backend.get());
            inflight[h] = { issued, chunk };
            d.chunk_in_flight[h] = true;
            issued += chunk;
        };

        issue_next(0);
        issue_next(1);
        int half = 0;
        while (copied < total_bytes) {
            if (d.chunk_in_flight[half]) {
                ggml_backend_event_synchronize(d.chunk_done[half].get());
                d.chunk_in_flight[half] = false;
                std::memcpy(dst_bytes + inflight[half].off, d.staging_ptr[half], inflight[half].len);
                copied += inflight[half].len;
                issue_next(half);
            }
            half ^= 1;
        }
    }

    void prefetch_host_pages(int32_t il) const {
#ifdef __linux__
        if (!is_layer_streamed(il)) {
            return;
        }
        const layer_ctx & l = layers[layers[il].phys_il];
        if (l.use_direct || (l.keep_in_cache && l.warmed)) {
            return;
        }
        for (const ggml_tensor * w : l.experts) {
            if (w->data != nullptr) {
                const uintptr_t addr = (uintptr_t) w->data;
                const uintptr_t aligned = addr & ~(uintptr_t) 4095;
                const size_t len = ggml_nbytes(w) + (addr - aligned);
                if (!l.keep_in_cache) {
                    madvise((void *) aligned, len, MADV_SEQUENTIAL);
                }
                madvise((void *) aligned, len, MADV_WILLNEED);
            }
        }
#else
        (void) il;
#endif
    }

    void release_host_pages(int32_t il) const {
#ifdef __linux__
        if (!use_dontneed || !is_layer_streamed(il) || !layer_is_last_alias[il]) {
            return;
        }
        const layer_ctx & l = layers[layers[il].phys_il];
        if (l.keep_in_cache || l.use_direct) {
            return;
        }
        for (const ggml_tensor * w : l.experts) {
            if (w->data != nullptr && w->buffer != nullptr &&
                    std::strcmp(ggml_backend_buffer_name(w->buffer), "CPU_Mapped") == 0) {
                const uintptr_t addr  = (uintptr_t) w->data;
                const uintptr_t start = (addr + 4095) & ~(uintptr_t) 4095;
                const uintptr_t end   = (addr + ggml_nbytes(w)) & ~(uintptr_t) 4095;
                if (end > start) {
                    madvise((void *) start, end - start, MADV_DONTNEED);
                }
            }
        }
#else
        (void) il;
#endif
    }

    void worker_loop() {
        try {
        for (device_ctx & d : devices) {
            if (d.copy_initialized && d.copy_backend) {
                ggml_backend_synchronize(d.copy_backend.get());
            }
        }

        while (true) {
            copy_task task;
            {
                std::unique_lock<std::mutex> lock(mtx);
                cv.wait(lock, [&] { return stop_worker_flag || !queue.empty(); });
                if (stop_worker_flag && queue.empty()) {
                    break;
                }
                task = queue.front();
                queue.pop_front();
            }

            const int32_t il   = task.il;
            const int32_t slot = task.slot;
            if (task.is_restore) {
                if (borrowed) {
                    for (device_ctx & d : devices) {
                        if (d.n_ring_slots <= 0 || d.pool_tensor == nullptr) {
                            continue;
                        }
                        if (d.copy_initialized && d.restore_ready) {
                            ggml_backend_event_wait(d.copy_backend.get(), d.restore_ready.get());
                        }
                        if (!d.backup_buf.empty()) {
                            upload_via_staging(d, d.pool_tensor, 0, d.backup_buf.data(), d.backup_buf.size());
                        }
                        if (d.copy_initialized && d.copy_backend) {
                            ggml_backend_synchronize(d.copy_backend.get());
                            d.chunk_in_flight[0] = false;
                            d.chunk_in_flight[1] = false;
                        }
                    }
                }
                continue;
            }
            layer_ctx & l = layers[layers[il].phys_il];
            device_ctx & d = devices[l.id];

            if (task.wait_done && slot < max_ring_slots) {
                const int64_t tw0 = debug_stats ? ggml_time_us() : 0;
                ggml_backend_event_synchronize(d.slot_done[slot].get());
                if (debug_stats) {
                    stat_wait_done_us += (ggml_time_us() - tw0);
                }
            }

            const int32_t r = layer_rank[il];
            if (r >= 0 && r + 6 < (int32_t) streamed_layers.size()) {
                prefetch_host_pages(streamed_layers[r + 6]);
            }

            const int64_t tu0 = debug_stats ? ggml_time_us() : 0;
            uint64_t layer_bytes = 0;
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                ggml_tensor * exp_dst = expert_views[w][slot];
                const direct_source * dsrc = (l.use_direct && ip < l.direct_sources.size()) ? &l.direct_sources[ip] : nullptr;
                const size_t nbytes = (size_t) l.n_expert * w->nb[2];
                layer_bytes += nbytes;
                upload_via_staging(d, exp_dst, 0, w->data, nbytes, /*parallel_src=*/true, dsrc);

                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (l.scale_rows[ip][k] > 0) {
                        ggml_tensor * scl_dst = scale_views[w][slot][k];
                        const size_t scale_bytes = (size_t) l.n_expert * (size_t) l.scale_rows[ip][k] * sizeof(float);
                        upload_via_staging(d, scl_dst, 0, l.scales[ip][k].data(), scale_bytes);
                    }
                }
            }
            if (debug_stats) {
                const int64_t dt = ggml_time_us() - tu0;
                if (l.use_direct) {
                    stat_direct_us += dt;
                    stat_direct_bytes += layer_bytes;
                } else {
                    stat_cached_us += dt;
                    stat_cached_bytes += layer_bytes;
                }
            }

            if (slot == pinned_slot_id) {
                ggml_backend_event_record(l.pinned_ready.get(), d.copy_backend.get());
                if (l.keep_in_cache && !l.use_direct) {
                    l.warmed = true;
                }
                release_host_pages(il);
                {
                    std::lock_guard<std::mutex> lock(mtx);
                    l.pinned_uploaded = true;
                    l.pinned_resident = true;
                    l.pinned_event_pending = true;
                }
                cv.notify_all();
            } else {
                ggml_backend_event_record(d.slot_ready[slot].get(), d.copy_backend.get());
                if (l.keep_in_cache && !l.use_direct) {
                    l.warmed = true;
                }
                release_host_pages(il);
                {
                    std::lock_guard<std::mutex> lock(mtx);
                    d.slot_layer[slot] = il;
                }
                cv.notify_all();
            }
        }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mtx);
            worker_exc = std::current_exception();
            worker_failed = true;
            cv.notify_all();
        }
    }

    void stop_worker() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            stop_worker_flag = true;
        }
        cv.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
    }

    void enqueue_until_next_rolling(device_ctx & d, int32_t target_slot, bool wait_done) {
        while (d.next_enqueue_idx < d.upload_order.size()) {
            const int32_t next_il = d.upload_order[d.next_enqueue_idx++];
            const layer_ctx & pl = layers[layers[next_il].phys_il];
            if (pl.pinned) {
                queue.push_back({ pinned_slot_id, next_il, false, false });
            } else {
                queue.push_back({ target_slot, next_il, wait_done, false });
                break;
            }
        }
    }

    void backup_borrowed_slots() {
        if (!borrowed) {
            return;
        }
        const bool dirty = moe_cache == nullptr || moe_cache->consume_tail_dirty();
        if (dirty) {
            for (layer_ctx & l : layers) {
                l.pinned_resident = false;
            }
        }
        if (keep_backup && backup_valid && !dirty) {
            for (const device_ctx & d : devices) {
                if (d.n_ring_slots > 0) {
                    ggml_backend_synchronize(d.backend);
                }
            }
            return;
        }
        for (device_ctx & d : devices) {
            if (d.n_ring_slots <= 0 || d.pool_tensor == nullptr) {
                continue;
            }
            ggml_backend_synchronize(d.backend);
            const bool need_backup = moe_cache == nullptr || moe_cache->has_pool_data(d.backend);
            if (!need_backup) {
                std::vector<uint8_t>().swap(d.backup_buf);
                continue;
            }
            const size_t avail_ram = rolling_mem_available();
            const size_t eff_avail = avail_ram + d.backup_buf.size();
            const bool low_ram = avail_ram > 0 &&
                (d.pool_size > eff_avail / 2 || eff_avail < d.pool_size + (size_t(2) << 30));
            const bool want_evict = moe_cache != nullptr && (
                evict_mode == 1 ||
                (evict_mode < 0 && (moe_cache->pool_occupancy(d.backend) < 0.25 || low_ram)));
            if (want_evict && moe_cache->evict_pool_tail(d.backend)) {
                std::vector<uint8_t>().swap(d.backup_buf);
                continue;
            }
            // if we have to restore backup_buf at end(), pinned layers won't survive across chunks
            for (layer_ctx & l : layers) {
                if (l.id >= 0 && devices[l.id].backend == d.backend) {
                    l.pinned_resident = false;
                }
            }
            d.backup_buf.resize(d.pool_size);
            download_via_staging(d, d.pool_tensor, 0, d.backup_buf.data(), d.pool_size);
        }
        backup_valid = true;
    }

    void begin(const std::vector<int32_t> * visit_order) {
        GGML_ASSERT(!rolling_active);
        if (!is_available()) {
            return;
        }
        if (visit_order != nullptr && !visit_order->empty()) {
            if (*visit_order != active_visit_order) {
                build_schedule(visit_order);
                active_visit_order = *visit_order;
            }
        } else if (!active_visit_order.empty()) {
            build_schedule(nullptr);
            active_visit_order.clear();
        }
        ensure_copy_initialized();
        backup_borrowed_slots();

        for (device_ctx & d : devices) {
            d.slot_layer = { -1, -1 };
            d.upload_order.clear();
            d.next_enqueue_idx = 0;
        }
        std::vector<bool> pinned_scheduled(layers.size(), false);
        for (int32_t il : streamed_layers) {
            const int32_t pil = layers[il].phys_il;
            layer_ctx & pl = layers[pil];
            device_ctx & d = devices[layers[il].id];
            if (pl.pinned) {
                if (pl.pinned_resident) {
                    pl.pinned_uploaded = true;
                    pl.pinned_event_pending = false;
                } else if (!pinned_scheduled[pil]) {
                    pl.pinned_uploaded = false;
                    pl.pinned_event_pending = false;
                    pinned_scheduled[pil] = true;
                    d.upload_order.push_back(il);
                }
            } else {
                d.upload_order.push_back(il);
            }
        }

        queue.clear();
        stop_worker_flag = false;
        worker_failed = false;
        worker_exc = nullptr;
        restore_started = false;
        active_slot = -1;
        rolling_active = true;

        for (size_t k = 0; k < 6 && k < streamed_layers.size(); ++k) {
            prefetch_host_pages(streamed_layers[k]);
        }
        for (device_ctx & d : devices) {
            if (d.n_ring_slots <= 0) {
                continue;
            }
            for (int32_t s = 0; s < d.n_ring_slots; ++s) {
                enqueue_until_next_rolling(d, s, false);
            }
        }
        stat_direct_bytes = 0;
        stat_cached_bytes = 0;
        stat_direct_fallbacks = 0;
        stat_direct_us = 0;
        stat_cached_us = 0;
        stat_wait_done_us = 0;
        stat_sync_us = 0;
        stat_io_us = 0;
        stat_submit_us = 0;
        worker = std::thread(&impl::worker_loop, this);
    }

    void wait_layer(ggml_backend_t compute_backend, int32_t il) {
        if (!is_layer_streamed(il)) {
            return;
        }
        const int32_t id = layers[il].id;
        device_ctx & d = devices[id];
        layer_ctx & pl = layers[layers[il].phys_il];
        ggml_backend_t cb = (compute_backend && ggml_backend_get_device(compute_backend) == ggml_backend_get_device(d.backend))
            ? compute_backend : d.backend;
        GGML_ASSERT(ggml_backend_get_device(cb) == ggml_backend_get_device(d.backend));

        if (pl.pinned) {
            bool need_event_wait = false;
            {
                std::unique_lock<std::mutex> lock(mtx);
                cv.wait(lock, [&] { return worker_failed || pl.pinned_uploaded; });
                if (worker_failed) {
                    std::rethrow_exception(worker_exc);
                }
                if (pl.pinned_event_pending) {
                    need_event_wait = true;
                    pl.pinned_event_pending = false;
                }
            }
            if (need_event_wait) {
                ggml_backend_event_wait(cb, pl.pinned_ready.get());
            }
            return;
        }

        const int32_t dr = layer_dev_rank[il];
        GGML_ASSERT(dr >= 0);
        const int32_t slot = dr % d.n_ring_slots;

        {
            std::unique_lock<std::mutex> lock(mtx);
            cv.wait(lock, [&] { return worker_failed || d.slot_layer[slot] == il; });
            if (worker_failed) {
                std::rethrow_exception(worker_exc);
            }
        }

        ggml_backend_event_wait(cb, d.slot_ready[slot].get());
    }

    void release_layer(ggml_backend_t compute_backend, int32_t il) {
        if (!is_layer_streamed(il)) {
            return;
        }
        if (layers[layers[il].phys_il].pinned) {
            return;
        }
        const int32_t id = layers[il].id;
        device_ctx & d = devices[id];
        const int32_t dr = layer_dev_rank[il];
        GGML_ASSERT(dr >= 0);
        const int32_t slot = dr % d.n_ring_slots;
        ggml_backend_t cb = (compute_backend && ggml_backend_get_device(compute_backend) == ggml_backend_get_device(d.backend))
            ? compute_backend : d.backend;

        GGML_ASSERT(ggml_backend_get_device(cb) == ggml_backend_get_device(d.backend));
        bool need_record = false;
        {
            std::lock_guard<std::mutex> lock(mtx);
            need_record = d.next_enqueue_idx < d.upload_order.size();
        }
        if (!need_record) {
            return;
        }
        ggml_backend_event_record(d.slot_done[slot].get(), cb);
        {
            std::lock_guard<std::mutex> lock(mtx);
            enqueue_until_next_rolling(d, slot, true);
        }
        cv.notify_all();
    }

    void start_restore(ggml_backend_t compute_backend) {
        if (!rolling_active || restore_started) {
            return;
        }
        restore_started = true;
        active_slot = -1;
        if (!borrowed) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mtx);
            queue.clear();
        }
        for (device_ctx & d : devices) {
            if (d.backend) {
                ggml_backend_t cb = (compute_backend && ggml_backend_get_device(compute_backend) == ggml_backend_get_device(d.backend))
                    ? compute_backend : d.backend;
                GGML_ASSERT(ggml_backend_get_device(cb) == ggml_backend_get_device(d.backend));
                if (d.copy_initialized && d.restore_ready) {
                    ggml_backend_event_record(d.restore_ready.get(), cb);
                } else {
                    ggml_backend_synchronize(cb);
                }
            }
        }
        {
            std::lock_guard<std::mutex> lock(mtx);
            queue.push_back({ 0, -1, false, true });
        }
        cv.notify_all();
    }

    void end(ggml_backend_t compute_backend) {
        if (!rolling_active) {
            return;
        }
        if (!restore_started) {
            start_restore(compute_backend);
        }
        active_slot = -1;
        stop_worker();
        if (debug_stats) {
            LLAMA_LOG_INFO("rolling_worker: cached=%.1fMiB/%.1fms (%.2fGB/s) direct=%.1fMiB/%.1fms (%.2fGB/s, fb=%llu) wait_done=%.1fms [sync=%.1fms io=%.1fms submit=%.1fms]\n",
                    stat_cached_bytes / 1048576.0,
                    stat_cached_us / 1000.0,
                    stat_cached_us > 0 ? (stat_cached_bytes / 1e9) / (stat_cached_us / 1e6) : 0.0,
                    stat_direct_bytes / 1048576.0,
                    stat_direct_us / 1000.0,
                    stat_direct_us > 0 ? (stat_direct_bytes / 1e9) / (stat_direct_us / 1e6) : 0.0,
                    (unsigned long long) stat_direct_fallbacks,
                    stat_wait_done_us / 1000.0,
                    stat_sync_us / 1000.0,
                    stat_io_us / 1000.0,
                    stat_submit_us / 1000.0);
        }

        if (compute_backend) {
            ggml_backend_synchronize(compute_backend);
        }
        for (const device_ctx & d : devices) {
            if (d.backend && d.backend != compute_backend) {
                ggml_backend_synchronize(d.backend);
            }
        }

        for (device_ctx & d : devices) {
            if (d.copy_initialized && d.copy_backend) {
                ggml_backend_t cb = (compute_backend && ggml_backend_get_device(compute_backend) == ggml_backend_get_device(d.backend))
                    ? compute_backend : d.backend;
                if (keep_backup && d.restore_done && cb) {
                    ggml_backend_event_record(d.restore_done.get(), d.copy_backend.get());
                    ggml_backend_event_wait(cb, d.restore_done.get());
                } else {
                    ggml_backend_synchronize(d.copy_backend.get());
                }
                d.chunk_in_flight[0] = false;
                d.chunk_in_flight[1] = false;
            }
        }
        if (!keep_backup) {
            for (device_ctx & d : devices) {
                std::vector<uint8_t>().swap(d.backup_buf);
            }
            backup_valid = false;
        }
        if (borrowed && moe_cache != nullptr) {
            moe_cache->release_tail_slots();
        }
        rolling_active = false;
        if (worker_failed) {
            std::exception_ptr exc = worker_exc;
            worker_failed = false;
            worker_exc = nullptr;
            std::rethrow_exception(exc);
        }
        restore_started = false;
    }
};

llama_rolling_prefill::llama_rolling_prefill(
        const llama_model & model,
        const std::vector<ggml_backend_t> & backends,
        const std::vector<ggml_backend_buffer_type_t> & bufts,
        llama_moe_cache * moe_cache) :
    pimpl(new impl(model, backends, bufts, moe_cache)) {
}

llama_rolling_prefill::~llama_rolling_prefill() = default;

bool llama_rolling_prefill::is_available() const {
    return pimpl->is_available();
}

bool llama_rolling_prefill::is_layer_streamed(int32_t il) const {
    return pimpl->is_layer_streamed(il);
}

int32_t llama_rolling_prefill::get_slot_for_layer(int32_t il) const {
    if (!pimpl->is_layer_streamed(il)) {
        return -1;
    }
    if (pimpl->layers[pimpl->layers[il].phys_il].pinned) {
        return impl::pinned_slot_id;
    }
    const int32_t dr = pimpl->layer_dev_rank[il];
    if (dr < 0) {
        return -1;
    }
    return dr % pimpl->devices[pimpl->layers[il].id].n_ring_slots;
}

void llama_rolling_prefill::set_active_slot(int32_t slot) {
    pimpl->active_slot = slot;
}

bool llama_rolling_prefill::is_active() const {
    return pimpl->active_slot >= 0;
}

ggml_backend_t llama_rolling_prefill::get_primary_backend() const {
    return pimpl->devices.empty() ? nullptr : pimpl->devices[0].backend;
}

ggml_tensor * llama_rolling_prefill::get_experts(const ggml_tensor * w) const {
    const int32_t slot = pimpl->active_slot;
    if (slot < 0 || slot >= impl::max_view_slots) {
        return nullptr;
    }
    const auto it = pimpl->expert_views.find(w);
    return it == pimpl->expert_views.end() ? nullptr : it->second[slot];
}

ggml_tensor * llama_rolling_prefill::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    const int32_t slot = pimpl->active_slot;
    if (slot < 0 || slot >= impl::max_view_slots) {
        return nullptr;
    }
    const auto it = pimpl->scale_views.find(w);
    return it == pimpl->scale_views.end() ? nullptr : it->second[slot][kind];
}

void llama_rolling_prefill::begin(const std::vector<int32_t> * visit_order) {
    pimpl->begin(visit_order);
}

void llama_rolling_prefill::wait_layer(ggml_backend_t compute_backend, int32_t il) {
    pimpl->wait_layer(compute_backend, il);
}

void llama_rolling_prefill::release_layer(ggml_backend_t compute_backend, int32_t il) {
    pimpl->release_layer(compute_backend, il);
}

void llama_rolling_prefill::start_restore(ggml_backend_t compute_backend) {
    pimpl->start_restore(compute_backend);
}

void llama_rolling_prefill::end(ggml_backend_t compute_backend) {
    pimpl->end(compute_backend);
}
