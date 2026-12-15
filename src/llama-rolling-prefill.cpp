#include "llama-rolling-prefill.h"

#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef __linux__
#include <sys/mman.h>
#endif

namespace {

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

static bool rolling_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool rolling_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

} // namespace

struct llama_rolling_prefill::impl {
    static constexpr int32_t n_ring_slots = 2;

    struct device_ctx {
        ggml_backend_t backend = nullptr;
        ggml_backend_buffer_type_t buft = nullptr;

        // standalone ring buffer (used only when not borrowing from moe_cache)
        ggml_context_ptr ctx_buf;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        // scalar scale copies on device (if any)
        ggml_context_ptr ctx_scalars;
        ggml_backend_buffer_ptr buf_scalars;

        // async H2D copy backend and pinned double-buffered staging
        ggml_backend_ptr copy_backend;
        ggml_backend_buffer_ptr staging_buf;
        uint8_t * staging_ptr[2] = { nullptr, nullptr };
        size_t chunk_bytes = 32ull * 1024 * 1024;
        ggml_backend_event_ptr slot_ready[n_ring_slots];
        ggml_backend_event_ptr slot_done[n_ring_slots];
        ggml_backend_event_ptr chunk_done[2];
        bool chunk_in_flight[2] = { false, false };
        bool copy_initialized = false;
    };

    struct group_ctx {
        int32_t id = -1; // device index in devices
        int32_t n_expert = 0;
        int32_t slot_base = 0; // non-zero when borrowing tail slots of moe_cache
        std::vector<ggml_tensor *> ref;
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks;
        std::vector<rolling_scales_t> scale_banks;
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        size_t n_scalar = 0;

        // host backups of borrowed tail slots (saved D2H in begin(), restored H2D in end())
        std::vector<std::vector<uint8_t>> backup_banks;
        std::vector<std::array<std::vector<uint8_t>, LLAMA_MOE_CACHE_SCALE_COUNT>> backup_scales;
    };

    struct layer_ctx {
        int32_t ig = -1;
        int32_t phys_il = -1;
        std::vector<ggml_tensor *> experts;
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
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
    bool backup_valid = false;
    bool restore_started = false;

    std::vector<device_ctx> devices;
    std::unordered_map<ggml_backend_t, int32_t> dev_idx_of_backend;
    std::vector<group_ctx> groups;
    std::vector<layer_ctx> layers;

    ggml_context_ptr ctx_views;
    std::unordered_map<const ggml_tensor *, std::array<ggml_tensor *, n_ring_slots>> expert_views;
    std::unordered_map<const ggml_tensor *, std::array<rolling_scales_t, n_ring_slots>> scale_views;

    int32_t active_slot = -1;
    bool rolling_active = false;
    std::vector<int32_t> streamed_layers;
    std::vector<int32_t> layer_rank;

    std::thread worker;
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<copy_task> queue;
    std::array<int32_t, n_ring_slots> slot_layer = { -1, -1 };
    bool stop_worker_flag = false;

    // parallel reader pool to saturate NVMe/page-cache reads into pinned staging
    int n_readers = 4;
    bool use_dontneed = false;
    std::vector<std::thread> reader_threads;
    std::mutex reader_mtx;
    std::condition_variable reader_cv_start;
    std::condition_variable reader_cv_done;
    uint64_t reader_job_id = 0;
    bool reader_stop = false;
    int reader_active = 0;
    uint8_t * reader_dst = nullptr;
    const uint8_t * reader_src = nullptr;
    size_t reader_bytes = 0;

    std::vector<bool> layer_is_last_alias;

    impl(
            const llama_model & model,
            const std::vector<ggml_backend_t> & backends,
            const std::vector<ggml_backend_buffer_type_t> & bufts,
            llama_moe_cache * cache) :
            moe_cache(cache),
            layers(model.layers.size()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                const int32_t id = (int32_t) devices.size();
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
                dev_idx_of_backend[d.backend] = id;
            }
        }
        if (devices.empty() || model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || model.hparams.n_expert == 0) {
            return;
        }

        const int32_t n_layer = model.hparams.n_layer();
        std::unordered_map<const ggml_tensor *, int32_t> first_layer_of;

        std::vector<llama_moe_cache::borrow_group> borrowed_groups;
        if (moe_cache != nullptr && moe_cache->borrow_tail_slots(n_ring_slots, borrowed_groups)) {
            borrowed = true;
            for (const auto & bg : borrowed_groups) {
                const auto it_dev = dev_idx_of_backend.find(bg.backend);
                if (it_dev == dev_idx_of_backend.end()) {
                    continue;
                }
                const int32_t ig = (int32_t) groups.size();
                group_ctx & g = groups.emplace_back();
                g.id          = it_dev->second;
                g.n_expert    = bg.n_expert;
                g.slot_base   = bg.slot_base;
                g.banks       = bg.banks;
                g.scale_banks = bg.scale_banks;
                g.scale_rows  = bg.scale_rows;
                g.layers      = bg.layers;

                for (int32_t il : g.layers) {
                    if (il < 0 || il >= n_layer) {
                        continue;
                    }
                    layer_ctx & l = layers[il];
                    l.ig = ig;
                    std::vector<rolling_scales_t> scales;
                    l.experts = rolling_layer_experts(model.layers[il], &model.w_scales, &scales);
                    const auto it_first = first_layer_of.find(l.experts[0]);
                    if (it_first != first_layer_of.end() && rolling_layer_experts(model.layers[it_first->second]) == l.experts) {
                        l.phys_il = it_first->second;
                        l.scales  = layers[l.phys_il].scales;
                    } else {
                        first_layer_of[l.experts[0]] = il;
                        l.phys_il = il;
                        l.scales.resize(l.experts.size());
                        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                            for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                                if (g.scale_banks[ip][k] != nullptr && scales[ip][k] != nullptr) {
                                    l.scales[ip][k].resize(ggml_nelements(scales[ip][k]));
                                    ggml_backend_tensor_get(scales[ip][k], l.scales[ip][k].data(), 0, ggml_nbytes(scales[ip][k]));
                                } else if (scales[ip][k] != nullptr && ggml_nelements(scales[ip][k]) == 1) {
                                    g.n_scalar++;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            // standalone mode: group host-resident MoE layers and allocate a 2-slot GPU ring per group
            for (int32_t il = 0; il < n_layer; ++il) {
                std::vector<rolling_scales_t> scales;
                auto experts = rolling_layer_experts(model.layers[il], &model.w_scales, &scales);
                if (experts.empty() || !std::all_of(experts.begin(), experts.end(), rolling_is_host_weight)) {
                    continue;
                }
                std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
                size_t n_scalar = 0;
                for (size_t ip = 0; ip < experts.size(); ++ip) {
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        const ggml_tensor * s = scales[ip][k];
                        if (s != nullptr) {
                            if (ggml_nelements(s) > 1) {
                                scale_rows[ip][k] = ggml_nelements(s) / experts[ip]->ne[2];
                            } else {
                                n_scalar++;
                            }
                        }
                    }
                }
                const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device_ctx & d) {
                    return ggml_backend_get_device(d.backend) == model.dev_layer(il);
                });
                if (it_dev == devices.end()) {
                    continue;
                }
                const int32_t id = (int32_t) (it_dev - devices.begin());
                auto it = std::find_if(groups.begin(), groups.end(), [&](const group_ctx & g) {
                    return g.id == id && rolling_same_layout(g.ref, experts) && g.scale_rows == scale_rows;
                });
                if (it == groups.end()) {
                    groups.emplace_back();
                    it = groups.end() - 1;
                    it->id         = id;
                    it->n_expert   = (int32_t) experts[0]->ne[2];
                    it->slot_base  = 0;
                    it->ref        = experts;
                    it->scale_rows = scale_rows;
                }
                const int32_t ig = (int32_t) (it - groups.begin());
                it->layers.push_back(il);

                layer_ctx & l = layers[il];
                l.ig      = ig;
                l.experts = experts;
                const auto it_first = first_layer_of.find(experts[0]);
                if (it_first != first_layer_of.end() && rolling_layer_experts(model.layers[it_first->second]) == experts) {
                    l.phys_il = it_first->second;
                    l.scales  = layers[l.phys_il].scales;
                } else {
                    first_layer_of[experts[0]] = il;
                    l.phys_il = il;
                    it->n_scalar += n_scalar;
                    l.scales.resize(experts.size());
                    for (size_t ip = 0; ip < experts.size(); ++ip) {
                        for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                            if (scale_rows[ip][k] > 0 && scales[ip][k] != nullptr) {
                                l.scales[ip][k].resize(ggml_nelements(scales[ip][k]));
                                ggml_backend_tensor_get(scales[ip][k], l.scales[ip][k].data(), 0, ggml_nbytes(scales[ip][k]));
                            }
                        }
                    }
                }
            }

            if (groups.empty()) {
                return;
            }

            std::vector<size_t> n_bank_tensors(devices.size(), 0);
            for (const group_ctx & g : groups) {
                size_t n_s = 0;
                for (const auto & rows : g.scale_rows) {
                    n_s += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
                }
                n_bank_tensors[g.id] += g.ref.size() + n_s;
            }
            for (size_t id = 0; id < devices.size(); ++id) {
                if (n_bank_tensors[id] == 0) {
                    continue;
                }
                ggml_init_params p = { n_bank_tensors[id] * ggml_tensor_overhead(), nullptr, true };
                devices[id].ctx_buf.reset(ggml_init(p));
                GGML_ASSERT(devices[id].ctx_buf != nullptr);
            }
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                group_ctx & g = groups[ig];
                ggml_context * ctx = devices[g.id].ctx_buf.get();
                const int32_t total_slots = n_ring_slots * g.n_expert + 1; // +1 for CUDA MMQ padding
                for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                    const ggml_tensor * t = g.ref[ip];
                    ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], total_slots);
                    GGML_ASSERT(bank->nb[2] == t->nb[2]);
                    ggml_format_name(bank, "rolling.%zu.%s", ig, t->name);
                    g.banks.push_back(bank);

                    rolling_scales_t s_banks = {};
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (g.scale_rows[ip][k] > 0) {
                            s_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], total_slots);
                            ggml_format_name(s_banks[k], "rolling.%zu.%s.k%d", ig, t->name, k);
                        }
                    }
                    g.scale_banks.push_back(s_banks);
                }
            }
            for (device_ctx & d : devices) {
                if (!d.ctx_buf) {
                    continue;
                }
                d.buf = llama_memory_bufs::alloc_buf(d.ctx_buf.get(), d.buft, false, "Rolling prefill");
                ggml_backend_buffer_clear(d.buf.get(), 0);
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }

        if (groups.empty()) {
            return;
        }

        // Build per-slot views and optional scalar scales on device
        size_t n_views = 0;
        std::vector<size_t> n_scalars_dev(devices.size(), 0);
        for (size_t il = 0; il < layers.size(); ++il) {
            const layer_ctx & l = layers[il];
            if (l.ig < 0 || l.phys_il != (int32_t) il) {
                continue;
            }
            const group_ctx & g = groups[l.ig];
            n_views += n_ring_slots * l.experts.size();
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_banks[ip][k] != nullptr) {
                        n_views += n_ring_slots;
                    } else {
                        ggml_tensor * s = k == LLAMA_MOE_CACHE_SCALE_WEIGHT
                            ? model.w_scales.get(l.experts[ip])
                            : model.w_scales.get_input(l.experts[ip]);
                        if (s != nullptr && ggml_nelements(s) == 1) {
                            n_scalars_dev[g.id]++;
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

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_copies;
        for (size_t il = 0; il < layers.size(); ++il) {
            const layer_ctx & l = layers[il];
            if (l.ig < 0 || l.phys_il != (int32_t) il) {
                continue;
            }
            const group_ctx & g = groups[l.ig];
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                ggml_tensor * w    = l.experts[ip];
                ggml_tensor * bank = g.banks[ip];
                std::array<ggml_tensor *, n_ring_slots> exp_v = {};
                std::array<rolling_scales_t, n_ring_slots> scl_v = {};

                rolling_scales_t scalar_dev = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_banks[ip][k] == nullptr) {
                        ggml_tensor * s = k == LLAMA_MOE_CACHE_SCALE_WEIGHT
                            ? model.w_scales.get(w)
                            : model.w_scales.get_input(w);
                        if (s != nullptr && ggml_nelements(s) == 1) {
                            scalar_dev[k] = ggml_new_tensor_1d(devices[g.id].ctx_scalars.get(), GGML_TYPE_F32, 1);
                            ggml_format_name(scalar_dev[k], "rolling.scalar.%s.k%d", w->name, k);
                            scalar_copies.emplace_back(scalar_dev[k], s);
                        }
                    }
                }

                for (int32_t slot = 0; slot < n_ring_slots; ++slot) {
                    const int32_t s_off = g.slot_base + slot * g.n_expert;
                    exp_v[slot] = ggml_view_3d(ctx_views.get(), bank,
                            bank->ne[0], bank->ne[1], g.n_expert,
                            bank->nb[1], bank->nb[2], (size_t) s_off * bank->nb[2]);
                    ggml_format_name(exp_v[slot], "rolling.%s.s%d", w->name, slot);

                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank != nullptr) {
                            const int64_t rows = g.scale_rows[ip][k];
                            const size_t scale_off = (size_t) s_off * rows * sizeof(float);
                            scl_v[slot][k] = rows == 1
                                ? ggml_view_1d(ctx_views.get(), scale_bank, g.n_expert, scale_off)
                                : ggml_view_2d(ctx_views.get(), scale_bank, rows, g.n_expert, scale_bank->nb[1], scale_off);
                            ggml_format_name(scl_v[slot][k], "rolling.%s.s%d.k%d", w->name, slot, k);
                        } else {
                            scl_v[slot][k] = scalar_dev[k];
                        }
                    }
                }
                expert_views[w] = exp_v;
                scale_views[w]  = scl_v;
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

        for (int32_t il = 0; il < n_layer; ++il) {
            if (is_layer_streamed(il)) {
                streamed_layers.push_back(il);
            }
        }
        layer_rank.assign(layers.size(), -1);
        for (size_t r = 0; r < streamed_layers.size(); ++r) {
            layer_rank[streamed_layers[r]] = (int32_t) r;
        }
        layer_is_last_alias.assign(layers.size(), false);
        std::unordered_map<int32_t, int32_t> last_il_for_phys;
        for (int32_t il : streamed_layers) {
            last_il_for_phys[layers[il].phys_il] = il;
        }
        for (const auto & [phys_il, last_il] : last_il_for_phys) {
            (void) phys_il;
            layer_is_last_alias[last_il] = true;
        }

        if (const char * r_env = std::getenv("LLAMA_ROLLING_PREFILL_READERS"); r_env && r_env[0] != '\0') {
            const long v = std::strtol(r_env, nullptr, 10);
            n_readers = (int) std::clamp<long>(v, 1, 8);
        }
        if (const char * dn_env = std::getenv("LLAMA_ROLLING_PREFILL_DONTNEED"); dn_env && dn_env[0] != '\0') {
            use_dontneed = (dn_env[0] != '0');
        }
        if (const char * kb_env = std::getenv("LLAMA_ROLLING_KEEP_BACKUP"); kb_env && kb_env[0] == '0') {
            keep_backup = false;
        }

        if (!streamed_layers.empty()) {
            size_t ring_bytes = 0;
            for (const group_ctx & g : groups) {
                for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                    ring_bytes += (size_t) n_ring_slots * g.n_expert * g.banks[ip]->nb[2];
                }
            }
            LLAMA_LOG_INFO("%s: initialized in %s mode (%zu layers, %.2f MiB %s)\n",
                    __func__,
                    borrowed ? "borrow" : "standalone",
                    streamed_layers.size(),
                    ring_bytes / 1024.0 / 1024.0,
                    borrowed ? "borrowed from MoE cache" : "dedicated GPU ring");
        }
    }

    ~impl() {
        stop_worker();
        stop_readers();
    }

    bool is_available() const {
        return !streamed_layers.empty();
    }

    bool is_layer_streamed(int32_t il) const {
        return il >= 0 && il < (int32_t) layers.size() && layers[il].ig >= 0;
    }

    void ensure_copy_initialized() {
        for (const group_ctx & g : groups) {
            device_ctx & d = devices[g.id];
            if (d.copy_initialized) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            d.copy_backend.reset(ggml_backend_dev_init(dev, nullptr));
            if (!d.copy_backend) {
                throw std::runtime_error("llama_rolling_prefill: failed to initialize copy backend");
            }
            ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(dev);
            if (buft_host == nullptr) {
                buft_host = ggml_backend_cpu_buffer_type();
            }
            d.staging_buf.reset(ggml_backend_buft_alloc_buffer(buft_host, 2 * d.chunk_bytes));
            if (!d.staging_buf) {
                throw std::runtime_error("llama_rolling_prefill: failed to allocate pinned staging buffer");
            }
            uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(d.staging_buf.get());
            d.staging_ptr[0] = base;
            d.staging_ptr[1] = base + d.chunk_bytes;
            for (int s = 0; s < n_ring_slots; ++s) {
                d.slot_ready[s].reset(ggml_backend_event_new(dev));
                d.slot_done[s].reset(ggml_backend_event_new(dev));
                d.chunk_done[s].reset(ggml_backend_event_new(dev));
                d.chunk_in_flight[s] = false;
            }
            d.copy_initialized = true;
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
        const size_t n = reader_bytes;
        const size_t per = (n + (size_t) n_readers - 1) / (size_t) n_readers;
        const size_t raw_beg = std::min(n, (size_t) tid * per);
        const size_t raw_end = std::min(n, raw_beg + per);
        if (raw_end > raw_beg) {
            std::memcpy(reader_dst + raw_beg, reader_src + raw_beg, raw_end - raw_beg);
        }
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
            reader_dst    = (uint8_t *) dst;
            reader_src    = (const uint8_t *) src;
            reader_bytes  = nbytes;
            reader_active = (int) reader_threads.size();
            reader_job_id++;
        }
        reader_cv_start.notify_all();
        copy_slice_for_tid(0);
        {
            std::unique_lock<std::mutex> lock(reader_mtx);
            reader_cv_done.wait(lock, [&] { return reader_active == 0; });
        }
    }

    void upload_via_staging(device_ctx & d, ggml_tensor * dst, size_t dst_offset, const void * src_data, size_t total_bytes, bool parallel_src = false) {
        size_t copied = 0;
        int half = 0;
        const uint8_t * src_bytes = (const uint8_t *) src_data;
        while (copied < total_bytes) {
            const size_t chunk = std::min(d.chunk_bytes, total_bytes - copied);
            if (d.chunk_in_flight[half]) {
                ggml_backend_event_synchronize(d.chunk_done[half].get());
            }
            if (parallel_src) {
                parallel_memcpy(d.staging_ptr[half], src_bytes + copied, chunk);
            } else {
                std::memcpy(d.staging_ptr[half], src_bytes + copied, chunk);
            }
            ggml_backend_tensor_set_async(d.copy_backend.get(), dst, d.staging_ptr[half], dst_offset + copied, chunk);
            ggml_backend_event_record(d.chunk_done[half].get(), d.copy_backend.get());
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
        for (const ggml_tensor * w : l.experts) {
            if (w->data != nullptr) {
                const uintptr_t addr = (uintptr_t) w->data;
                const uintptr_t aligned = addr & ~(uintptr_t) 4095;
                madvise((void *) aligned, ggml_nbytes(w) + (addr - aligned), MADV_WILLNEED);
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
                    for (group_ctx & g : groups) {
                        device_ctx & d = devices[g.id];
                        if (d.copy_initialized && d.slot_done[0]) {
                            ggml_backend_event_wait(d.copy_backend.get(), d.slot_done[0].get());
                        }
                        for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                            const size_t expert_size = g.banks[ip]->nb[2];
                            if (!g.backup_banks[ip].empty()) {
                                upload_via_staging(d, g.banks[ip], (size_t) g.slot_base * expert_size,
                                        g.backup_banks[ip].data(), g.backup_banks[ip].size());
                            }
                            for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                                if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                                    if (!g.backup_scales[ip][k].empty()) {
                                        const int64_t rows = g.scale_rows[ip][k];
                                        upload_via_staging(d, scale_bank, (size_t) g.slot_base * rows * sizeof(float),
                                                g.backup_scales[ip][k].data(), g.backup_scales[ip][k].size());
                                    }
                                }
                            }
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
            const layer_ctx & l = layers[layers[il].phys_il];
            const group_ctx & g = groups[l.ig];
            device_ctx & d = devices[g.id];

            if (task.wait_done) {
                ggml_backend_event_synchronize(d.slot_done[slot].get());
            }

            const int32_t r = layer_rank[il];
            if (r >= 0 && r + 3 < (int32_t) streamed_layers.size()) {
                prefetch_host_pages(streamed_layers[r + 3]);
            }

            const int32_t slot_off = g.slot_base + slot * g.n_expert;
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                const size_t expert_size = w->nb[2];
                upload_via_staging(d, g.banks[ip], (size_t) slot_off * expert_size,
                        w->data, (size_t) g.n_expert * expert_size, /*parallel_src=*/true);

                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_bytes = (size_t) g.n_expert * rows * sizeof(float);
                        upload_via_staging(d, scale_bank, (size_t) slot_off * rows * sizeof(float),
                                l.scales[ip][k].data(), scale_bytes);
                    }
                }
            }

            ggml_backend_event_record(d.slot_ready[slot].get(), d.copy_backend.get());
            release_host_pages(il);

            {
                std::lock_guard<std::mutex> lock(mtx);
                slot_layer[slot] = il;
            }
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

    void backup_borrowed_slots() {
        if (!borrowed) {
            return;
        }
        const int32_t base0 = groups.empty() ? -1 : groups[0].slot_base;
        const bool dirty = moe_cache == nullptr || moe_cache->consume_tail_dirty(base0);
        if (keep_backup && backup_valid && !dirty) {
            for (const group_ctx & g : groups) {
                ggml_backend_synchronize(devices[g.id].backend);
            }
            return;
        }
        for (group_ctx & g : groups) {
            device_ctx & d = devices[g.id];
            ggml_backend_synchronize(d.backend);
            const int32_t n_tail = n_ring_slots * g.n_expert;
            g.backup_banks.resize(g.banks.size());
            g.backup_scales.resize(g.banks.size());
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                const size_t expert_size = g.banks[ip]->nb[2];
                const size_t bank_bytes  = (size_t) n_tail * expert_size;
                g.backup_banks[ip].resize(bank_bytes);
                download_via_staging(d, g.banks[ip], (size_t) g.slot_base * expert_size,
                        g.backup_banks[ip].data(), bank_bytes);
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_bytes = (size_t) n_tail * rows * sizeof(float);
                        g.backup_scales[ip][k].resize(scale_bytes);
                        download_via_staging(d, scale_bank, (size_t) g.slot_base * rows * sizeof(float),
                                g.backup_scales[ip][k].data(), scale_bytes);
                    }
                }
            }
        }
        backup_valid = true;
    }

    void begin() {
        GGML_ASSERT(!rolling_active);
        if (!is_available()) {
            return;
        }
        ensure_copy_initialized();
        backup_borrowed_slots();

        slot_layer = { -1, -1 };
        queue.clear();
        stop_worker_flag = false;
        restore_started = false;
        active_slot = -1;
        rolling_active = true;

        for (size_t k = 0; k < 3 && k < streamed_layers.size(); ++k) {
            prefetch_host_pages(streamed_layers[k]);
        }
        for (int32_t r = 0; r < n_ring_slots && r < (int32_t) streamed_layers.size(); ++r) {
            queue.push_back({ r & 1, streamed_layers[r], false });
        }
        worker = std::thread(&impl::worker_loop, this);
    }

    void wait_layer(ggml_backend_t compute_backend, int32_t il) {
        if (!is_layer_streamed(il)) {
            return;
        }
        const int32_t r = layer_rank[il];
        GGML_ASSERT(r >= 0);
        const int32_t slot = r & 1;

        {
            std::unique_lock<std::mutex> lock(mtx);
            cv.wait(lock, [&] { return slot_layer[slot] == il; });
        }

        const int32_t id = groups[layers[il].ig].id;
        ggml_backend_t cb = compute_backend ? compute_backend : devices[id].backend;
        ggml_backend_event_wait(cb, devices[id].slot_ready[slot].get());
    }

    void release_layer(ggml_backend_t compute_backend, int32_t il) {
        if (!is_layer_streamed(il)) {
            return;
        }
        const int32_t r = layer_rank[il];
        GGML_ASSERT(r >= 0);
        if (r + n_ring_slots >= (int32_t) streamed_layers.size()) {
            return;
        }
        const int32_t slot    = r & 1;
        const int32_t next_il = streamed_layers[r + n_ring_slots];
        const int32_t id      = groups[layers[il].ig].id;
        ggml_backend_t cb     = compute_backend ? compute_backend : devices[id].backend;

        ggml_backend_event_record(devices[id].slot_done[slot].get(), cb);
        {
            std::lock_guard<std::mutex> lock(mtx);
            queue.push_back({ slot, next_il, true });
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
        for (device_ctx & d : devices) {
            if (d.copy_initialized && d.slot_done[0]) {
                ggml_backend_t cb = compute_backend ? compute_backend : d.backend;
                ggml_backend_event_record(d.slot_done[0].get(), cb);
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
                ggml_backend_synchronize(d.copy_backend.get());
                d.chunk_in_flight[0] = false;
                d.chunk_in_flight[1] = false;
            }
        }
        if (!keep_backup) {
            for (group_ctx & g : groups) {
                std::vector<std::vector<uint8_t>>().swap(g.backup_banks);
                std::vector<std::array<std::vector<uint8_t>, LLAMA_MOE_CACHE_SCALE_COUNT>>().swap(g.backup_scales);
            }
            backup_valid = false;
        }
        rolling_active = false;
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
    const int32_t r = pimpl->layer_rank[il];
    return r >= 0 ? (r & 1) : -1;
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
    if (slot < 0 || slot >= impl::n_ring_slots) {
        return nullptr;
    }
    const auto it = pimpl->expert_views.find(w);
    return it == pimpl->expert_views.end() ? nullptr : it->second[slot];
}

ggml_tensor * llama_rolling_prefill::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    const int32_t slot = pimpl->active_slot;
    if (slot < 0 || slot >= impl::n_ring_slots) {
        return nullptr;
    }
    const auto it = pimpl->scale_views.find(w);
    return it == pimpl->scale_views.end() ? nullptr : it->second[slot][kind];
}

void llama_rolling_prefill::begin() {
    pimpl->begin();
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
