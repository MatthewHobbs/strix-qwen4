#include "model/prefix_cache.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strix {

namespace {

static double pc_now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static inline size_t pc_align16(size_t n) { return (n + 15ULL) & ~15ULL; }

// ============================================================================
// Single-Launch Coalesced uint4 GPU Transfer Kernels (Strix Halo Unified RAM!)
// ============================================================================

// Copies ALL 30 GDN states + 30 Conv1D states + Layer-1 PLE Conv + h_last (~63.2 MB)
// in ONE GPU kernel launch at ~120 GB/s unified LPDDR5X bandwidth (~0.5 ms!).
template <bool SAVE_TO_HOST>
__global__ void transfer_recurrent_state_kernel(
    const GdnLayerPtrs* __restrict__ gdn_layers,
    int32_t n_gdn,
    float* __restrict__ ple_conv,
    float* __restrict__ h_last,
    uint8_t* __restrict__ flat_buf,
    int32_t ple_floats, // hc_dim * 9 = 73,728
    int32_t h_floats)   // hc_dim     =  8,192
{
    constexpr int32_t GDN_F  = 524288;
    constexpr int32_t CONV_F = 24576;
    constexpr int32_t GDN_U4  = GDN_F / 4;   // 131,072
    constexpr int32_t CONV_U4 = CONV_F / 4;  //   6,144
    constexpr int32_t LAYER_U4 = GDN_U4 + CONV_U4; // 137,216

    const int32_t bid = (int32_t)blockIdx.x;
    const int32_t tid = (int32_t)threadIdx.x;
    const int32_t bdm = (int32_t)blockDim.x;

    if (bid < n_gdn) {
        uint4* g_gdn  = reinterpret_cast<uint4*>(gdn_layers[bid].gdn_state_comm);
        uint4* g_conv = reinterpret_cast<uint4*>(gdn_layers[bid].conv_state_comm);
        uint4* f_base = reinterpret_cast<uint4*>(flat_buf) + (size_t)bid * LAYER_U4;
        uint4* f_gdn  = f_base;
        uint4* f_conv = f_base + GDN_U4;

        for (int32_t i = tid; i < GDN_U4; i += bdm) {
            if constexpr (SAVE_TO_HOST) f_gdn[i] = g_gdn[i];
            else                        g_gdn[i] = f_gdn[i];
        }
        for (int32_t i = tid; i < CONV_U4; i += bdm) {
            if constexpr (SAVE_TO_HOST) f_conv[i] = g_conv[i];
            else                        g_conv[i] = f_conv[i];
        }
    } else if (bid == n_gdn) {
        uint4* f_tail = reinterpret_cast<uint4*>(flat_buf) + (size_t)n_gdn * LAYER_U4;
        int32_t ple_u4 = ple_floats / 4;
        int32_t h_u4   = h_floats / 4;
        uint4* g_ple = reinterpret_cast<uint4*>(ple_conv);
        uint4* g_h   = reinterpret_cast<uint4*>(h_last);
        for (int32_t i = tid; i < ple_u4; i += bdm) {
            if constexpr (SAVE_TO_HOST) f_tail[i] = g_ple[i];
            else                        g_ple[i]  = f_tail[i];
        }
        uint4* f_h = f_tail + ple_u4;
        for (int32_t i = tid; i < h_u4; i += bdm) {
            if constexpr (SAVE_TO_HOST) f_h[i] = g_h[i];
            else                        g_h[i] = f_h[i];
        }
    }
}

// Copies N arbitrary 256-token KV blocks across ALL 11 QSA layers in ONE launch!
// Grid: (n_qsa, n_blocks), Block: 256 threads (128-bit coalesced uint4 loads/stores).
template <bool SAVE_TO_HOST>
__global__ void transfer_kv_blocks_kernel(
    const QsaLayerPtrs* __restrict__ qsa_layers,
    uint8_t* const*     __restrict__ blk_dev_ptrs,
    const int32_t*      __restrict__ blk_indices,
    int32_t n_qsa, int32_t n_blocks,
    int32_t kv_dim, int32_t idx_dim, int32_t idx_compress)
{
    const int32_t l  = (int32_t)blockIdx.x;
    const int32_t bi = (int32_t)blockIdx.y;
    if (l >= n_qsa || bi >= n_blocks) return;

    constexpr int32_t BT = HybridPrefixCache::KV_BLOCK_TOKENS; // 256
    const int32_t blk_id   = blk_indices[bi];
    const int32_t tok_off  = blk_id * BT;
    const int32_t pool_cnt = BT / idx_compress;     // 64
    const int32_t pool_off = blk_id * pool_cnt;

    const size_t k_u4    = ((size_t)BT * kv_dim * 2) / 16;
    const size_t iraw_u4 = ((size_t)BT * idx_dim * 2) / 16;
    const size_t ipol_u4 = ((size_t)pool_cnt * idx_dim * 2) / 16;
    const size_t layer_u4 = k_u4 * 2 + iraw_u4 + ipol_u4;

    uint4* f_base = reinterpret_cast<uint4*>(blk_dev_ptrs[bi]) + (size_t)l * layer_u4;
    uint4* f_k    = f_base;
    uint4* f_v    = f_k + k_u4;
    uint4* f_iraw = f_v + k_u4;
    uint4* f_ipol = f_iraw + iraw_u4;

    uint4* g_k    = reinterpret_cast<uint4*>(qsa_layers[l].k_cache    + (size_t)tok_off * kv_dim);
    uint4* g_v    = reinterpret_cast<uint4*>(qsa_layers[l].v_cache    + (size_t)tok_off * kv_dim);
    uint4* g_iraw = reinterpret_cast<uint4*>(qsa_layers[l].idx_k_raw  + (size_t)tok_off * idx_dim);
    uint4* g_ipol = reinterpret_cast<uint4*>(qsa_layers[l].idx_k_pool + (size_t)pool_off * idx_dim);

    const int32_t tid = (int32_t)threadIdx.x;
    const int32_t bdm = (int32_t)blockDim.x;

    for (size_t i = tid; i < k_u4; i += bdm) {
        if constexpr (SAVE_TO_HOST) { f_k[i] = g_k[i]; f_v[i] = g_v[i]; }
        else                        { g_k[i] = f_k[i]; g_v[i] = f_v[i]; }
    }
    for (size_t i = tid; i < iraw_u4; i += bdm) {
        if constexpr (SAVE_TO_HOST) f_iraw[i] = g_iraw[i];
        else                        g_iraw[i] = f_iraw[i];
    }
    for (size_t i = tid; i < ipol_u4; i += bdm) {
        if constexpr (SAVE_TO_HOST) f_ipol[i] = g_ipol[i];
        else                        g_ipol[i] = f_ipol[i];
    }
}

// Copies a partial KV tail [tok_start .. tok_start + tail_len - 1] across ALL 11 QSA layers!
template <bool SAVE_TO_HOST>
__global__ void transfer_kv_tail_kernel(
    const QsaLayerPtrs* __restrict__ qsa_layers,
    uint8_t* __restrict__ tail_dev_ptr,
    int32_t n_qsa, int32_t tok_start, int32_t tail_len,
    int32_t kv_dim, int32_t idx_dim, int32_t idx_compress)
{
    const int32_t l = (int32_t)blockIdx.x;
    if (l >= n_qsa || tail_len <= 0) return;

    const int32_t pool_start = tok_start / idx_compress;
    const int32_t pool_cnt   = tail_len / idx_compress;

    const size_t k_u4     = ((size_t)tail_len * kv_dim * 2) / 16;
    const size_t iraw_u4  = ((size_t)tail_len * idx_dim * 2) / 16;
    const size_t ipol_u4  = ((size_t)pool_cnt * idx_dim * 2) / 16;
    const size_t layer_u4 = k_u4 * 2 + iraw_u4 + ipol_u4;

    uint4* f_base = reinterpret_cast<uint4*>(tail_dev_ptr) + (size_t)l * layer_u4;
    uint4* f_k    = f_base;
    uint4* f_v    = f_k + k_u4;
    uint4* f_iraw = f_v + k_u4;
    uint4* f_ipol = f_iraw + iraw_u4;

    uint4* g_k    = reinterpret_cast<uint4*>(qsa_layers[l].k_cache    + (size_t)tok_start * kv_dim);
    uint4* g_v    = reinterpret_cast<uint4*>(qsa_layers[l].v_cache    + (size_t)tok_start * kv_dim);
    uint4* g_iraw = reinterpret_cast<uint4*>(qsa_layers[l].idx_k_raw  + (size_t)tok_start * idx_dim);
    uint4* g_ipol = reinterpret_cast<uint4*>(qsa_layers[l].idx_k_pool + (size_t)pool_start * idx_dim);

    const int32_t tid = (int32_t)threadIdx.x;
    const int32_t bdm = (int32_t)blockDim.x;

    for (size_t i = tid; i < k_u4; i += bdm) {
        if constexpr (SAVE_TO_HOST) { f_k[i] = g_k[i]; f_v[i] = g_v[i]; }
        else                        { g_k[i] = f_k[i]; g_v[i] = f_v[i]; }
    }
    for (size_t i = tid; i < iraw_u4; i += bdm) {
        if constexpr (SAVE_TO_HOST) f_iraw[i] = g_iraw[i];
        else                        g_iraw[i] = f_iraw[i];
    }
    for (size_t i = tid; i < ipol_u4; i += bdm) {
        if constexpr (SAVE_TO_HOST) f_ipol[i] = g_ipol[i];
        else                        g_ipol[i] = f_ipol[i];
    }
}

} // namespace

// ============================================================================
// PinnedBuf (Zero-Copy Unified Host Memory on Strix Halo!)
// ============================================================================
bool HybridPrefixCache::PinnedBuf::alloc(size_t n_bytes) {
    free_buf();
    if (n_bytes == 0) return true;
    bytes = pc_align16(n_bytes);
    hipError_t err = hipHostMalloc(&host_ptr, bytes, hipHostMallocMapped);
    if (err == hipSuccess) {
        err = hipHostGetDevicePointer(&dev_ptr, host_ptr, 0);
        if (err == hipSuccess) {
            pinned = true;
            return true;
        }
        (void)hipHostFree(host_ptr);
        host_ptr = nullptr;
        dev_ptr = nullptr;
    }
    bytes = 0;
    return false;
}

void HybridPrefixCache::PinnedBuf::free_buf() {
    if (host_ptr) {
        if (pinned) (void)hipHostFree(host_ptr);
        else std::free(host_ptr);
        host_ptr = nullptr;
        dev_ptr  = nullptr;
    }
    bytes  = 0;
    pinned = false;
}

// ============================================================================
// HybridPrefixCache Core Implementation
// ============================================================================
HybridPrefixCache::~HybridPrefixCache() {
    clear();
}

void HybridPrefixCache::init(
    size_t budget_bytes,
    const std::vector<QsaLayerPtrs>& qsa_layers,
    const std::vector<GdnLayerPtrs>& gdn_layers,
    float* ple_conv_comm,
    float* h_last_committed,
    int32_t kv_dim,
    int32_t idx_dim,
    int32_t idx_compress,
    int32_t hc_dim)
{
    clear();
    budget_bytes_     = budget_bytes;
    qsa_layers_       = qsa_layers;
    gdn_layers_       = gdn_layers;
    ple_conv_comm_    = ple_conv_comm;
    h_last_committed_ = h_last_committed;
    kv_dim_           = kv_dim;
    idx_dim_          = idx_dim;
    idx_compress_     = idx_compress;
    hc_dim_           = hc_dim;

    if (!enabled()) return;

    zc_qsa_ptrs_.alloc(std::max((size_t)1, qsa_layers_.size()) * sizeof(QsaLayerPtrs));
    std::memcpy(zc_qsa_ptrs_.host_ptr, qsa_layers_.data(), qsa_layers_.size() * sizeof(QsaLayerPtrs));
    zc_gdn_ptrs_.alloc(std::max((size_t)1, gdn_layers_.size()) * sizeof(GdnLayerPtrs));
    zc_blk_ptrs_.alloc((size_t)max_blk_op_ * sizeof(uint8_t*));
    zc_blk_ids_.alloc((size_t)max_blk_op_ * sizeof(int32_t));
}

void HybridPrefixCache::clear() {
    checkpoints_.clear();
    cp_by_hash_.clear();
    kv_blocks_.clear();
    free_rec_bufs_.clear();
    free_kv_blks_.clear();
    free_tail_bufs_.clear();
    used_bytes_   = 0;
    pooled_bytes_ = 0;
}

void HybridPrefixCache::index_checkpoint(Checkpoint* cp) {
    cp_by_hash_[cp->hash.h1].push_back(cp);
}

void HybridPrefixCache::unindex_checkpoint(Checkpoint* cp) {
    auto it = cp_by_hash_.find(cp->hash.h1);
    if (it == cp_by_hash_.end()) return;
    auto& vec = it->second;
    for (size_t i = 0; i < vec.size(); ++i) {
        if (vec[i] == cp) {
            vec[i] = vec.back();
            vec.pop_back();
            break;
        }
    }
    if (vec.empty()) cp_by_hash_.erase(it);
}

bool HybridPrefixCache::acquire_rec_buf(PinnedBuf& dst, size_t n_bytes) {
    const size_t req = pc_align16(n_bytes);
    if (!free_rec_bufs_.empty() && free_rec_bufs_.back().bytes == req) {
        dst = std::move(free_rec_bufs_.back());
        free_rec_bufs_.pop_back();
        pooled_bytes_ -= dst.bytes;
        return true;
    }
    return dst.alloc(n_bytes);
}

bool HybridPrefixCache::acquire_kv_blk_buf(PinnedBuf& dst, size_t n_bytes) {
    const size_t req = pc_align16(n_bytes);
    if (!free_kv_blks_.empty() && free_kv_blks_.back().bytes == req) {
        dst = std::move(free_kv_blks_.back());
        free_kv_blks_.pop_back();
        pooled_bytes_ -= dst.bytes;
        return true;
    }
    return dst.alloc(n_bytes);
}

bool HybridPrefixCache::acquire_tail_buf(PinnedBuf& dst, size_t n_bytes, size_t slack) {
    if (n_bytes == 0) return dst.alloc(0);
    const size_t req = pc_align16(n_bytes);
    // Reuse a pooled pinned tail buffer if it fits tightly (<= 2x req or <= +512 KB) to avoid KFD churn!
    size_t best_idx = free_tail_bufs_.size();
    size_t best_sz  = (size_t)-1;
    for (size_t i = 0; i < free_tail_bufs_.size(); ++i) {
        size_t sz = free_tail_bufs_[i].bytes;
        if (sz >= req && sz - req <= slack && sz <= req + std::max(req, (size_t)(512ULL << 10)) && sz < best_sz) {
            best_sz = sz;
            best_idx = i;
        }
    }
    if (best_idx < free_tail_bufs_.size()) {
        dst = std::move(free_tail_bufs_[best_idx]);
        free_tail_bufs_[best_idx] = std::move(free_tail_bufs_.back());
        free_tail_bufs_.pop_back();
        pooled_bytes_ -= dst.bytes;
        return true;
    }
    return dst.alloc(n_bytes);
}

void HybridPrefixCache::trim_free_pools() {
    // Release excess pooled buffers back to OS when total pinned footprint exceeds budget
    // (or cap idle pool to at most 2 rec bufs, 8 kv blocks, 4 tails so memory stays tightly bounded).
    auto pop_tail = [&]() {
        pooled_bytes_ -= free_tail_bufs_.back().bytes;
        free_tail_bufs_.pop_back();
    };
    auto pop_kv = [&]() {
        pooled_bytes_ -= free_kv_blks_.back().bytes;
        free_kv_blks_.pop_back();
    };
    auto pop_rec = [&]() {
        pooled_bytes_ -= free_rec_bufs_.back().bytes;
        free_rec_bufs_.pop_back();
    };
    while (free_tail_bufs_.size() > 4) pop_tail();
    while (free_kv_blks_.size() > 8)   pop_kv();
    while (free_rec_bufs_.size() > 2)  pop_rec();
    while (used_bytes_ + pooled_bytes_ > budget_bytes_) {
        if (!free_tail_bufs_.empty())     pop_tail();
        else if (!free_kv_blks_.empty())  pop_kv();
        else if (!free_rec_bufs_.empty()) pop_rec();
        else break;
    }
}

size_t HybridPrefixCache::kv_block_bytes() const {
    const size_t per_layer = (size_t)KV_BLOCK_TOKENS * kv_dim_ * 4
                           + (size_t)KV_BLOCK_TOKENS * idx_dim_ * 2
                           + (size_t)(KV_BLOCK_TOKENS / idx_compress_) * idx_dim_ * 2;
    return qsa_layers_.size() * per_layer;
}

size_t HybridPrefixCache::kv_tail_bytes(int32_t tail_len) const {
    if (tail_len <= 0) return 0;
    const int32_t pool_cnt = tail_len / idx_compress_;
    const size_t per_layer = (size_t)tail_len * kv_dim_ * 4
                           + (size_t)tail_len * idx_dim_ * 2
                           + (size_t)pool_cnt * idx_dim_ * 2;
    return qsa_layers_.size() * per_layer;
}

size_t HybridPrefixCache::rec_state_bytes() const {
    const size_t gdn_layer_b = (524288ULL + 24576ULL) * sizeof(float);
    return gdn_layers_.size() * gdn_layer_b + (size_t)hc_dim_ * 9 * sizeof(float) + (size_t)hc_dim_ * sizeof(float);
}

void HybridPrefixCache::release_kv_blocks(const std::vector<BlockKey>& keys) {
    for (const auto& k : keys) {
        auto it = kv_blocks_.find(k);
        if (it != kv_blocks_.end()) {
            if (it->second->ref_count > 1) {
                it->second->ref_count--;
            } else {
                used_bytes_ -= it->second->buf.bytes;
                if (it->second->buf.pinned && it->second->buf.bytes > 0) {
                    pooled_bytes_ += it->second->buf.bytes;
                    free_kv_blks_.push_back(std::move(it->second->buf));
                }
                kv_blocks_.erase(it);
            }
        }
    }
}

void HybridPrefixCache::release_checkpoint_blocks(Checkpoint& cp) {
    unindex_checkpoint(&cp);
    release_kv_blocks(cp.kv_block_keys);
    used_bytes_ -= (cp.tail_kv.bytes + cp.rec_state.bytes);
    if (cp.rec_state.pinned && cp.rec_state.bytes > 0) {
        pooled_bytes_ += cp.rec_state.bytes;
        free_rec_bufs_.push_back(std::move(cp.rec_state));
    }
    if (cp.tail_kv.pinned && cp.tail_kv.bytes > 0) {
        pooled_bytes_ += cp.tail_kv.bytes;
        free_tail_bufs_.push_back(std::move(cp.tail_kv));
    }
}

void HybridPrefixCache::evict_to_fit(size_t incoming_bytes) {
    while (!checkpoints_.empty() && (used_bytes_ + incoming_bytes > budget_bytes_)) {
        // Priority-aware LRU: protect system/tools boundaries & heavily hit prefixes unless necessary
        size_t victim = 0;
        double worst_score = 1e30;
        for (size_t i = 0; i < checkpoints_.size(); ++i) {
            const auto& cp = *checkpoints_[i];
            double prio = (double)cp.last_used
                        + (cp.is_system ? 100000.0 : 0.0)
                        + (double)cp.hit_count * 25.0;
            if (prio < worst_score) {
                worst_score = prio;
                victim = i;
            }
        }
        release_checkpoint_blocks(*checkpoints_[victim]);
        checkpoints_[victim] = std::move(checkpoints_.back());
        checkpoints_.pop_back();
        total_evictions_++;
    }
}

bool HybridPrefixCache::has_checkpoint(const std::vector<int32_t>& tokens) const {
    if (!enabled() || tokens.empty()) return false;
    PrefixHash h;
    for (int32_t t : tokens) h.advance(t);
    auto it = cp_by_hash_.find(h.h1);
    if (it == cp_by_hash_.end()) return false;
    for (const Checkpoint* cp : it->second) {
        if (cp->tokens.size() == tokens.size() && cp->hash == h && cp->tokens == tokens) {
            return true;
        }
    }
    return false;
}

void HybridPrefixCache::save_checkpoint(
    const std::vector<int32_t>& tokens,
    bool is_system_boundary,
    const std::vector<GdnLayerPtrs>& cur_gdn_ptrs,
    float* cur_ple_conv_comm,
    hipStream_t stream)
{
    if (!enabled() || tokens.empty()) return;
    const int32_t L = (int32_t)tokens.size();

    // Compute rolling prefix hashes (including BlockKeys for every full block where token[end_pos] is known!)
    // n_full = (L - 1) / 256 so every shared block b covers [b*256 .. (b+1)*256 - 1] AND hashes token[(b+1)*256],
    // guaranteeing 100% bit-exactness for BOTH backbone QSA (10L) AND MTP QSA (blk.40)!
    const int32_t n_full = (L - 1) / KV_BLOCK_TOKENS;
    tmp_blk_keys_.clear();
    tmp_blk_keys_.reserve((size_t)n_full);

    PrefixHash h;
    for (int32_t i = 0; i < L; ++i) {
        h.advance(tokens[i]);
        // At index i = (b+1)*256, we have just hashed tokens[0 .. (b+1)*256] (including MTP's boundary token!)
        if (i > 0 && (i % KV_BLOCK_TOKENS) == 0) {
            tmp_blk_keys_.push_back(BlockKey{h.h1, h.h2, i});
        }
    }

    // O(1) hash deduplication: if exact checkpoint already exists, just bump LRU / system flag!
    if (auto it = cp_by_hash_.find(h.h1); it != cp_by_hash_.end()) {
        for (Checkpoint* existing : it->second) {
            if ((int32_t)existing->tokens.size() == L && existing->hash == h && existing->tokens == tokens) {
                existing->last_used = ++use_clock_;
                if (is_system_boundary) existing->is_system = true;
                return;
            }
        }
    }

    // Count how many NEW 256-token KV blocks need allocation (existing shared blocks cost 0 bytes & 0 GPU copy!)
    const size_t blk_sz  = kv_block_bytes();
    const int32_t tail_start = n_full * KV_BLOCK_TOKENS;
    const int32_t tail_len   = L - tail_start; // 1 .. 256
    const size_t tail_sz = kv_tail_bytes(tail_len);
    const size_t rec_sz  = rec_state_bytes();

    // Reserve shared blocks before eviction. The victim may be their last
    // owner, in which case releasing them would invalidate the admission cost.
    const size_t fixed = pc_align16(tail_sz) + pc_align16(rec_sz);
    if (fixed + tmp_blk_keys_.size() * blk_sz > budget_bytes_) return;
    size_t new_blks = 0;
    for (const auto& key : tmp_blk_keys_) {
        auto it = kv_blocks_.find(key);
        if (it == kv_blocks_.end()) ++new_blks;
        else ++it->second->ref_count;
    }
    const size_t needed_bytes = new_blks * blk_sz + fixed;
    evict_to_fit(needed_bytes);
    const size_t slack = budget_bytes_ - used_bytes_ - needed_bytes;

    auto cp = std::make_unique<Checkpoint>();
    cp->tokens        = tokens;
    cp->hash          = h;
    cp->kv_block_keys = tmp_blk_keys_;
    cp->tail_start    = tail_start;
    cp->tail_len      = tail_len;
    cp->last_used     = ++use_clock_;
    cp->is_system     = is_system_boundary;

    if (!acquire_rec_buf(cp->rec_state, rec_sz) || !acquire_tail_buf(cp->tail_kv, tail_sz, slack)) {
        // Free pooled buffers and retry once in case OS pinned memory was tight
        trim_free_pools();
        if ((!cp->rec_state.host_ptr && !cp->rec_state.alloc(rec_sz))
            || (tail_sz > 0 && !cp->tail_kv.host_ptr && !cp->tail_kv.alloc(tail_sz))) {
            fprintf(stderr, "[strix-cache] Warning: pinned alloc failed for checkpoint (%zu MB)\n",
                    (rec_sz + tail_sz) >> 20);
            release_kv_blocks(tmp_blk_keys_);
            trim_free_pools();
            return;
        }
    }

    // Allocate ONLY the newly-seen shared KV blocks (recycling evicted pinned bufs!) & collect for 1-launch GPU copy
    tmp_dev_ptrs_.clear();
    tmp_blk_ids_.clear();
    tmp_dev_ptrs_.reserve(new_blks);
    tmp_blk_ids_.reserve(new_blks);

    for (int32_t b = 0; b < n_full; ++b) {
        const auto& key = tmp_blk_keys_[b];
        if (!kv_blocks_.contains(key)) {
            auto blk = std::make_unique<KvBlock>();
            if (!acquire_kv_blk_buf(blk->buf, blk_sz)) {
                // Roll back both newly allocated and previously reserved blocks.
                release_kv_blocks(tmp_blk_keys_);
                trim_free_pools();
                return;
            }
            blk->ref_count = 1;
            used_bytes_ += blk->buf.bytes;
            tmp_dev_ptrs_.push_back(static_cast<uint8_t*>(blk->buf.dev_ptr));
            tmp_blk_ids_.push_back(b);
            kv_blocks_.emplace(key, std::move(blk));
        }
    }

    used_bytes_ += cp->rec_state.bytes + cp->tail_kv.bytes;
    trim_free_pools();

    // 1. Copy current live GDN/PLE recurrent pointers table & launch 1-shot recurrent save kernel
    std::memcpy(zc_gdn_ptrs_.host_ptr, cur_gdn_ptrs.data(), cur_gdn_ptrs.size() * sizeof(GdnLayerPtrs));
    const int32_t n_gdn = (int32_t)cur_gdn_ptrs.size();
    const int32_t n_qsa = (int32_t)qsa_layers_.size();

    hipLaunchKernelGGL(
        transfer_recurrent_state_kernel<true>,
        dim3(n_gdn + 1), dim3(256), 0, stream,
        static_cast<const GdnLayerPtrs*>(zc_gdn_ptrs_.dev_ptr), n_gdn,
        cur_ple_conv_comm, h_last_committed_,
        static_cast<uint8_t*>(cp->rec_state.dev_ptr),
        hc_dim_ * 9, hc_dim_);

    // 2. Copy ONLY newly created 256-token KV blocks in batches up to max_blk_op_
    for (size_t off = 0; off < tmp_blk_ids_.size(); off += (size_t)max_blk_op_) {
        int32_t cnt = (int32_t)std::min((size_t)max_blk_op_, tmp_blk_ids_.size() - off);
        std::memcpy(zc_blk_ptrs_.host_ptr, tmp_dev_ptrs_.data() + off, (size_t)cnt * sizeof(uint8_t*));
        std::memcpy(zc_blk_ids_.host_ptr,  tmp_blk_ids_.data()  + off, (size_t)cnt * sizeof(int32_t));
        hipLaunchKernelGGL(
            transfer_kv_blocks_kernel<true>,
            dim3(n_qsa, cnt), dim3(256), 0, stream,
            static_cast<const QsaLayerPtrs*>(zc_qsa_ptrs_.dev_ptr),
            static_cast<uint8_t* const*>(zc_blk_ptrs_.dev_ptr),
            static_cast<const int32_t*>(zc_blk_ids_.dev_ptr),
            n_qsa, cnt, kv_dim_, idx_dim_, idx_compress_);
        if (off + (size_t)cnt < tmp_blk_ids_.size()) {
            HIP_CHECK(hipStreamSynchronize(stream));
        }
    }

    // 3. Copy tail KV slice [tail_start .. L-1]
    hipLaunchKernelGGL(
        transfer_kv_tail_kernel<true>,
        dim3(n_qsa), dim3(256), 0, stream,
        static_cast<const QsaLayerPtrs*>(zc_qsa_ptrs_.dev_ptr),
        static_cast<uint8_t*>(cp->tail_kv.dev_ptr),
        n_qsa, tail_start, tail_len, kv_dim_, idx_dim_, idx_compress_);

    HIP_CHECK(hipStreamSynchronize(stream));
    index_checkpoint(cp.get());
    checkpoints_.push_back(std::move(cp));
}

int32_t HybridPrefixCache::match_and_restore(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<int32_t>& active_kv_tokens,
    int32_t active_mtp_valid,
    const std::vector<GdnLayerPtrs>& cur_gdn_ptrs,
    float* cur_ple_conv_comm,
    hipStream_t stream,
    double* out_restore_ms,
    size_t* out_kv_bytes_copied,
    bool allow_exact)
{
    if (out_restore_ms) *out_restore_ms = 0.0;
    if (out_kv_bytes_copied) *out_kv_bytes_copied = 0;
    if (!enabled() || checkpoints_.empty() || prompt_ids.empty()) {
        total_misses_++;
        return 0;
    }

    double t0 = pc_now_ms();
    const int32_t L = (int32_t)prompt_ids.size();

    const int32_t limit = allow_exact ? L : L - 1;
    Checkpoint* best = nullptr;
    int32_t best_len = 0;

    // Precompute candidate checkpoint lengths to avoid hashing beyond max checkpoint length
    int32_t max_cp_len = 0;
    for (const auto& cp : checkpoints_) {
        int32_t cl = (int32_t)cp->tokens.size();
        if (cl <= limit && cl > max_cp_len) max_cp_len = cl;
    }
    if (max_cp_len == 0) {
        total_misses_++;
        return 0;
    }

    tmp_ph_.resize((size_t)max_cp_len + 1);
    PrefixHash cur;
    for (int32_t i = 0; i < max_cp_len; ++i) {
        cur.advance(prompt_ids[i]);
        tmp_ph_[(size_t)i + 1] = cur;
    }

    for (auto& cp : checkpoints_) {
        int32_t cl = (int32_t)cp->tokens.size();
        if (cl <= best_len || cl > limit) continue;
        if (cp->hash == tmp_ph_[(size_t)cl]
            && std::memcmp(cp->tokens.data(), prompt_ids.data(), (size_t)cl * sizeof(int32_t)) == 0)
        {
            best     = cp.get();
            best_len = cl;
        }
    }

    if (!best) {
        total_misses_++;
        return 0;
    }

    best->last_used = ++use_clock_;
    best->hit_count++;
    total_hits_++;

    // Determine how many tokens at [0 .. safe_gpu_valid - 1] are ALREADY valid in live GPU kv_pool_!
    int32_t same_gpu = 0;
    int32_t cmp_lim = std::min(best_len, (int32_t)active_kv_tokens.size());
    while (same_gpu < cmp_lim && active_kv_tokens[same_gpu] == best->tokens[same_gpu]) {
        same_gpu++;
    }
    // Also ensure MTP layer 40 slots are valid for [0 .. safe_gpu_valid - 1]
    int32_t safe_gpu = std::min(same_gpu, std::max(0, active_mtp_valid));

    // 1. Always restore the 63.2 MB GDN+PLE recurrent state + h_last (~0.5 ms!)
    std::memcpy(zc_gdn_ptrs_.host_ptr, cur_gdn_ptrs.data(), cur_gdn_ptrs.size() * sizeof(GdnLayerPtrs));
    const int32_t n_gdn = (int32_t)cur_gdn_ptrs.size();
    const int32_t n_qsa = (int32_t)qsa_layers_.size();

    hipLaunchKernelGGL(
        transfer_recurrent_state_kernel<false>,
        dim3(n_gdn + 1), dim3(256), 0, stream,
        static_cast<const GdnLayerPtrs*>(zc_gdn_ptrs_.dev_ptr), n_gdn,
        cur_ple_conv_comm, h_last_committed_,
        static_cast<uint8_t*>(best->rec_state.dev_ptr),
        hc_dim_ * 9, hc_dim_);

    // 2. Restore ONLY missing 256-token QSA KV blocks (ZERO blocks copied on same-session rollback!)
    //    When safe_gpu < best_len, back up by 1 token so MTP slot (safe_gpu - 1) is also refreshed if it sat on a block edge!
    size_t kv_copied = 0;
    const int32_t n_full = (int32_t)best->kv_block_keys.size();
    const int32_t safe_for_blk = (safe_gpu < best_len) ? std::max(0, safe_gpu - 1) : safe_gpu;
    const int32_t first_missing_blk = safe_for_blk / KV_BLOCK_TOKENS;

    if (first_missing_blk < n_full) {
        tmp_dev_ptrs_.clear();
        tmp_blk_ids_.clear();
        tmp_dev_ptrs_.reserve((size_t)(n_full - first_missing_blk));
        tmp_blk_ids_.reserve((size_t)(n_full - first_missing_blk));
        for (int32_t b = first_missing_blk; b < n_full; ++b) {
            auto it = kv_blocks_.find(best->kv_block_keys[b]);
            if (it == kv_blocks_.end()) {
                // Should never happen (refcounted), defensive abort to miss
                total_misses_++;
                return 0;
            }
            tmp_dev_ptrs_.push_back(static_cast<uint8_t*>(it->second->buf.dev_ptr));
            tmp_blk_ids_.push_back(b);
            kv_copied += it->second->buf.bytes;
        }
        for (size_t off = 0; off < tmp_blk_ids_.size(); off += (size_t)max_blk_op_) {
            int32_t cnt = (int32_t)std::min((size_t)max_blk_op_, tmp_blk_ids_.size() - off);
            std::memcpy(zc_blk_ptrs_.host_ptr, tmp_dev_ptrs_.data() + off, (size_t)cnt * sizeof(uint8_t*));
            std::memcpy(zc_blk_ids_.host_ptr,  tmp_blk_ids_.data()  + off, (size_t)cnt * sizeof(int32_t));
            hipLaunchKernelGGL(
                transfer_kv_blocks_kernel<false>,
                dim3(n_qsa, cnt), dim3(256), 0, stream,
                static_cast<const QsaLayerPtrs*>(zc_qsa_ptrs_.dev_ptr),
                static_cast<uint8_t* const*>(zc_blk_ptrs_.dev_ptr),
                static_cast<const int32_t*>(zc_blk_ids_.dev_ptr),
                n_qsa, cnt, kv_dim_, idx_dim_, idx_compress_);
            if (off + (size_t)cnt < tmp_blk_ids_.size()) {
                HIP_CHECK(hipStreamSynchronize(stream));
            }
        }
    }

    // 3. Restore tail KV slice ONLY if active GPU KV did not already cover [tail_start .. best_len - 1]
    if (safe_gpu < best_len && best->tail_len > 0) {
        hipLaunchKernelGGL(
            transfer_kv_tail_kernel<false>,
            dim3(n_qsa), dim3(256), 0, stream,
            static_cast<const QsaLayerPtrs*>(zc_qsa_ptrs_.dev_ptr),
            static_cast<uint8_t*>(best->tail_kv.dev_ptr),
            n_qsa, best->tail_start, best->tail_len, kv_dim_, idx_dim_, idx_compress_);
        kv_copied += best->tail_kv.bytes;
    }

    HIP_CHECK(hipStreamSynchronize(stream));
    if (out_restore_ms) *out_restore_ms = pc_now_ms() - t0;
    if (out_kv_bytes_copied) *out_kv_bytes_copied = kv_copied;
    return best_len;
}

PrefixCacheStats HybridPrefixCache::stats() const {
    PrefixCacheStats s;
    s.num_checkpoints = checkpoints_.size();
    s.num_kv_blocks   = kv_blocks_.size();
    s.bytes_used      = used_bytes_;
    s.bytes_budget    = budget_bytes_;
    s.total_hits      = total_hits_;
    s.total_misses    = total_misses_;
    s.total_evictions = total_evictions_;
    return s;
}

} // namespace strix
