// Pure admission rule for STRATA_DENSE_F32=auto (Pascal dense FP16 GEMMs as SGEMMs on FP32 copies).
// No CUDA or GPU: the caller supplies the current buffer capacities and free VRAM.
#pragma once

#include <cstdint>
#include <limits>

namespace strata::prefill::dense_f32_auto {

inline constexpr uint64_t kAllocGranuleBytes = 2ull << 20;   // CUDA allocation granularity assumed by the owned-buffer accounting
inline constexpr uint64_t kSafetyBytes = 32ull << 20;       // leave extra room for allocator and driver rounding

struct ScratchPlan {
    uint64_t weight_alloc_bytes = 0;      // new allocation, rounded to a page; 0 when the existing buffer is large enough
    uint64_t activation_alloc_bytes = 0;
    uint64_t peak_new_bytes = 0;          // both new allocations coexist with the old buffers until the stream is idle
};

constexpr uint64_t round_allocation(uint64_t bytes) {
    if (bytes == 0 || bytes == std::numeric_limits<uint64_t>::max()) return bytes;
    if (bytes > std::numeric_limits<uint64_t>::max() - (kAllocGranuleBytes - 1)) return std::numeric_limits<uint64_t>::max();
    return ((bytes + kAllocGranuleBytes - 1) / kAllocGranuleBytes) * kAllocGranuleBytes;
}

constexpr ScratchPlan scratch_plan(uint64_t have_weight_bytes, uint64_t have_activation_bytes,
                                   uint64_t want_weight_bytes, uint64_t want_activation_bytes) {
    ScratchPlan p;
    if (want_weight_bytes > have_weight_bytes) p.weight_alloc_bytes = round_allocation(want_weight_bytes);
    if (want_activation_bytes > have_activation_bytes) p.activation_alloc_bytes = round_allocation(want_activation_bytes);
    const uint64_t w = p.weight_alloc_bytes, x = p.activation_alloc_bytes;
    p.peak_new_bytes = w > std::numeric_limits<uint64_t>::max() - x ? std::numeric_limits<uint64_t>::max() : w + x;
    return p;
}

// Free VRAM is what remains after the model, expert cache, KV and prompt plumbing are allocated.  Never consume the
// engine's configured reserve or the safety margin; an already-large-enough scratch pair costs nothing and is admitted
// even on a tight card.
constexpr bool admits(uint64_t free_bytes, uint64_t reserve_bytes, const ScratchPlan& plan,
                      uint64_t safety_bytes = kSafetyBytes) {
    if (plan.peak_new_bytes == 0) return true;
    if (free_bytes <= reserve_bytes) return false;
    const uint64_t room = free_bytes - reserve_bytes;
    return room >= safety_bytes && plan.peak_new_bytes <= room - safety_bytes;
}

}  // namespace strata::prefill::dense_f32_auto
