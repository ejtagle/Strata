// STRATA_DENSE_F32=auto: pure VRAM admission rule (header-only, no GPU or model).
#include <cstdint>
#include <cstdio>

#include "strata/prefill/dense_f32_auto.hpp"

namespace da = strata::prefill::dense_f32_auto;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t reserve = 512 * MiB;

    // Qwen4 q4_lite: an 8192 x 2048 FP32 weight is 64 MiB; activation slices grow with the prompt.
    const auto q48k = da::scratch_plan(0, 0, 64 * MiB, 16 * MiB);
    CHECK(q48k.weight_alloc_bytes == 64 * MiB && q48k.activation_alloc_bytes == 16 * MiB);
    CHECK(q48k.peak_new_bytes == 80 * MiB);
    CHECK(!da::admits(reserve + da::kSafetyBytes + q48k.peak_new_bytes - 1, reserve, q48k));
    CHECK(da::admits(reserve + da::kSafetyBytes + q48k.peak_new_bytes, reserve, q48k));

    const auto q432k = da::scratch_plan(0, 0, 64 * MiB, 64 * MiB);
    CHECK(q432k.peak_new_bytes == 128 * MiB);   // 8192-token slice
    const auto flash7 = da::scratch_plan(0, 0, 120 * MiB, 64 * MiB);
    CHECK(flash7.peak_new_bytes == 184 * MiB);    // 12288 x 2560 is the largest selected weight

    // Buffers that already fit are free to reuse, even on a card with no room for one more allocation.
    const auto reuse = da::scratch_plan(120 * MiB, 64 * MiB, 60 * MiB, 32 * MiB);
    CHECK(reuse.peak_new_bytes == 0 && da::admits(0, reserve, reuse));

    // Growing a weight replaces it transactionally: the old 100 MiB buffer stays allocated while the new 120 MiB one
    // is made, so the admission peak is 120 MiB.  The final residency rises by only 20 MiB once the old buffer is freed.
    const auto groww = da::scratch_plan(100 * MiB, 64 * MiB, 120 * MiB, 64 * MiB);
    CHECK(groww.weight_alloc_bytes == 120 * MiB && groww.activation_alloc_bytes == 0);
    CHECK(groww.peak_new_bytes == 120 * MiB);
    CHECK(!da::admits(reserve + da::kSafetyBytes + 100 * MiB, reserve, groww));

    // A request just over a granule takes the next whole 2 MiB page.
    CHECK(da::round_allocation(100 * MiB) == 100 * MiB);
    CHECK(da::round_allocation(100 * MiB + 1) == 102 * MiB);

    // A negligible reserve is not permission to spend the safety margin; nonsense large needs never wrap into room.
    CHECK(!da::admits(da::kSafetyBytes - 1, 0, q48k));
    CHECK(!da::admits(UINT64_MAX, 0, da::scratch_plan(0, 0, UINT64_MAX, UINT64_MAX)));

    if (failed) {
        std::fprintf(stderr, "dense_f32_auto_test: %d failure(s)\n", failed);
        return 1;
    }
    std::printf("dense_f32_auto_test: OK\n");
    return 0;
}
