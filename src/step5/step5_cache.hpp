#pragma once
#include <algorithm>
#include <cstdint>

namespace step5 {
constexpr int csa_region = 8;
constexpr int csa_verify_rows = 4;
constexpr int csa_proxy_width = 256;

// A launch writes its entire microbatch before summarising completed regions.
// Keep that batch and the prior unfinished region, even if a speculative
// verify later rolls back up to three rows. Align to whole regions so no
// summary needs two separate loads across the circular boundary.
constexpr int csa_index_rows(int context, int chunk) {
    const int keep = std::min(context, std::max(chunk, csa_verify_rows) + csa_region - 1);
    return ((keep + csa_region - 1) / csa_region) * csa_region;
}
constexpr uint64_t csa_cache_bytes(int context, int chunk) {
    return uint64_t(csa_index_rows(context, chunk)) * (2 * csa_proxy_width * sizeof(uint16_t)) +
           uint64_t(context / csa_region) * (csa_proxy_width * sizeof(uint16_t));
}
} // namespace step5
