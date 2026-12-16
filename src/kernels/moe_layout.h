#pragma once
#include <cstdint>

namespace strix {

// Cache-sector-packed 64B expert slot: every expert's complete metadata
// (exp_id, tok_cnt, tok_ids[8], inter_rows[8], weights[8]) sits in ONE 64B L1/L2 sector!
struct alignas(64) MoeExpertSlot {
    int16_t exp_id;
    uint8_t tok_cnt;
    uint8_t pad0;
    uint8_t tok_ids[8];
    uint8_t inter_rows[8];
    uint8_t pad1[12];
    float   weights[8];
};
static_assert(sizeof(MoeExpertSlot) == 64, "MoeExpertSlot must fit in one 64B cache sector");

struct alignas(128) MoeDedupTable {
    int32_t       n_uniq;
    int32_t       pad[31];
    MoeExpertSlot slots[64];
};

} // namespace strix
