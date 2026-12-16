#pragma once

#include "core/types.h"

namespace strix {

constexpr int iq4_block_bytes = 18;
constexpr int iq4_block_width = 32;

// GGUF IQ4_NL codebook shared by host fallback and device expansion.
STRIX_HD inline int iq4_value(unsigned code) {
    constexpr int values[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    return values[code];
}

} // namespace strix
