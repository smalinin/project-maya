// Project Maya - NemoChonk executable variants
#pragma once

#include "nc_model.h"

namespace nc {

#ifdef NC_FLASH
constexpr bool flash_build = true;
#define NC_PROGRAM "maya-nemochonk-flash"
#define NC_VARIANT "Mistral 5 Flash 422B-A24B Preview"
#else
constexpr bool flash_build = false;
#define NC_PROGRAM "maya-nemochonk"
#define NC_VARIANT "Mistral 5 Nano 95B-A7B Preview"
#endif

// Both models use general.architecture=nemochonk. n_layer excludes the MTP block.
inline const char * variant_error(const hparams & hp) {
    const bool flash = hp.n_embd == 5632 && hp.n_layer == 52;
    if (flash == flash_build) { return nullptr; }
    return flash_build ? "expected NemoChonk Flash with 52 trunk blocks and hidden size 5632"
                       : "use maya-nemochonk-flash for NemoChonk Flash";
}

}  // namespace nc
