/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <algorithm>
#include <vector>

#include <mcl/stdint.hpp>

#include "dynarmic/interface/A64/config.h"

namespace Dynarmic::IR {
class Block;
}  // namespace Dynarmic::IR

namespace Dynarmic::Backend::X64 {

/// Exits of a block to code that seems to write NZCV before it reads it (UserConfig::flags_look_ahead): their locations.
/// Only a hint for speed: an exit without right flags is linked only to a block that does (A64EmitX64::WithoutFlags).
struct FlagsAhead {
    std::vector<u64> unread_at;

    bool UnreadAt(u64 location) const { return std::find(unread_at.begin(), unread_at.end(), location) != unread_at.end(); }
};

/// Reads guest code by MemoryReadCode; to be called without the lock of the shared translations.
FlagsAhead LookAheadForFlags(const IR::Block& block, const A64::UserConfig& conf);

/// Whether the block writes the guest's NZCV before it reads it and before it can be left, other than by a fault.
bool WritesFlagsFirst(const IR::Block& block);

}  // namespace Dynarmic::Backend::X64
