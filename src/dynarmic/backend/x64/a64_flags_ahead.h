/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <algorithm>
#include <utility>
#include <vector>

#include <mcl/stdint.hpp>

#include "dynarmic/interface/A64/config.h"

namespace Dynarmic::IR {
class Block;
}  // namespace Dynarmic::IR

namespace Dynarmic::Backend::X64 {

/// How far before and after a block the guest's code is looked at. A saved block has these distances in 16 bits, in
/// instructions.
constexpr u64 kFlagsAheadReach = 0xFFFF * 4;
/// Most blocks depend on nothing farther than this from their own code. Tables of saved blocks have a list of the others.
constexpr u64 kFlagsAheadNear = 1024 * 4;

/// Where the guest's code after a block does not read NZCV before it writes it (UserConfig::flags_look_ahead).
struct FlagsAhead {
    std::vector<u64> unread_exits;  // locations that side exits lead to
    bool unread_after = false;      // after the block's end
    /// The guest code, [first, second), that says so: if it changes, the block has to be translated again.
    std::vector<std::pair<u64, u64>> looked_at;

    bool UnreadAt(u64 location) const { return std::find(unread_exits.begin(), unread_exits.end(), location) != unread_exits.end(); }
};

/// Reads guest code by MemoryReadCode; to be called without the lock of the shared translations.
FlagsAhead LookAheadForFlags(const IR::Block& block, const A64::UserConfig& conf);

}  // namespace Dynarmic::Backend::X64
