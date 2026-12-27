/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

// Which jumps go past the loads at the start of a block (EmitX64::LoopLoads): the block's own only. Another block may take the
// place of its target at any time, with other loads or none.

#include <array>
#include <cstring>

#include <catch2/catch_test_macros.hpp>
#include <mcl/stdint.hpp>

// emit_x64.h needs the complete type
#include "dynarmic/ir/basic_block.h"

#include "dynarmic/backend/x64/emit_x64.h"

using namespace Dynarmic;
using namespace Dynarmic::Backend::X64;

namespace {

struct Links : EmitX64 {
    using EmitX64::kLoopMark;
    using EmitX64::LoopLoads;
    using EmitX64::WriteRel32;
};

constexpr size_t kBlock = 64, kSite = 256, kStub = 1024;
constexpr u32 kLoads = 12;

struct Code {
    alignas(8) std::array<u8, 2048> bytes{};
    Code() {
        bytes[kSite - 2] = 0x0F;  // jae
        bytes[kSite - 1] = 0x83;
        bytes[kStub] = Links::kLoopMark;
        const u32 mark = static_cast<u32>(kSite - kBlock) << 8 | kLoads;
        std::memcpy(&bytes[kStub + 1], &mark, 4);
    }
    // Where the jump leads to, from the start of bytes
    size_t Link(size_t target) {
        Links::WriteRel32(&bytes[kSite], &bytes[target], static_cast<s32>(kStub - kSite));
        s32 distance;
        std::memcpy(&distance, &bytes[kSite], 4);
        return kSite + 4 + static_cast<size_t>(s64{distance});
    }
};

}  // namespace

TEST_CASE("Links: a loop's own jump goes past its loads", "[x64][loop-registers]") {
    Code code;
    CHECK(code.Link(kBlock) == kBlock + kLoads);
    // blocks that took its place: before it, inside it, after the jump
    for (const size_t other : {size_t{0}, kBlock - 1, kBlock + 1, kBlock + kLoads, kSite + 16, kStub + 64}) {
        CAPTURE(other);
        CHECK(code.Link(other) == other);
    }
    CHECK(code.Link(kBlock) == kBlock + kLoads);
    Code plain;
    plain.bytes[kStub] = 0xB8;  // the stub of a block that keeps nothing
    CHECK(plain.Link(kBlock) == kBlock);
    Code other_jump;
    other_jump.bytes[kSite - 1] = 0x84;
    CHECK(other_jump.Link(kBlock) == kBlock);
}
