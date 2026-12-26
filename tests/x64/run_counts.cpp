/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

#include <map>
#include <random>

#include <catch2/catch_test_macros.hpp>

#include "dynarmic/backend/x64/run_counts.h"

using namespace Dynarmic::Backend::X64;

TEST_CASE("RunCounts: empty", "[x64][run-counts]") {
    RunCounts counts;
    REQUIRE(counts.Get(0) == -1);
    REQUIRE(counts.Get(0x1000) == -1);
    counts.Erase(0x1000);
    REQUIRE(counts.size() == 0);
}

TEST_CASE("RunCounts: like a map", "[x64][run-counts]") {
    for (const u64 blocks : {u64{40}, u64{5000}, u64{60000}}) {  // few: the same ones come and go
        RunCounts counts;
        std::map<u64, u32> expected;
        std::mt19937_64 rng{blocks};
        const auto random_block = [&] { return 0x1'8000'0000 + rng() % blocks * 4; };
        size_t wrong = 0;
        for (size_t i = 0; i < 400000; i++) {
            const u64 block = random_block();
            const auto it = expected.find(block);
            wrong += counts.Get(block) != (it != expected.end() ? static_cast<int>(it->second) : -1);
            if (rng() % 3 == 0) {
                counts.Erase(block);
                expected.erase(block);
            } else {
                const u32 count = rng() % 17;
                counts.Set(block, count);
                expected[block] = count;
            }
        }
        for (const auto& [block, count] : expected) {
            wrong += counts.Get(block) != static_cast<int>(count);
        }
        REQUIRE(wrong == 0);
        REQUIRE(counts.size() == expected.size());
        for (const auto& [block, count] : expected) {
            counts.Erase(block);
        }
        REQUIRE(counts.size() == 0);
    }
}

TEST_CASE("RunCounts: memory, large counts and clearing", "[x64][run-counts]") {
    RunCounts counts;
    for (u64 i = 0; i < 65536; i++) {
        counts.Set(i * 4, 1);
    }
    REQUIRE(counts.MemoryBytes() <= 1 << 20);
    counts.Set(8, 100000);
    REQUIRE(counts.Get(8) == static_cast<int>(RunCounts::kMaxCount));
    counts.Clear();
    REQUIRE(counts.MemoryBytes() == 0);
    REQUIRE(counts.Get(8) == -1);
    counts.Set(8, 0);
    REQUIRE(counts.Get(8) == 0);
}
