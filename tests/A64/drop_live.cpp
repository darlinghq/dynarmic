/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <cstddef>
#include <cstdio>

#include <unistd.h>

#include <catch2/catch_test_macros.hpp>

#include "./testenv.h"
#include "dynarmic/interface/A64/a64.h"

using namespace Dynarmic;

// x86sim-retail: an idle process drops the blocks it translated itself (Jit::DropLiveTranslations). The next run must
// translate again from guest memory: here the guest code changes in between without an invalidation, so a block kept
// from before would still add the old amount.
TEST_CASE("dropped live translations are translated again on the next run", "[a64][drop-live]") {
    constexpr std::size_t n = 4000;  // enough code that the drop gives whole pages back
    A64TestEnv env;
    env.code_mem.push_back(0xd28000a0);  // movz x0, #5
    for (std::size_t i = 0; i < n; ++i) {
        env.code_mem.push_back(0x8b010000);  // add x0, x0, x1 (x1 = 1, unknown when translating: not folded)
    }
    env.code_mem.push_back(0x14000000);  // b .
    A64::UserConfig conf{&env};
    conf.shared_translations = true;
    auto shared = A64::Jit::MakeSharedCode(conf);
    A64::Jit jit{conf, shared}, other{conf, shared};

    auto run = [&](A64::Jit& j) {
        j.SetRegister(0, 0);
        j.SetRegister(1, 1);
        j.SetPC(0);
        env.ticks_left = n + 10;
        j.Run();
        return j.GetRegister(0);
    };
    REQUIRE(run(jit) == 5 + n);
    REQUIRE(run(other) == 5 + n);
    REQUIRE(A64::Jit::GetSharedStats(*shared).blocks > 0);

    // The code's memory goes back in whole pages.
    const std::size_t released = A64::Jit::DropLiveTranslations(*shared);
    CHECK(released > 0);
    CHECK(released % 4096 == 0);
    env.code_mem[1] = 0x91000c00;  // add x0, x0, #3
    CHECK(run(jit) == 5 + n + 2);
    CHECK(run(other) == 5 + n + 2);

    // Twice in a row, and with nothing translated since: still sound.
    A64::Jit::DropLiveTranslations(*shared);
    CHECK(A64::Jit::DropLiveTranslations(*shared) == 0);
    env.code_mem[1] = 0x91001c00;  // add x0, x0, #7
    CHECK(run(other) == 5 + n + 6);
    CHECK(run(jit) == 5 + n + 6);
}

// Jit::ResetCode gives back what the code and the records of its blocks took, and the next run translates again.
TEST_CASE("a reset shared cache gives its memory back", "[a64][reset-memory]") {
    constexpr std::size_t n = 60000;  // blocks
    A64TestEnv env;
    for (std::size_t i = 0; i < n; ++i) {
        env.code_mem.push_back(0x8b010000);  // add x0, x0, x1
        env.code_mem.push_back(0x14000001);  // b to the next instruction
    }
    env.code_mem.push_back(0x14000000);  // b .
    A64::UserConfig conf{&env};
    conf.shared_translations = true;
    auto shared = A64::Jit::MakeSharedCode(conf);
    A64::Jit jit{conf, shared}, other{conf, shared};

    const auto run = [&](A64::Jit& j) {
        j.SetRegister(0, 5);
        j.SetRegister(1, 1);
        j.SetPC(0);
        for (std::size_t i = 0; i < n && j.GetPC() != 8 * n; ++i) {  // it may return after each block
            env.ticks_left = 2 * n + 10;
            j.Run();
        }
        return j.GetRegister(0);
    };
    const auto resident = [] {
        long size = 0, pages = 0;
        std::FILE* const f = std::fopen("/proc/self/statm", "r");
        REQUIRE(f);
        REQUIRE(std::fscanf(f, "%ld %ld", &size, &pages) == 2);
        std::fclose(f);
        return pages * sysconf(_SC_PAGESIZE);
    };
    const long before = resident();
    REQUIRE(run(jit) == 5 + n);
    REQUIRE(run(other) == 5 + n);
    const long used = resident() - before;
    REQUIRE(used > 8 << 20);

    A64::Jit::ResetCode(*shared);
    CHECK(resident() - before < used / 4);
    env.code_mem[0] = 0x91000c00;  // add x0, x0, #3
    CHECK(run(jit) == 5 + n + 2);
    CHECK(run(other) == 5 + n + 2);
}
