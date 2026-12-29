/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

// Code that is not saved goes to another part of the code cache when the embedder says what will be (Jit::ExpectToSave):
// an image cache file has no holes in its place, and code of the two parts still runs as one.

#include <cstdio>
#include <memory>
#include <optional>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;

namespace {

constexpr u64 kSaved = 0x10000, kOther = 0x4000000;
constexpr size_t kBlocks = 1000, kOtherWords = 400;
constexpr u8 kKey[16]{1, 2, 3};
constexpr u32 kAdd = 0x91000400, kMul = 0x9B017C00, kSvc = 0xD4000001;  // add x0, x0, #1; mul x0, x0, x1; svc #0

u32 Branch(u64 from, u64 to) { return 0x14000000 | (static_cast<u32>((to - from) / 4) & 0x3FFFFFF); }

// Saved code: blocks of three instructions, which end in svc or in a branch to the block of the same number in the
// other code. There: long blocks, which end in svc.
struct Env final : A64::UserCallbacks {
    A64::Jit* jit = nullptr;
    bool done = false, branch = false;
    u32 first = kMul;  // of the other blocks

    std::optional<u32> MemoryReadCode(u64 pc) override {
        if (pc >= kOther) {
            const u64 i = (pc - kOther) / 4 % kOtherWords;
            return i == kOtherWords - 1 ? kSvc : i == 0 ? first : kMul;
        }
        const u64 i = (pc - kSaved) / 4;
        return i % 3 != 2 ? kAdd : branch ? Branch(pc, kOther + i / 3 * kOtherWords * 4) : kSvc;
    }
    u8 MemoryRead8(u64) override { return 0; }
    u16 MemoryRead16(u64) override { return 0; }
    u32 MemoryRead32(u64) override { return 0; }
    u64 MemoryRead64(u64) override { return 0; }
    A64::Vector MemoryRead128(u64) override { return A64::Vector{}; }
    void MemoryWrite8(u64, u8) override {}
    void MemoryWrite16(u64, u16) override {}
    void MemoryWrite32(u64, u32) override {}
    void MemoryWrite64(u64, u64) override {}
    void MemoryWrite128(u64, A64::Vector) override {}
    void InterpreterFallback(u64, size_t) override { FAIL("interpreted"); }
    void CallSVC(u32) override {
        done = true;
        jit->HaltExecution();
    }
    void ExceptionRaised(u64, A64::Exception) override { FAIL("exception"); }
    void AddTicks(u64) override {}
    u64 GetTicksRemaining() override { return ~u64(0); }
    u64 GetCNTPCT() override { return 0; }
};

struct Process {
    Env env;
    ExclusiveMonitor monitor{1};
    A64::UserConfig conf{&env};
    std::shared_ptr<A64::Jit::SharedCode> shared;
    std::optional<A64::Jit> jit;

    explicit Process(size_t code_cache_size = 128 << 20) {
        conf.global_monitor = &monitor;
        conf.enable_cycle_counting = false;
        conf.shared_translations = true;
        conf.code_cache_size = code_cache_size;
        conf.memory_callbacks_access_registers = false;  // (what may be saved)
        conf.persist_svc_lo = 0;
        conf.persist_svc_hi = ~u64(0);
        conf.image_area_size = 64 << 20;
        shared = A64::Jit::MakeSharedCode(conf);
        jit.emplace(conf, shared);
        env.jit = &*jit;
    }

    void Expect() { A64::Jit::ExpectToSave(*shared, kSaved, kOther); }

    size_t Load(const std::vector<u8>& data) {
        const size_t blocks = A64::Jit::LoadImageCache(*shared, data.data(), data.size(), kKey, 1);
        A64::Jit::ActivateCachedRange(*shared, kSaved, kOther);
        return blocks;
    }

    // Blocks [from, to) and after each of them one of the other code
    void Translate(size_t from, size_t to) {
        std::vector<u64> successors;
        for (size_t b = from; b < to; b++) {
            REQUIRE(jit->PretranslateCollect(kSaved + b * 12, successors));
            REQUIRE(jit->PretranslateCollect(kOther + b * kOtherWords * 4, successors));
        }
    }

    // x0 after the block, which starts with x0 = 1 and x1 = 1: the other code multiplies by 1
    u64 Run(size_t block) {
        jit->SetRegister(0, 1);
        jit->SetRegister(1, 1);
        jit->SetPC(kSaved + block * 12);
        env.done = false;
        while (!env.done) {
            jit->Run();
        }
        return jit->GetRegister(0);
    }

    std::vector<u8> Save() {
        const std::unique_ptr<std::FILE, int (*)(std::FILE*)> f{std::tmpfile(), &std::fclose};
        std::vector<u8> data(A64::Jit::SaveImageCache(*shared, f.get(), kKey, 1, std::vector<std::pair<u64, u64>>{{kSaved, kOther}}));
        REQUIRE(!data.empty());
        std::rewind(f.get());
        REQUIRE(std::fread(data.data(), 1, data.size(), f.get()) == data.size());
        return data;
    }
};

// Bytes of the cache that a file's code takes, from its first block to the last
size_t Span(const std::vector<u8>& data, size_t blocks) {
    Process process;
    const size_t before = A64::Jit::SpaceRemaining(*process.shared);
    REQUIRE(process.Load(data) == blocks);
    return before - A64::Jit::SpaceRemaining(*process.shared);
}

}  // namespace

TEST_CASE("Code cache parts: a file has no holes for code that is not saved", "[a64][code-cache-parts]") {
    std::vector<u8> data;
    {
        Process process;
        process.Translate(0, kBlocks);
        const size_t holes = Span(process.Save(), kBlocks);
        REQUIRE(holes > kBlocks * kOtherWords * 4);
        Process expecting;
        expecting.Expect();
        expecting.Translate(0, kBlocks);
        data = expecting.Save();
        REQUIRE(Span(data, kBlocks) < holes / 8);
    }
    // A process that loads the file adds to it in the same way.
    const size_t span = Span(data, kBlocks);
    Process next;
    REQUIRE(next.Load(data) == kBlocks);
    next.Expect();
    REQUIRE(next.Run(7) == 3);
    REQUIRE(A64::Jit::ImageCacheGrowth(*next.shared) == 0);
    next.Translate(kBlocks, 2 * kBlocks);
    const auto more = next.Save();
    REQUIRE(Span(more, 2 * kBlocks) < 3 * span);

    Process last;
    last.Expect();
    REQUIRE(last.Load(more) == 2 * kBlocks);
    for (const size_t b : {size_t{0}, kBlocks - 1, kBlocks, 2 * kBlocks - 1}) {
        REQUIRE(last.Run(b) == 3);
    }
    REQUIRE(A64::Jit::ImageCacheGrowth(*last.shared) == 0);
}

TEST_CASE("Code cache parts: blocks are linked across them", "[a64][code-cache-parts]") {
    const bool save = GENERATE(false, true);
    CAPTURE(save);
    Process process;
    process.env.branch = true;
    process.Expect();
    process.Translate(0, 10);
    std::optional<Process> loaded;
    if (save) {
        const auto data = process.Save();
        loaded.emplace();
        loaded->env.branch = true;
        loaded->Expect();
        REQUIRE(loaded->Load(data) == 10);
    }
    Process& p = save ? *loaded : process;
    for (int i = 0; i < 3; i++) {
        REQUIRE(p.Run(4) == 3);
    }
    // Other code there now: the link goes with the translation it led to.
    p.env.first = kAdd;
    REQUIRE(p.Run(4) == 3);
    A64::Jit::InvalidateCacheRange(*p.shared, kOther + 4 * kOtherWords * 4, 4);
    for (int i = 0; i < 3; i++) {
        REQUIRE(p.Run(4) == 4);
    }
    // ... and the other way round
    A64::Jit::InvalidateCacheRange(*p.shared, kSaved, 12 * 10);
    REQUIRE(p.Run(4) == 4);
}

TEST_CASE("Code cache parts: a full part goes on in the other", "[a64][code-cache-parts]") {
    Process process{16 << 20};
    process.Expect();
    const size_t space = A64::Jit::SpaceRemaining(*process.shared);
    process.Translate(0, 1);
    std::vector<u64> successors;
    // More than one part of code that is not saved
    size_t b = 1;
    for (; A64::Jit::SpaceRemaining(*process.shared) > 3 << 20; b++) {
        REQUIRE(b < 100000);
        REQUIRE(process.jit->PretranslateCollect(kOther + b * kOtherWords * 4, successors));
    }
    REQUIRE(b * kOtherWords * 4 > space);
    process.Translate(b, b + 10);
    REQUIRE(process.Run(0) == 3);
    REQUIRE(process.Run(b + 5) == 3);
    Process next;
    REQUIRE(next.Load(process.Save()) > 0);
    REQUIRE(next.Run(0) == 3);

    // and an emptied cache has two parts again
    A64::Jit::ResetCode(*process.shared);
    REQUIRE(A64::Jit::SpaceRemaining(*process.shared) >= space);
    process.Translate(0, 100);
    REQUIRE(process.Run(50) == 3);
    REQUIRE(Span(process.Save(), 100) < 100 * kOtherWords * 4);
}
