/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

// A region file that is continued with new blocks (Jit::ExtendImageRegion): the old blocks stay as they are, jumps
// between old and new ones are linked, and a process that loads the result runs what it runs from a file made at once.

#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;

namespace {

constexpr u64 kCode = 0x7000'0000;
alignas(64) constexpr std::array<u64, 8> kData{1, 9, 17, 25, 33, 41, 49, 57};
constexpr u8 kKey[16] = {7, 7, 7};
constexpr u64 kRegion = u64{8} << 20;

// Steps of 6 instructions, each adding its constant and jumping to the next but one (the jump is one a block goes on after); then the end.
constexpr size_t kSteps = 300;

std::vector<u32> Program() {
    std::vector<u32> code;
    for (size_t i = 0; i < kSteps; i++) {
        code.push_back(0xD2800002 | static_cast<u32>(i & 0xFFFF) << 5);  // movz x2, #i
        code.push_back(0x8B020000);                                      // add x0, x0, x2
        code.push_back(0xF9400023 | static_cast<u32>(i % 8) << 10);      // ldr x3, [x1, #8 * (i % 8)]
        code.push_back(0x8B030004 | 4 << 5);                             // add x4, x4, x3
        code.push_back(0x1E60C000);                                      // fabs d0, d0 (with a constant from the pool)
        // even ones jump over their successor, odd ones come after them backwards
        const s64 to = i % 2 == 0 ? (i + 2 < kSteps ? static_cast<s64>(i) + 2 : 1) : (i + 2 < kSteps ? static_cast<s64>(i) + 2 : static_cast<s64>(kSteps));
        const s64 distance = to * 6 - static_cast<s64>(code.size());
        code.push_back(0xB4000005 | (static_cast<u32>(distance) & 0x7FFFF) << 5);  // cbz x5 (always taken)
    }
    code.push_back(0xD4000001);  // svc #0
    return code;
}

struct Env final : A64::UserCallbacks {
    A64::Jit* jit = nullptr;
    std::vector<u32> code = Program();
    size_t translated = 0;

    std::optional<u32> MemoryReadCode(u64 pc) override {
        translated++;
        const u64 i = (pc - kCode) / 4;
        return i < code.size() ? std::optional{code[i]} : std::nullopt;
    }
    u8 MemoryRead8(u64) override { return 0; }
    u16 MemoryRead16(u64) override { return 0; }
    u32 MemoryRead32(u64) override { return 0; }
    u64 MemoryRead64(u64) override { FAIL("not read directly"); return 0; }
    A64::Vector MemoryRead128(u64) override { return {0, 0}; }
    void MemoryWrite8(u64, u8) override {}
    void MemoryWrite16(u64, u16) override {}
    void MemoryWrite32(u64, u32) override {}
    void MemoryWrite64(u64, u64) override {}
    void MemoryWrite128(u64, A64::Vector) override {}
    void InterpreterFallback(u64, size_t) override { FAIL("interpreted"); }
    void CallSVC(u32) override { jit->HaltExecution(); }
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
    u64 pool_begin = 0;

    Process() {
        conf.global_monitor = &monitor;
        conf.fastmem_pointer = 0;
        conf.fastmem_address_space_bits = 47;
        conf.silently_mirror_fastmem = false;
        conf.fastmem_unchecked = true;
        conf.recompile_on_fastmem_failure = true;
        conf.memory_callbacks_access_registers = false;  // (what may be saved)
        conf.enable_cycle_counting = false;
        conf.shared_translations = true;
        conf.max_side_exits = 3;
        conf.side_exits_forward_only = true;
        conf.persist_svc_lo = 0;
        conf.persist_svc_hi = ~u64(0);
        conf.image_area_size = 64 << 20;
        conf.code_cache_size = 64 << 20;
        shared = A64::Jit::MakeSharedCode(conf);
        jit.emplace(conf, shared);
        env.jit = &*jit;
        u64 area = 0, pool_end = 0;
        A64::Jit::ImageAreaLayout(*shared, area, pool_begin, pool_end);
    }

    bool Begin(u64 size = kRegion, u64 pool = 0x10000) { return A64::Jit::BeginImageRegion(*shared, 0, size, pool_begin, pool); }

    void Translate(size_t step) {
        std::vector<u64> successors;
        REQUIRE(jit->PretranslateCollect(kCode + step * 24, successors));
    }

    std::array<u64, 4> Run() {
        for (size_t i = 0; i < 31; i++) {
            jit->SetRegister(i, 0);
        }
        jit->SetRegister(1, reinterpret_cast<u64>(kData.data()));
        jit->SetVector(0, {u64{0x8000'0000'0000'0001}, 0});
        jit->SetPC(kCode);
        jit->Run();
        jit->ClearHalt();
        return {jit->GetRegister(0), jit->GetRegister(2), jit->GetRegister(3), jit->GetRegister(4)};
    }
};

using File = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;

File Save(Process& builder) {
    File file{std::tmpfile(), &std::fclose};
    REQUIRE(file);
    REQUIRE(A64::Jit::SaveImageRegion(*builder.shared, file.get(), kKey, 1) > 0);
    REQUIRE(std::fflush(file.get()) == 0);
    A64::Jit::EndImageRegion(*builder.shared);
    return file;
}

size_t Extend(Process& builder, const File& file, u64 build = 1) {
    return A64::Jit::ExtendImageRegion(*builder.shared, fileno(file.get()), 0, kKey, build);
}

size_t Load(Process& process, const File& file) {
    const size_t blocks = A64::Jit::LoadImageRegion(*process.shared, fileno(file.get()), 0, kKey, 1);
    A64::Jit::ActivateCachedRange(*process.shared, kCode, kCode + process.env.code.size() * 4);
    process.env.translated = 0;
    return blocks;
}

std::vector<u8> Bytes(const File& file) {
    struct stat st;
    REQUIRE(fstat(fileno(file.get()), &st) == 0);
    std::vector<u8> bytes(static_cast<size_t>(st.st_size));
    REQUIRE(pread(fileno(file.get()), bytes.data(), bytes.size(), 0) == static_cast<ssize_t>(bytes.size()));
    return bytes;
}

// The numbers of blocks, finished links, fastmem classes, fastmem sites, markers, restarts and open links in the header
std::array<u64, 7> Counts(const File& file) {
    std::array<u64, 7> counts;
    REQUIRE(pread(fileno(file.get()), counts.data(), sizeof counts, 128) == static_cast<ssize_t>(sizeof counts));
    return counts;
}

// The blocks of every third step first, then the others, in parts
File Whole() {
    Process builder;
    REQUIRE(builder.Begin());
    for (size_t part = 0; part < 3; part++) {
        for (size_t step = part; step <= kSteps; step += 3) {
            builder.Translate(step);
        }
    }
    return Save(builder);
}

File Part(const File* before, size_t part, bool same_builder = false) {
    Process builder;
    for (int round = 0; round < (same_builder ? 2 : 1); round++) {
        REQUIRE(builder.Begin());
        if (before) {
            REQUIRE(Extend(builder, *before) > 0);
        }
        if (round == 0 && same_builder) {
            A64::Jit::EndImageRegion(*builder.shared);
        }
    }
    for (size_t step = part; step <= kSteps; step += 3) {
        builder.Translate(step);
    }
    return Save(builder);
}

}  // namespace

TEST_CASE("Extended image region: the same blocks and results as a file made at once", "[a64][image_region]") {
    const auto expected = Process{}.Run();
    const File whole = Whole();
    const File first = Part(nullptr, 0);
    const File second = Part(&first, 1);
    const File third = Part(&second, 2, true);

    Process at_once;
    const size_t blocks = Load(at_once, whole);
    REQUIRE(blocks == kSteps + 1);
    REQUIRE(at_once.Run() == expected);
    REQUIRE(at_once.env.translated == 0);

    for (const auto* file : {&first, &second}) {
        Process process;
        REQUIRE(Load(process, *file) > 0);
        REQUIRE(process.Run() == expected);
        REQUIRE(process.env.translated > 0);
    }
    Process process;
    REQUIRE(Load(process, third) == blocks);
    REQUIRE(process.Run() == expected);
    REQUIRE(process.env.translated == 0);

    // As many jumps are finished, and as many left open, as in the file made at once.
    REQUIRE(Counts(third) == Counts(whole));
    REQUIRE(Counts(third)[1] > kSteps - 5);
    REQUIRE(Counts(first)[1] < Counts(second)[1]);
}

TEST_CASE("Extended image region: nothing new gives the same file", "[a64][image_region]") {
    const File whole = Whole();
    Process builder;
    REQUIRE(builder.Begin());
    REQUIRE(Extend(builder, whole) == kSteps + 1);
    std::vector<u64> successors;
    REQUIRE(!builder.jit->PretranslateCollect(kCode + 5 * 24, successors));  // it is there already
    const bool same = Bytes(Save(builder)) == Bytes(whole);
    REQUIRE(same);
}

TEST_CASE("Extended image region: a file that does not fit is refused, and the region can be made anew", "[a64][image_region]") {
    const File whole = Whole();
    Process builder;
    REQUIRE(Extend(builder, whole) == 0);  // no region
    REQUIRE(builder.Begin());
    REQUIRE(Extend(builder, whole, 2) == 0);
    File cut{std::tmpfile(), &std::fclose};
    const auto bytes = Bytes(whole);
    REQUIRE(std::fwrite(bytes.data(), 1, bytes.size() - 1, cut.get()) == bytes.size() - 1);
    REQUIRE(std::fflush(cut.get()) == 0);
    REQUIRE(Extend(builder, cut) == 0);
    // A block and a link outside of the code
    const File first = Part(nullptr, 0);
    const auto counts = Counts(first);
    const size_t links = 8 + 16 + 21 * 8 + counts[0] * 24;
    for (const size_t field : {links - counts[0] * 24 + 8, links + 8}) {
        CAPTURE(field);
        auto damaged = Bytes(first);
        const u32 outside = 0xFFFFFFF0;
        std::memcpy(&damaged[field], &outside, sizeof outside);
        const File file{std::tmpfile(), &std::fclose};
        REQUIRE(std::fwrite(damaged.data(), 1, damaged.size(), file.get()) == damaged.size());
        REQUIRE(std::fflush(file.get()) == 0);
        REQUIRE(Extend(builder, file) == 0);
    }
    A64::Jit::EndImageRegion(*builder.shared);
    REQUIRE(builder.Begin(kRegion, 16));
    const size_t taken = Extend(builder, whole);  // the constants need more than one slot, or none
    A64::Jit::EndImageRegion(*builder.shared);
    REQUIRE((taken == 0 || taken == kSteps + 1));

    REQUIRE(builder.Begin());
    for (size_t part = 0; part < 3; part++) {
        for (size_t step = part; step <= kSteps; step += 3) {
            builder.Translate(step);
        }
    }
    REQUIRE(Extend(builder, whole) == 0);  // not empty any more
    const bool same = Bytes(Save(builder)) == bytes;
    REQUIRE(same);
}

TEST_CASE("Image region: after a reset another file takes the place of the loaded one", "[a64][image_region]") {
    const auto expected = Process{}.Run();
    const File first = Part(nullptr, 0);
    const File second = Part(&first, 1);
    Process process;
    REQUIRE(Load(process, first) > 0);
    REQUIRE(process.Run() == expected);
    A64::Jit::ResetCode(*process.shared);
    REQUIRE(Load(process, second) > 0);
    REQUIRE(process.Run() == expected);
    REQUIRE(process.env.translated > 0);

    // Saving goes through the sites of all loaded blocks: those of the first file are gone.
    const File cache{std::tmpfile(), &std::fclose};
    const u64 end = kCode + process.env.code.size() * 4;
    REQUIRE(A64::Jit::SaveImageCache(*process.shared, cache.get(), kKey, 1, {{kCode, end}}) > 0);
    REQUIRE(std::fflush(cache.get()) == 0);

    // The same for the blocks of an image cache: it can be loaded again after a reset.
    for (int round = 0; round < 2; round++) {
        A64::Jit::ResetCode(*process.shared);
        const auto bytes = Bytes(cache);
        REQUIRE(A64::Jit::LoadImageCache(*process.shared, bytes.data(), bytes.size(), kKey, 1) > 0);
        REQUIRE(Load(process, second) > 0);
        REQUIRE(process.Run() == expected);
        REQUIRE(process.env.translated == 0);
    }
}

TEST_CASE("Image region: how many blocks of a list a file has", "[a64][image_region]") {
    const File first = Part(nullptr, 0);
    std::vector<u64> blocks;
    for (size_t step = 0; step <= kSteps; step++) {
        blocks.push_back(kCode + step * 24);
    }
    const auto count = [&](const File& file, u64 build) {
        return A64::Jit::CountInImageRegion(fileno(file.get()), 0, kKey, build, blocks);
    };
    REQUIRE(count(first, 1) == kSteps / 3 + 1);
    REQUIRE(count(first, 2) == 0);
    REQUIRE(count(Whole(), 1) == kSteps + 1);
    blocks = {kCode + 4, kCode + 24 * 3, kCode + 24 * 3, kCode + 24 * 4, ~u64{0} >> 8};
    REQUIRE(count(first, 1) == 2);
}
