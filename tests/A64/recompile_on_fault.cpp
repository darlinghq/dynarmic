/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

// Accesses that fault are translated again to use the callbacks (UserConfig::recompile_on_fastmem_failure), also when their
// block was not translated by this cache but loaded.

#include <cstdio>
#include <memory>
#include <optional>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

#include <catch2/catch_test_macros.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;

namespace {

constexpr u64 kCode = 0x10000;
constexpr u64 kFromCallback = 0x1111, kFromMemory = 0;
constexpr size_t kBlocks = 3000;
constexpr u8 kKey[16]{1, 2, 3};

struct Env final : A64::UserCallbacks {
    A64::Jit* jit = nullptr;
    const std::vector<u32>* code = nullptr;
    size_t calls = 0;
    bool done = false;

    std::optional<u32> MemoryReadCode(u64 pc) override {
        const u64 i = (pc - kCode) / 4;
        return i < code->size() ? std::optional{(*code)[i]} : std::nullopt;
    }
    u8 MemoryRead8(u64) override { return calls++, 0; }
    u16 MemoryRead16(u64) override { return calls++, 0; }
    u32 MemoryRead32(u64) override { return calls++, 0; }
    u64 MemoryRead64(u64) override { return calls++, kFromCallback; }
    A64::Vector MemoryRead128(u64) override { return calls++, A64::Vector{}; }
    void MemoryWrite8(u64, u8) override { calls++; }
    void MemoryWrite16(u64, u16) override { calls++; }
    void MemoryWrite32(u64, u32) override { calls++; }
    void MemoryWrite64(u64, u64) override { calls++; }
    void MemoryWrite128(u64, A64::Vector) override { calls++; }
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

// Blocks of three loads each: x4 = [x1], x5 = [x2], x6 = [x3].
std::vector<u32> Code() {
    std::vector<u32> code;
    for (size_t b = 0; b < kBlocks; b++) {
        code.insert(code.end(), {0xF9400024, 0xF9400045, 0xF9400066, 0xD4000001});  // svc #0
    }
    return code;
}

u64 Block(size_t i) { return kCode + i * 16; }

struct Process {
    Env env;
    ExclusiveMonitor monitor{1};
    A64::UserConfig conf{&env};
    std::shared_ptr<A64::Jit::SharedCode> shared;
    std::optional<A64::Jit> jit;

    explicit Process(const std::vector<u32>& code) {
        env.code = &code;
        conf.global_monitor = &monitor;
        conf.fastmem_pointer = 0;
        conf.fastmem_address_space_bits = 47;
        conf.silently_mirror_fastmem = false;
        conf.fastmem_unchecked = true;
        conf.recompile_on_fastmem_failure = true;
        conf.check_halt_on_memory_access = true;
        conf.enable_cycle_counting = false;
        conf.shared_translations = true;
        conf.memory_callbacks_access_registers = false;  // (what may be saved)
        conf.persist_svc_lo = 0;
        conf.persist_svc_hi = ~u64(0);
        conf.image_area_size = 64 << 20;
        shared = A64::Jit::MakeSharedCode(conf);
        jit.emplace(conf, shared);
        env.jit = &*jit;
    }
};

// Pages that can be made accessible.
struct Page {
    const size_t size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    void* const p = mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ~Page() { munmap(p, size); }
    void Allow(bool allow) { REQUIRE(mprotect(p, size, allow ? PROT_READ | PROT_WRITE : PROT_NONE) == 0); }
    u64 Address() const { return reinterpret_cast<u64>(p); }
};

// Runs a block whose second load alone faults, then again with all the memory accessible: only the load that faulted uses
// the callback then.
void CheckRecompiled(Process& process, u64 block) {
    CAPTURE(block);
    Page readable, faulting;
    readable.Allow(true);
    auto& [env, monitor, conf, shared, jit] = process;
    const auto run = [&] {
        jit->SetRegister(1, readable.Address());
        jit->SetRegister(2, faulting.Address());
        jit->SetRegister(3, readable.Address() + 8);
        jit->SetPC(block);
        env.done = false;
        env.calls = 0;
        while (!env.done) {
            jit->Run();
        }
    };
    run();
    REQUIRE(env.calls == 1);
    REQUIRE(jit->GetRegister(4) == kFromMemory);
    REQUIRE(jit->GetRegister(5) == kFromCallback);
    REQUIRE(jit->GetRegister(6) == kFromMemory);
    faulting.Allow(true);
    run();
    REQUIRE(env.calls == 1);
    REQUIRE(jit->GetRegister(4) == kFromMemory);
    REQUIRE(jit->GetRegister(5) == kFromCallback);
    REQUIRE(jit->GetRegister(6) == kFromMemory);
}

void Pretranslate(Process& process) {
    std::vector<u64> successors;
    for (size_t b = 0; b < kBlocks; b++) {
        REQUIRE(process.jit->PretranslateCollect(Block(b), successors));
    }
}

using File = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;

}  // namespace

TEST_CASE("Recompile on a fault: translated blocks", "[a64][recompile-on-fault]") {
    const auto code = Code();
    Process process{code};
    Pretranslate(process);
    for (const size_t b : {size_t{0}, size_t{1}, kBlocks / 2, kBlocks - 1}) {
        CheckRecompiled(process, Block(b));
    }
    A64::Jit::DropLiveTranslations(*process.shared);
    Pretranslate(process);
    CheckRecompiled(process, Block(7));
    process.jit->ClearCache();
    CheckRecompiled(process, Block(9));
}

TEST_CASE("Recompile on a fault: blocks of an image cache", "[a64][recompile-on-fault]") {
    const auto code = Code();
    const std::vector<std::pair<u64, u64>> ranges{{kCode, kCode + code.size() * 4}};
    std::vector<u8> data;
    for (int generation = 0; generation < 2; generation++) {  // the second file is made of loaded blocks
        CAPTURE(generation);
        Process process{code};
        if (generation == 0) {
            Pretranslate(process);
        } else {
            REQUIRE(A64::Jit::LoadImageCache(*process.shared, data.data(), data.size(), kKey, 1) == kBlocks);
        }
        const File f{std::tmpfile(), &std::fclose};
        const size_t size = A64::Jit::SaveImageCache(*process.shared, f.get(), kKey, 1, ranges);
        REQUIRE(size > 0);
        std::rewind(f.get());
        data.resize(size);
        REQUIRE(std::fread(data.data(), 1, size, f.get()) == size);

        Process loaded{code};
        REQUIRE(A64::Jit::LoadImageCache(*loaded.shared, data.data(), data.size(), kKey, 1) == kBlocks);
        REQUIRE(A64::Jit::ActivateCachedRange(*loaded.shared, ranges[0].first, ranges[0].second) == kBlocks);
        for (const size_t b : {size_t{0}, size_t{1}, kBlocks / 2, kBlocks - 1}) {
            CheckRecompiled(loaded, Block(b));
        }
    }
}

TEST_CASE("Recompile on a fault: blocks of an image region", "[a64][recompile-on-fault]") {
    const auto code = Code();
    const File f{std::tmpfile(), &std::fclose};
    {
        Process builder{code};
        u64 area = 0, pool_begin = 0, pool_end = 0;
        A64::Jit::ImageAreaLayout(*builder.shared, area, pool_begin, pool_end);
        REQUIRE(area >= 8 << 20);
        REQUIRE(A64::Jit::BeginImageRegion(*builder.shared, 0, 8 << 20, pool_begin, 0x10000));
        Pretranslate(builder);
        REQUIRE(A64::Jit::SaveImageRegion(*builder.shared, f.get(), kKey, 1) > 0);
        REQUIRE(std::fflush(f.get()) == 0);
        A64::Jit::EndImageRegion(*builder.shared);
        CheckRecompiled(builder, Block(3));
    }
    Process process{code};
    CheckRecompiled(process, Block(5));
    REQUIRE(A64::Jit::LoadImageRegion(*process.shared, fileno(f.get()), 0, kKey, 1) == kBlocks);
    REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, kCode + code.size() * 4) > 0);
    for (const size_t b : {size_t{0}, size_t{1}, kBlocks / 2, kBlocks - 1}) {
        CheckRecompiled(process, Block(b));
    }
}

TEST_CASE("Recompile on a fault: blocks of an image region that was extended", "[a64][recompile-on-fault]") {
    const auto code = Code();
    File f{std::tmpfile(), &std::fclose};
    for (size_t part = 0; part < 3; part++) {
        Process builder{code};
        u64 area = 0, pool_begin = 0, pool_end = 0;
        A64::Jit::ImageAreaLayout(*builder.shared, area, pool_begin, pool_end);
        REQUIRE(A64::Jit::BeginImageRegion(*builder.shared, 0, 8 << 20, pool_begin, 0x10000));
        REQUIRE((part == 0 || A64::Jit::ExtendImageRegion(*builder.shared, fileno(f.get()), 0, kKey, 1) > 0));
        std::vector<u64> successors;
        for (size_t b = part; b < kBlocks; b += 3) {
            REQUIRE(builder.jit->PretranslateCollect(Block(b), successors));
        }
        File next{std::tmpfile(), &std::fclose};
        REQUIRE(A64::Jit::SaveImageRegion(*builder.shared, next.get(), kKey, 1) > 0);
        REQUIRE(std::fflush(next.get()) == 0);
        A64::Jit::EndImageRegion(*builder.shared);
        f = std::move(next);
    }
    Process process{code};
    REQUIRE(A64::Jit::LoadImageRegion(*process.shared, fileno(f.get()), 0, kKey, 1) == kBlocks);
    REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, kCode + code.size() * 4) > 0);
    for (const size_t b : {size_t{0}, size_t{1}, size_t{2}, kBlocks / 2, kBlocks - 1}) {
        CheckRecompiled(process, Block(b));
    }
}
