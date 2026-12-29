/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

// Image regions (A64::Jit::LoadImageRegion): the jumps between a region's blocks are finished in its file. Running the
// blocks writes nothing into the mapped code, and a block that nobody has looked up goes out of use like any other one.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <catch2/catch_test_macros.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;

namespace {

constexpr u64 kCode = 0x10000;
constexpr u8 kKey[16]{3, 1, 4};

constexpr u32 Add(u32 reg, u32 value) {  // add xR, xR, #value
    return 0x91000000 | value << 10 | reg << 5 | reg;
}

// Each line is a block, except that the call ends the third one.
const std::vector<u32> kProgram{
    Add(0, 1), 0x14000001,  // 0: b 2
    Add(1, 1), 0x14000001,  // 2: b 4
    Add(2, 1), 0x94000004,  // 4: bl 9
    Add(3, 1), 0x14000001,  // 6: b 8
    0xD4000001,             // 8: svc #0
    Add(4, 1), 0xD65F03C0,  // 9: ret
};
constexpr size_t kBlocks = 6;
constexpr size_t kStarts[kBlocks]{0, 2, 4, 6, 8, 9};

// Blocks that are left in the middle, by each kind of condition. All of them hold; the svc after each is never reached.
const std::vector<u32> kExits{
    Add(0, 1), 0xB400005F, 0xD4000001,              // 0: cbz xzr, 3
    Add(1, 1), 0x3618005F, 0xD4000001,              // 3: tbz wzr, #3, 6
    Add(2, 1), 0xEB1F03FF, 0x54000040, 0xD4000001,  // 6: cmp xzr, xzr; b.eq 10
    Add(3, 1), 0xB5000040, 0xD4000001,              // 10: cbnz x0, 13
    0xD4000001,                                     // 13: svc #0
};

struct Env final : A64::UserCallbacks {
    A64::Jit* jit = nullptr;
    std::vector<u32> code = kProgram;

    std::optional<u32> MemoryReadCode(u64 pc) override {
        const u64 i = (pc - kCode) / 4;
        return i < code.size() ? std::optional{__atomic_load_n(&code[i], __ATOMIC_ACQUIRE)} : std::nullopt;
    }
    u8 MemoryRead8(u64) override { return 0; }
    u16 MemoryRead16(u64) override { return 0; }
    u32 MemoryRead32(u64) override { return 0; }
    u64 MemoryRead64(u64) override { return 0; }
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

    Process() {
        conf.global_monitor = &monitor;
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
    }

    std::array<u64, 5> Run() {
        for (size_t i = 0; i < 31; i++) {
            jit->SetRegister(i, 0);
        }
        jit->SetPC(kCode);
        jit->Run();
        jit->ClearHalt();
        return {jit->GetRegister(0), jit->GetRegister(1), jit->GetRegister(2), jit->GetRegister(3), jit->GetRegister(4)};
    }
};

using File = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;
using Result = std::array<u64, 5>;

File MakeRegion(const std::vector<u32>& program = kProgram, const std::vector<size_t>& starts = {std::begin(kStarts), std::end(kStarts)}) {
    File file{std::tmpfile(), &std::fclose};
    REQUIRE(file);
    Process builder;
    builder.env.code = program;
    u64 area = 0, pool_begin = 0, pool_end = 0;
    A64::Jit::ImageAreaLayout(*builder.shared, area, pool_begin, pool_end);
    REQUIRE(A64::Jit::BeginImageRegion(*builder.shared, 0, 8 << 20, pool_begin, 0x10000));
    for (const size_t start : starts) {
        std::vector<u64> successors;
        REQUIRE(builder.jit->PretranslateCollect(kCode + start * 4, successors));
    }
    REQUIRE(A64::Jit::SaveImageRegion(*builder.shared, file.get(), kKey, 1) > 0);
    REQUIRE(std::fflush(file.get()) == 0);
    A64::Jit::EndImageRegion(*builder.shared);
    return file;
}

void Load(Process& process, const File& file) {
    REQUIRE(A64::Jit::LoadImageRegion(*process.shared, fileno(file.get()), 0, kKey, 1) == kBlocks);
}

constexpr u64 At(size_t index) { return kCode + index * 4; }

struct Mapping {
    u64 address = 0;
    size_t copied_kb = 0;  // what this process has a copy of
};

Mapping MappedCode(const File& file) {
    struct stat st;
    REQUIRE(fstat(fileno(file.get()), &st) == 0);
    const File smaps{std::fopen("/proc/self/smaps", "r"), &std::fclose};
    REQUIRE(smaps);
    char line[1024];
    bool ours = false;
    Mapping mapping;
    while (std::fgets(line, sizeof line, smaps.get())) {
        unsigned long long lo, hi, offset, inode;
        char perms[8], device[16];
        size_t kb;
        if (std::sscanf(line, "%llx-%llx %7s %llx %15s %llu", &lo, &hi, perms, &offset, device, &inode) == 6) {
            ours = inode == st.st_ino && perms[2] == 'x';
            if (ours && mapping.address == 0) {
                mapping.address = lo;
            }
        } else if (ours && std::sscanf(line, "Anonymous: %zu kB", &kb) == 1) {
            mapping.copied_kb += kb;
        }
    }
    REQUIRE(mapping.address != 0);
    return mapping;
}

}  // namespace

TEST_CASE("Image region: running its blocks copies no page of it", "[a64][image-region]") {
    const File file = MakeRegion();
    Process process;
    Load(process, file);
    REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, At(kProgram.size())) == kBlocks);
    REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, At(kProgram.size())) == 0);
    for (size_t i = 0; i < 3; i++) {
        REQUIRE(process.Run() == Result{1, 1, 1, 1, 1});
    }
    REQUIRE(MappedCode(file).copied_kb == 0);
    REQUIRE(A64::Jit::ImageCacheGrowth(*process.shared) == 0);  // nothing was translated here
}

TEST_CASE("Image region: the block at a host address", "[a64][image-region]") {
    const File file = MakeRegion();
    Process process;
    Load(process, file);
    struct Block {  // the file's table of blocks, after its header
        u64 desc;
        u32 off, size, guest_bytes, writes_flags_first;
    };
    std::array<Block, kBlocks> blocks;
    REQUIRE(pread(fileno(file.get()), blocks.data(), sizeof blocks, 8 + 16 + 21 * 8) == sizeof blocks);
    const u64 code = MappedCode(file).address;
    size_t found = 0;
    for (u64 off = 0; off < 0x4000; off++) {
        std::optional<u64> expected;
        for (size_t i = 0; i < kBlocks; i++) {
            if (off >= blocks[i].off && off < u64{blocks[i].off} + blocks[i].size) {
                expected = kCode + kStarts[i] * 4;
            }
        }
        found += expected.has_value();
        if (const auto block = process.jit->GuestBlockAtHostAddress(code + off); block != expected) {
            CAPTURE(off, block, expected);
            FAIL("wrong block");
        }
    }
    REQUIRE(found > 0);
}

TEST_CASE("Image region: each block's code changes", "[a64][image-region]") {
    const File file = MakeRegion();
    for (const bool runs_before : {false, true}) {
        for (const size_t changed : {0, 2, 4, 6, 9}) {
            CAPTURE(runs_before, changed);
            Process process;
            Load(process, file);
            REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, At(kProgram.size())) == kBlocks);
            if (runs_before) {
                REQUIRE(process.Run() == Result{1, 1, 1, 1, 1});
            }
            Result expected{1, 1, 1, 1, 1};
            const u32 reg = changed == 9 ? 4 : static_cast<u32>(changed / 2);
            for (const u64 value : {5, 6}) {  // the second time it is a block of the process's own
                process.env.code[changed] = Add(reg, static_cast<u32>(value));
                A64::Jit::InvalidateCacheRange(*process.shared, At(changed), 4);
                expected[reg] = value;
                REQUIRE(process.Run() == expected);
                REQUIRE(process.Run() == expected);
            }
        }
    }
}

TEST_CASE("Image region: only a part of the guest code is mapped", "[a64][image-region]") {
    const File file = MakeRegion();
    // [from, to) is what the file was made from; the rest is something else at first
    for (const auto& [from, to, blocks] : std::vector<std::tuple<size_t, size_t, size_t>>{{0, 4, 2}, {0, 6, 3}, {4, 11, 4}, {2, 5, 1}}) {
        CAPTURE(from, to);
        Process process;
        Load(process, file);
        Result expected{1, 1, 1, 1, 1};
        for (const size_t start : {0, 2, 4, 6, 9}) {
            const size_t end = start + 2;
            if (start < from || end > to) {
                const u32 reg = start == 9 ? 4 : static_cast<u32>(start / 2);
                process.env.code[start] = Add(reg, 7);
                expected[reg] = 7;
            }
        }
        REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, At(from), At(to)) == blocks);
        REQUIRE(process.Run() == expected);
        REQUIRE(process.Run() == expected);
    }
    // The parts one after the other
    Process process;
    Load(process, file);
    size_t blocks = 0;
    for (const auto& [from, to] : std::vector<std::pair<size_t, size_t>>{{4, 6}, {8, 11}, {0, 4}, {6, 8}}) {
        blocks += A64::Jit::ActivateCachedRange(*process.shared, At(from), At(to));
    }
    REQUIRE(blocks == kBlocks);
    REQUIRE(process.Run() == Result{1, 1, 1, 1, 1});
    REQUIRE(A64::Jit::ImageCacheGrowth(*process.shared) == 0);
}

// Eight ranges of mapped code are kept per file. More that lie apart are left out: their blocks are translated here. A
// range that joins two others makes room.
TEST_CASE("Image region: more separate ranges than are kept", "[a64][image-region]") {
    constexpr size_t kSteps = 21;
    std::vector<u32> program;  // step i: add xi, xi, #1; b step i + 1
    std::vector<size_t> starts;
    for (size_t i = 0; i < kSteps; i++) {
        starts.push_back(program.size());
        program.insert(program.end(), {Add(static_cast<u32>(i), 1), 0x14000001});
    }
    starts.push_back(program.size());
    program.push_back(0xD4000001);
    const File file = MakeRegion(program, starts);

    for (const bool runs_between : {false, true}) {
        CAPTURE(runs_between);
        Process process;
        process.env.code = program;
        REQUIRE(A64::Jit::LoadImageRegion(*process.shared, fileno(file.get()), 0, kKey, 1) == starts.size());
        std::vector<u64> expected(kSteps, 1);
        for (size_t i = 1; i < kSteps; i += 2) {  // the odd steps are something else at first
            process.env.code[2 * i] = Add(static_cast<u32>(i), 7);
            expected[i] = 7;
        }
        const auto map = [&](size_t step) { return A64::Jit::ActivateCachedRange(*process.shared, At(2 * step), At(2 * step + 2)); };
        const auto check = [&] {
            process.Run();
            for (size_t i = 0; i < kSteps; i++) {
                CAPTURE(i);
                REQUIRE(process.jit->GetRegister(i) == expected[i]);
            }
        };
        for (size_t i = 0; i < kSteps; i += 2) {
            REQUIRE(map(i) == (i < (runs_between ? 1 : 16) ? 1 : 0));
            if (runs_between) {
                check();
            }
        }
        // Step 1 becomes what the file has: with it, steps 0 to 2 are one range. A step that has run by now is a block of
        // the process's own and stays one.
        process.env.code[2] = Add(1, 1);
        A64::Jit::InvalidateCacheRange(*process.shared, At(2), 8);
        expected[1] = 1;
        REQUIRE(map(1) == (runs_between ? 0 : 1));
        REQUIRE(map(16) == (runs_between ? 0 : 1));
        REQUIRE(map(18) == 0);
        check();
        // A step in the joined range and one in a range of its own change
        for (const size_t i : {2, 16, 18}) {
            process.env.code[2 * i] = Add(static_cast<u32>(i), 5);
            A64::Jit::InvalidateCacheRange(*process.shared, At(2 * i), 4);
            expected[i] = 5;
            check();
        }
    }
}

TEST_CASE("Image region: blocks are discarded", "[a64][image-region]") {
    const File file = MakeRegion();
    for (const bool mapped_before : {false, true}) {
        CAPTURE(mapped_before);
        Process process;
        Load(process, file);
        if (mapped_before) {
            REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, At(kProgram.size())) == kBlocks);
        }
        process.env.code[2] = Add(1, 9);
        A64::Jit::DiscardCachedRange(*process.shared, At(2), At(4));
        if (!mapped_before) {
            REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, At(kProgram.size())) == kBlocks - 1);
        }
        REQUIRE(process.Run() == Result{1, 9, 1, 1, 1});
    }
    Process process;
    Load(process, file);
    process.env.code[2] = Add(1, 9);
    A64::Jit::DiscardCachedRange(*process.shared, kCode, At(kProgram.size()));
    REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, At(kProgram.size())) == 0);
    REQUIRE(process.Run() == Result{1, 9, 1, 1, 1});
}

// A thread runs through the finished jumps while another one replaces the blocks: once the replacing is over, only the
// last code runs.
TEST_CASE("Image region: another thread replaces its blocks", "[a64][image-region]") {
    const File file = MakeRegion();
    for (size_t round = 0; round < 20; round++) {
        Process process;
        Load(process, file);
        REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, At(kProgram.size())) == kBlocks);
        std::atomic<u32> done = 0;
        std::thread other{[&] {
            for (u32 i = 1; i <= 50; i++) {
                for (const size_t start : {9, 6, 4, 2}) {  // the first one, which jumps to the second, stays the file's
                    __atomic_store_n(&process.env.code[start], Add(start == 9 ? 4 : static_cast<u32>(start / 2), i), __ATOMIC_RELEASE);
                    A64::Jit::InvalidateCacheRange(*process.shared, At(start), 4);
                }
                done = i;
            }
        }};
        bool older = false;
        for (u32 seen = 0; seen < 50;) {
            seen = done;
            const Result result = process.Run();
            older |= std::any_of(result.begin() + 1, result.end(), [&](u64 value) { return value < seen; });
        }
        other.join();
        REQUIRE(!older);
        REQUIRE(process.Run() == Result{1, 50, 50, 50, 50});
    }
}

// The same with the conditional jumps by which a block is left in its middle, translated here or from a file: they are linked,
// sent back to their stubs and linked again under a thread that runs through them.
TEST_CASE("Image region: another thread replaces the targets of conditional jumps", "[a64][image-region]") {
    const std::vector<size_t> starts{0, 3, 6, 10, 13};
    const File file = MakeRegion(kExits, starts);
    for (size_t round = 0; round < 40; round++) {
        Process process;
        process.env.code = kExits;
        if (round % 2 == 0) {
            REQUIRE(A64::Jit::LoadImageRegion(*process.shared, fileno(file.get()), 0, kKey, 1) == starts.size());
            REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, At(kExits.size())) == starts.size());
        }
        REQUIRE(process.Run() == Result{1, 1, 1, 1, 0});
        std::atomic<u32> done = 0;
        std::thread other{[&] {
            for (u32 i = 1; i <= 50; i++) {
                for (const u32 reg : {3, 2, 1}) {
                    __atomic_store_n(&process.env.code[starts[reg]], Add(reg, i), __ATOMIC_RELEASE);
                    A64::Jit::InvalidateCacheRange(*process.shared, At(starts[reg]), 4);
                }
                done = i;
            }
        }};
        bool older = false;
        for (u32 seen = 0; seen < 50;) {
            seen = done;
            const Result result = process.Run();
            older |= std::any_of(result.begin() + 1, result.begin() + 4, [&](u64 value) { return value < seen; });
        }
        other.join();
        REQUIRE(!older);
        REQUIRE(process.Run() == Result{1, 50, 50, 50, 0});
    }
}

// Private mappings: what one process takes back, the others keep.
TEST_CASE("Image region: two caches use different parts of one file", "[a64][image-region]") {
    const File file = MakeRegion();
    Process first, second;
    for (Process* const process : {&first, &second}) {
        Load(*process, file);
        REQUIRE(A64::Jit::LoadImageRegion(*process->shared, fileno(file.get()), 0, kKey, 1) == 0);  // once in each
    }
    second.env.code[0] = Add(0, 7);
    first.env.code[9] = Add(4, 8);
    REQUIRE(A64::Jit::ActivateCachedRange(*first.shared, At(0), At(6)) == 3);
    REQUIRE(A64::Jit::ActivateCachedRange(*second.shared, At(4), At(11)) == 4);
    for (size_t i = 0; i < 2; i++) {
        REQUIRE(first.Run() == Result{1, 1, 1, 1, 8});
        REQUIRE(second.Run() == Result{7, 1, 1, 1, 1});
    }
    Process third;
    Load(third, file);
    REQUIRE(A64::Jit::ActivateCachedRange(*third.shared, kCode, At(kProgram.size())) == kBlocks);
    REQUIRE(third.Run() == Result{1, 1, 1, 1, 1});
    REQUIRE(A64::Jit::ImageCacheGrowth(*third.shared) == 0);
}

TEST_CASE("Image region: a forked child replaces a block", "[a64][image-region]") {
    const File file = MakeRegion();
    for (const bool runs_before : {false, true}) {
        CAPTURE(runs_before);
        Process process;
        Load(process, file);
        REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, At(kProgram.size())) == kBlocks);
        if (runs_before) {
            REQUIRE(process.Run() == Result{1, 1, 1, 1, 1});
        }
        const pid_t child = fork();
        REQUIRE(child >= 0);
        if (child == 0) {
            process.env.code[4] = Add(2, 5);
            A64::Jit::InvalidateCacheRange(*process.shared, At(4), 4);
            _exit(process.Run() == Result{1, 1, 5, 1, 1} ? 0 : 1);
        }
        int status = -1;
        REQUIRE(waitpid(child, &status, 0) == child);
        REQUIRE(status == 0);
        REQUIRE(process.Run() == Result{1, 1, 1, 1, 1});
        REQUIRE(MappedCode(file).copied_kb == 0);
    }
}

TEST_CASE("Image region: damaged files", "[a64][image-region]") {
    const File good = MakeRegion();
    struct stat st;
    REQUIRE(fstat(fileno(good.get()), &st) == 0);
    std::vector<u8> data(static_cast<size_t>(st.st_size));
    REQUIRE(pread(fileno(good.get()), data.data(), data.size(), 0) == st.st_size);
    const auto write = [](const std::vector<u8>& bytes) {
        File file{std::tmpfile(), &std::fclose};
        REQUIRE(file);
        REQUIRE(pwrite(fileno(file.get()), bytes.data(), bytes.size(), 0) == static_cast<ssize_t>(bytes.size()));
        return file;
    };
    Process process;
    const auto refused = [&](const std::vector<u8>& bytes) {
        const File file = write(bytes);
        REQUIRE(A64::Jit::LoadImageRegion(*process.shared, fileno(file.get()), 0, kKey, 1) == 0);
    };
    for (const size_t size : {size_t{0}, size_t{100}, size_t{4095}, size_t{4096}, data.size() / 2, data.size() - 1}) {
        CAPTURE(size);
        refused({data.begin(), data.begin() + static_cast<ptrdiff_t>(size)});
    }
    constexpr size_t kHeader = 8 + 16 + 21 * 8;
    for (size_t i = 0; i < kHeader; i++) {
        CAPTURE(i);
        auto bytes = data;
        bytes[i] ^= 0x10;
        refused(bytes);
    }
    // Links to places outside of the code (after the header and the blocks): nothing is written there.
    auto bytes = data;
    const size_t links = kHeader + kBlocks * 24;
    u64 n_links;
    std::memcpy(&n_links, &data[8 + 16 + 14 * 8], sizeof n_links);
    REQUIRE(n_links >= 4);
    REQUIRE(n_links < 20);
    for (size_t i = 0; i < n_links; i++) {
        const u32 site = 0xFFFFFFF0;
        std::memcpy(&bytes[links + i * 16 + 8], &site, sizeof site);
    }
    const File file = write(bytes);
    Load(process, file);
    REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, At(kProgram.size())) == kBlocks);
    A64::Jit::InvalidateCacheRange(*process.shared, kCode, kProgram.size() * 4);
    REQUIRE(process.Run() == Result{1, 1, 1, 1, 1});
}
