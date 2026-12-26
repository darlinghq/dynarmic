/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

// The table that indirect jumps look their target up in starts small and grows with the number of targets.

#include <array>
#include <atomic>
#include <memory>
#include <optional>
#include <random>
#include <thread>
#include <unordered_map>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;

namespace {

constexpr u64 kCode = 0x10000;
constexpr u64 kBlockSize = 16;
constexpr u32 kSvc = 0xD4000001;

// Block i: add x1, x1, #n; add x9, x9, #16; br x9. The last one: svc #0.
struct Code {
    std::unique_ptr<std::atomic<u32>[]> words;
    size_t blocks;

    explicit Code(size_t n) : words(new std::atomic<u32>[n * 4 + 4]), blocks(n) {
        for (size_t b = 0; b < n; b++) {
            SetAddend(b, 1);
            words[b * 4 + 1] = 0x91004129;
            words[b * 4 + 2] = 0xD61F0120;
            words[b * 4 + 3] = kSvc;
        }
        words[n * 4] = kSvc;
    }
    void SetAddend(size_t b, u32 addend) { words[b * 4] = 0x91000021 | addend << 10; }
    u64 Address(size_t b) const { return kCode + b * kBlockSize; }
    u64 Size() const { return blocks * kBlockSize + 4; }
};

// One object for all threads: the translated code, which they share, calls it.
struct Env final : A64::UserCallbacks {
    static inline thread_local A64::Jit* jit = nullptr;  // the one this thread runs
    static inline thread_local bool done = false;
    static inline thread_local u64 exception_pc = ~u64(1);
    const Code* code = nullptr;
    const std::unordered_map<u64, u32>* scattered = nullptr;  // in place of code

    std::optional<u32> MemoryReadCode(u64 pc) override {
        if (scattered) {
            const auto it = scattered->find(pc);
            return it != scattered->end() ? std::optional{it->second} : std::nullopt;
        }
        return pc >= kCode && pc < kCode + code->Size() ? std::optional{code->words[(pc - kCode) / 4].load()} : std::nullopt;
    }
    u8 MemoryRead8(u64) override { return 0; }
    u16 MemoryRead16(u64) override { return 0; }
    u32 MemoryRead32(u64) override { return 0; }
    u64 MemoryRead64(u64) override { return 0; }
    A64::Vector MemoryRead128(u64) override { return {}; }
    void MemoryWrite8(u64, u8) override {}
    void MemoryWrite16(u64, u16) override {}
    void MemoryWrite32(u64, u32) override {}
    void MemoryWrite64(u64, u64) override {}
    void MemoryWrite128(u64, A64::Vector) override {}
    void InterpreterFallback(u64, size_t) override {}
    void CallSVC(u32) override {
        done = true;
        jit->HaltExecution();
    }
    void ExceptionRaised(u64 pc, A64::Exception) override {
        exception_pc = pc;
        done = true;
        jit->HaltExecution();
    }
    void AddTicks(u64) override {}
    u64 GetTicksRemaining() override { return ~u64(0); }
    u64 GetCNTPCT() override { return 0; }
};

struct Cpu {
    std::optional<A64::Jit> jit;

    // The sum of the addends of the blocks from `first` on.
    u64 Run(const Code& code, size_t first) {
        return RunAt(code.Address(first));
    }
    u64 RunAt(u64 address) {
        jit->SetRegister(1, 0);
        jit->SetRegister(9, address);
        jit->SetPC(address);
        Env::jit = &*jit;
        Env::done = false;
        while (!Env::done) {
            jit->Run();
        }
        return jit->GetRegister(1);
    }
};

struct Machine {
    static constexpr size_t kCpus = 4;
    Code code;
    Env env;
    ExclusiveMonitor monitor{kCpus};
    std::array<Cpu, kCpus> cpus;
    std::shared_ptr<A64::Jit::SharedCode> shared;

    explicit Machine(size_t blocks) : code(blocks) {
        env.code = &code;
        for (size_t i = 0; i < kCpus; i++) {
            A64::UserConfig conf{&env};
            conf.global_monitor = &monitor;
            conf.processor_id = i;
            conf.enable_cycle_counting = false;
            conf.shared_translations = true;
            if (i == 0) {
                shared = A64::Jit::MakeSharedCode(conf);
            }
            cpus[i].jit.emplace(conf, shared);
        }
    }
    size_t Entries() const { return A64::Jit::GetSharedStats(*shared).fast_dispatch_entries; }
};

}  // namespace

TEST_CASE("Dispatch table: grows with the blocks looked up", "[a64][dispatch-table]") {
    constexpr size_t kBlocks = 200000;
    Machine machine{kBlocks};
    auto& cpu = machine.cpus[0];
    const size_t first = machine.Entries();
    REQUIRE(first <= 0x4000);

    size_t entries = first;
    for (size_t blocks = 1000; blocks <= kBlocks; blocks = blocks * 3 / 2) {
        CAPTURE(blocks);
        REQUIRE(cpu.Run(machine.code, kBlocks - blocks) == blocks);
        REQUIRE(cpu.Run(machine.code, kBlocks - blocks) == blocks);
        if (blocks == 1000) {
            REQUIRE(machine.Entries() == first);  // few blocks: it stays small
        }
        REQUIRE(machine.Entries() >= entries);
        entries = machine.Entries();

        // Blocks whose code changes are not found any more, wherever growing has put them.
        for (size_t b = kBlocks - blocks; b < kBlocks; b += blocks / 100) {
            machine.code.SetAddend(b, 3);
            cpu.jit->InvalidateCacheRange(machine.code.Address(b), 4);
        }
        const size_t changed = (blocks + blocks / 100 - 1) / (blocks / 100);
        REQUIRE(cpu.Run(machine.code, kBlocks - blocks) == blocks + 2 * changed);
        for (size_t b = kBlocks - blocks; b < kBlocks; b += blocks / 100) {
            machine.code.SetAddend(b, 1);
            cpu.jit->InvalidateCacheRange(machine.code.Address(b), 4);
        }
    }
    REQUIRE(entries == 0x40000);

    cpu.jit->ClearCache();
    REQUIRE(cpu.Run(machine.code, kBlocks - 5000) == 5000);
}

TEST_CASE("Dispatch table: grows while other threads look up", "[a64][dispatch-table]") {
    constexpr size_t kBlocks = 60000;
    for (int round = 0; round < 3; round++) {
        Machine machine{kBlocks};
        std::atomic<size_t> wrong{0};
        std::vector<std::thread> threads;
        for (size_t t = 0; t < Machine::kCpus; t++) {
            threads.emplace_back([&, t] {
                for (size_t blocks = 2000 + t * 100; blocks <= kBlocks; blocks = blocks * 4 / 3) {
                    for (int again = 0; again < 3; again++) {
                        wrong += machine.cpus[t].Run(machine.code, kBlocks - blocks) != blocks;
                    }
                }
            });
        }
        for (auto& t : threads) {
            t.join();
        }
        REQUIRE(wrong == 0);
        REQUIRE(machine.Entries() > 0x4000);
    }
}

// Only with X86SIM_A64_PROFILE=1, which counts the dispatcher's misses.
TEST_CASE("Dispatch table: blocks that share an entry do not miss forever", "[a64][shared-profile]") {
    // Small sets of blocks that jump to each other, over 256 MB: the hash gives no two neighbours the same entry.
    constexpr size_t kSets = 200, kSet = 60, kRuns = 500;
    Machine machine{1};
    std::unordered_map<u64, u32> words;
    std::mt19937 rng{1};
    std::vector<u64> blocks;
    while (blocks.size() < kSets * kSet) {
        const u64 address = 0x1000'0000 + (rng() & 0x0FFF'FFF0);
        if (words.emplace(address, kSvc).second) {
            blocks.push_back(address);
        }
    }
    for (size_t i = 0; i < blocks.size(); i++) {
        if (i % kSet != kSet - 1) {
            const u32 next = static_cast<u32>(blocks[i + 1]);
            words[blocks[i]] = 0x91000421;                                  // add x1, x1, #1
            words[blocks[i] + 4] = 0xD2800009 | (next & 0xFFFF) << 5;       // movz x9, #next[15:0]
            words[blocks[i] + 8] = 0xF2A00009 | (next >> 16) << 5;          // movk x9, #next[31:16], lsl #16
            words[blocks[i] + 12] = 0xD61F0120;                             // br x9
        }
    }
    machine.env.scattered = &words;
    auto& cpu = machine.cpus[0];
    for (size_t set = 0; set < kSets; set++) {
        for (size_t run = 0; run < kRuns; run++) {
            REQUIRE(cpu.RunAt(blocks[set * kSet]) == kSet - 1);
        }
    }
    // Two misses for the first runs of each block, and a few for each pair that shares an entry; not one in every run.
    REQUIRE(A64::Jit::GetSharedStats(*machine.shared).thunk < blocks.size() * 21 / 10);
}

// Pairs of blocks with one place in the small table: the entry changes all the time, while threads read it.
TEST_CASE("Dispatch table: threads replace each other's entries", "[a64][dispatch-table]") {
    constexpr size_t kChain = 64, kChains = 8;
    constexpr u64 kBase = 0x4000'0000;
    // The place is ((pc ^ (pc >> 21)) >> 2) % 32768: bit 25 + n of the PC and bit 4 + n make up for each other.
    const auto address = [](size_t chain, size_t i) { return (kBase + i * 16) ^ (u64(chain) << 25) ^ (u64(chain) << 4); };
    std::unordered_map<u64, u32> words;
    for (size_t chain = 0; chain < kChains; chain++) {
        for (size_t i = 0; i < kChain; i++) {
            const u64 at = address(chain, i);
            if (i == kChain - 1) {
                words[at] = kSvc;
                continue;
            }
            const u32 next = static_cast<u32>(address(chain, i + 1));
            words[at] = 0x91000021 | u32(chain * 100 + 1) << 10;     // add x1, x1, #n
            words[at + 4] = 0xD2800009 | (next & 0xFFFF) << 5;       // movz x9, #next[15:0]
            words[at + 8] = 0xF2A00009 | (next >> 16) << 5;          // movk x9, #next[31:16], lsl #16
            words[at + 12] = 0xD61F0120;                             // br x9
        }
    }
    Machine machine{1};
    machine.env.scattered = &words;
    std::atomic<bool> stop{false};
    std::atomic<size_t> wrong{0};
    std::vector<std::thread> threads;
    for (size_t t = 1; t < Machine::kCpus; t++) {
        threads.emplace_back([&, t] {
            std::mt19937 rng{static_cast<u32>(t)};
            for (int run = 0; run < 100000; run++) {
                const size_t chain = rng() % kChains, first = rng() % kChain;
                wrong += machine.cpus[t].RunAt(address(chain, first)) != (kChain - 1 - first) * (chain * 100 + 1);
            }
        });
    }
    std::thread invalidator{[&] {
        std::mt19937 rng{99};
        // Shared code is never freed, so not until the cache is full.
        for (int k = 0; !stop && A64::Jit::SpaceRemaining(*machine.shared) > 16 * 1024 * 1024; k++) {
            if (k % 2000 == 1999) {
                machine.cpus[0].jit->ClearCache();
            } else {
                machine.cpus[0].jit->InvalidateCacheRange(address(rng() % kChains, rng() % kChain), 4);
            }
            std::this_thread::yield();
        }
    }};
    for (auto& t : threads) {
        t.join();
    }
    stop = true;
    invalidator.join();
    REQUIRE(wrong == 0);
}

TEST_CASE("Dispatch table: branches to where no code can be", "[a64][dispatch-table]") {
    // An empty entry is for none of them, neither in a table that was never written nor after blocks are gone from it.
    std::unordered_map<u64, u32> words{{kCode, 0xD61F0120}};  // br x9
    Machine machine{1};
    machine.env.scattered = &words;
    auto& cpu = machine.cpus[0];
    for (const bool filled : {false, true}) {
        CAPTURE(filled);
        for (const u64 target : {u64(0), u64(4), u64(8), ~u64(0) & ~u64(3), u64(0x7FFF'FFFF'FFFC), u64(kCode - 4)}) {
            CAPTURE(target);
            for (int run = 0; run < 3; run++) {
                cpu.jit->SetRegister(9, target);
                cpu.jit->SetPC(kCode);
                Env::jit = &*cpu.jit;
                Env::done = false;
                Env::exception_pc = 1;
                while (!Env::done) {
                    cpu.jit->Run();
                }
                REQUIRE((Env::exception_pc << 8 | 0xFF) == (target << 8 | 0xFF));
                if (filled) {
                    cpu.jit->InvalidateCacheRange(target, 4);
                }
            }
        }
        cpu.jit->ClearCache();
    }
}
