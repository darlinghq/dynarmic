/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

// Which orders of loads and stores two or more guest threads can see (UserConfig::fence_before_acquire_loads).

#include <atomic>
#include <cstdlib>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;

namespace {

constexpr u64 kCode = 0x10000;

constexpr u32 kStr = 0xF9000000, kLdr = 0xF9400000;                          // [Xn]
constexpr u32 kStlr = 0xC89FFC00, kStlur = 0xD9000000;                       // [Xn]
constexpr u32 kLdar = 0xC8DFFC00, kLdaxr = 0xC85FFC00, kLdapr = 0xF8BFC000;  // [Xn]
constexpr u32 kLdlar = 0xC8DF7C00, kLdapur = 0xD9400000;                     // [Xn]
constexpr u32 kStllr = 0xC89F7C00, kLdarW = 0x88DFFC00;                      // [Xn]
constexpr u32 kLdadda = 0xF8BF0000;                                          // adds xzr
constexpr u32 kSwpl = 0xF8608000, kLdaddal = 0xF8E00000;                                        // Xs is still to be filled in
constexpr u32 kDmbIsh = 0xD5033BBF;

u32 On(u32 insn, u32 reg, u32 base) { return insn | base << 5 | reg; }

template<typename T>
T& At(u64 address) { return *reinterpret_cast<T*>(address); }

template<typename T>
T Load(u64 address) { return __atomic_load_n(&At<T>(address), __ATOMIC_RELAXED); }

template<typename T>
void Store(u64 address, T value) { __atomic_store_n(&At<T>(address), value, __ATOMIC_RELAXED); }

struct Env final : A64::UserCallbacks {
    A64::Jit* jit = nullptr;
    std::vector<u32> code;
    bool done = false;

    std::optional<u32> MemoryReadCode(u64 pc) override {
        const u64 i = (pc - kCode) / 4;
        return i < code.size() ? std::optional{code[i]} : std::nullopt;
    }
    // the interpreter's accesses
    u8 MemoryRead8(u64 a) override { return Load<u8>(a); }
    u16 MemoryRead16(u64 a) override { return Load<u16>(a); }
    u32 MemoryRead32(u64 a) override { return Load<u32>(a); }
    u64 MemoryRead64(u64 a) override { return Load<u64>(a); }
    A64::Vector MemoryRead128(u64) override { return {}; }
    void MemoryWrite8(u64 a, u8 v) override { Store(a, v); }
    void MemoryWrite16(u64 a, u16 v) override { Store(a, v); }
    void MemoryWrite32(u64 a, u32 v) override { Store(a, v); }
    void MemoryWrite64(u64 a, u64 v) override { Store(a, v); }
    void MemoryWrite128(u64, A64::Vector) override {}
    void InterpreterFallback(u64, size_t) override { std::abort(); }
    void CallSVC(u32) override {
        done = true;
        jit->HaltExecution();
    }
    void ExceptionRaised(u64, A64::Exception) override { std::abort(); }
    void AddTicks(u64) override {}
    u64 GetTicksRemaining() override { return ~u64(0); }
    u64 GetCNTPCT() override { return 0; }
};

struct alignas(128) Word {
    std::atomic<u64> value{0};
};

// Each thread does the same number of rounds. In round k it waits until all have come to it, runs `body`, in which the value
// to store is k in x5, and keeps x10 and x11. x0 and x1: the two shared words.
struct Thread {
    std::vector<u32> body;
    bool interpreted = false;
    std::vector<u64> x10{}, x11{};
};

void RunThreads(std::vector<Thread*> threads, size_t rounds, bool fence_before_acquire_loads) {
    ExclusiveMonitor monitor{threads.size()};
    Word x, y;
    std::vector<Word> arrived(threads.size());
    std::vector<std::thread> hosts;
    for (size_t t = 0; t < threads.size(); t++) {
        hosts.emplace_back([&, t] {
            Thread& thread = *threads[t];
            thread.x10.assign(rounds + 1, 0);
            thread.x11.assign(rounds + 1, 0);
            Env env;
            auto& code = env.code;
            code = {0x910004A5, On(kStr, 5, 20)};  // add x5, x5, #1; str x5, [x20]
            for (u32 other = 1; other < threads.size(); other++) {
                code.push_back(On(kLdr, 7, 20 + other));  // ldr x7, [x20 + other]
                code.push_back(0xEB0500FF);               // cmp x7, x5
                code.push_back(0x54FFFFC3);               // b.lo to the load
            }
            code.insert(code.end(), thread.body.begin(), thread.body.end());
            code.push_back(0xF825784A);                                                          // str x10, [x2, x5, lsl #3]
            code.push_back(0xF825786B);                                                          // str x11, [x3, x5, lsl #3]
            code.push_back(0xEB0600BF);                                                          // cmp x5, x6
            code.push_back(0x54000001 | (static_cast<u32>(-static_cast<s32>(code.size())) & 0x7FFFF) << 5);  // b.ne to the start
            code.push_back(0xD4000001);                                                          // svc #0

            A64::UserConfig conf{&env};
            conf.global_monitor = &monitor;
            conf.processor_id = t;
            conf.fastmem_pointer = 0;
            conf.fastmem_address_space_bits = 47;
            conf.silently_mirror_fastmem = false;
            conf.fastmem_unchecked = true;
            conf.fastmem_exclusive_access = true;
            conf.check_halt_on_memory_access = true;
            conf.enable_cycle_counting = false;
            conf.shared_translations = true;
            conf.code_cache_size = 16 << 20;
            conf.interpret_threshold = thread.interpreted ? ~size_t(0) : 0;
            conf.fence_before_acquire_loads = fence_before_acquire_loads;
            A64::Jit jit{conf, A64::Jit::MakeSharedCode(conf)};
            env.jit = &jit;
            jit.SetPC(kCode);
            jit.SetRegister(0, reinterpret_cast<u64>(&x));
            jit.SetRegister(1, reinterpret_cast<u64>(&y));
            jit.SetRegister(2, reinterpret_cast<u64>(thread.x10.data()));
            jit.SetRegister(3, reinterpret_cast<u64>(thread.x11.data()));
            jit.SetRegister(6, rounds);
            for (size_t i = 0; i < threads.size(); i++) {
                jit.SetRegister(20 + i, reinterpret_cast<u64>(&arrived[(t + i) % threads.size()]));
            }
            while (!env.done) {
                jit.Run();
            }
        });
    }
    for (auto& host : hosts) {
        host.join();
    }
}

size_t Rounds() {
    const char* const rounds = std::getenv("DYNARMIC_LITMUS_ROUNDS");
    return rounds ? std::strtoull(rounds, nullptr, 0) : 200000;
}

// Both threads store to their word and load the other's. How often neither saw the other's store.
size_t StoreBuffering(std::vector<u32> store, std::vector<u32> load, bool fence, bool interpreted = false) {
    const auto body = [&](u32 mine, u32 other) {
        std::vector<u32> code;
        for (const u32 i : store) {
            const bool swap = i == kSwpl;  // stores another register than the one it loads
            code.push_back(i == kDmbIsh ? i : swap ? On(i | 5 << 16, 12, mine) : On(i, 5, mine));
        }
        for (const u32 i : load) code.push_back(i == kDmbIsh ? i : On(i, 10, other));
        return code;
    };
    Thread a{body(0, 1)}, b{body(1, 0), interpreted};
    RunThreads({&a, &b}, Rounds(), fence);
    size_t neither = 0;
    for (size_t k = 1; k < a.x10.size(); k++) {
        neither += a.x10[k] < k && b.x10[k] < k;
    }
    return neither;
}

}  // namespace

TEST_CASE("Memory order: a load-acquire stays behind a store-release", "[a64][memory-order]") {
    for (const bool fence : {false, true}) {
        for (const bool interpreted : {false, true}) {
            for (const u32 store : {kStlr, kStlur, kStllr, kSwpl}) {
                CAPTURE(fence, interpreted, store);
                CHECK(StoreBuffering({store}, {kLdar}, fence, interpreted) == 0);
                CHECK(StoreBuffering({store}, {kLdarW}, fence, interpreted) == 0);
                CHECK(StoreBuffering({store}, {kLdaxr}, fence) == 0);
                CHECK(StoreBuffering({store}, {kLdlar}, fence) == 0);
                CHECK(StoreBuffering({store}, {kLdadda}, fence) == 0);
                CHECK(StoreBuffering({store}, {kLdaddal | 31 << 16}, fence) == 0);
            }
            CHECK(StoreBuffering({kStlr}, {kDmbIsh, kLdapr}, fence, interpreted) == 0);
            CHECK(StoreBuffering({kStr, kDmbIsh}, {kLdr}, fence, interpreted) == 0);
        }
    }
    // Allowed, and seen on most machines with the barrier before the loads
    for (const u32 load : {kLdapr, kLdapur}) {
        const size_t neither = StoreBuffering({kStlr}, {load}, true);
        INFO("LDAPR before an earlier STLR: " << neither);
        CHECK(StoreBuffering({kStlr}, {load}, false) == 0);  // not needed, but so it is with a barrier in each store
    }
}

TEST_CASE("Memory order: message passing", "[a64][memory-order]") {
    for (const bool fence : {false, true}) {
        for (const bool interpreted : {false, true}) {
            for (const u32 load : {kLdar, kLdapr, kLdapur}) {
                if (interpreted && load == kLdapur) {
                    continue;
                }
                CAPTURE(fence, interpreted, load);
                Thread writer{{On(kStr, 5, 0), On(kStlr, 5, 1)}};
                Thread reader{{On(load, 10, 1), On(kLdr, 11, 0)}, interpreted};
                RunThreads({&writer, &reader}, Rounds(), fence);
                size_t late = 0;
                for (size_t k = 1; k < reader.x10.size(); k++) {
                    late += reader.x11[k] < reader.x10[k];
                }
                CHECK(late == 0);
            }
        }
    }
}

TEST_CASE("Memory order: load buffering", "[a64][memory-order]") {
    for (const bool fence : {false, true}) {
        for (const u32 load : {kLdr, kLdar, kLdapr}) {
            CAPTURE(fence, load);
            // Each thread stores after it has loaded what the other one stores: not both can have seen the other's store
            Thread a{{On(load, 10, 1), On(load == kLdr ? kStlr : kStr, 5, 0)}}, b{{On(load, 10, 0), On(load == kLdr ? kStlr : kStr, 5, 1)}};
            RunThreads({&a, &b}, Rounds(), fence);
            size_t both = 0;
            for (size_t k = 1; k < a.x10.size(); k++) {
                both += a.x10[k] >= k && b.x10[k] >= k;
            }
            CHECK(both == 0);
        }
    }
}

TEST_CASE("Memory order: two readers see two stores in the same order", "[a64][memory-order]") {
    if (std::thread::hardware_concurrency() < 4) {
        return;  // they would hardly meet
    }
    for (const bool fence : {false, true}) {
        for (const u32 load : {kLdar, kLdapr}) {
            CAPTURE(fence, load);
            Thread a{{On(kStlr, 5, 0)}}, b{{On(kStlr, 5, 1)}};
            Thread first{{On(load, 10, 0), On(load, 11, 1)}}, second{{On(load, 10, 1), On(load, 11, 0)}};
            RunThreads({&a, &b, &first, &second}, Rounds() / 4, fence);
            size_t different = 0;
            for (size_t k = 1; k < first.x10.size(); k++) {
                different += first.x10[k] == k && first.x11[k] < k && second.x10[k] == k && second.x11[k] < k;
            }
            CHECK(different == 0);
        }
    }
}
