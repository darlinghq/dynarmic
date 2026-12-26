/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

// UserConfig::flags_look_ahead without flags_undefined_across_calls: a compare may leave NZCV out where the code after the
// block does not read it. No program may notice, whatever its code does: here also with functions that return flags or don't
// return to the instruction after the call, with faults and traps after which it goes on, and with code that changes. All
// run with check_unread_flags, so an instruction that reads flags that were left out ends the test with a SIGILL.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <sys/mman.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <fmt/format.h>
#include <mcl/scope_exit.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;

namespace {

constexpr u64 kCode = 0x10000;
constexpr u32 kSvc = 0xD4000001, kRet = 0xD65F03C0;
constexpr u8 kKey[16]{9, 8, 7};

struct Env final : A64::UserCallbacks {
    A64::Jit* jit = nullptr;
    std::vector<u32> code;
    bool done = false;
    bool faults = true;  // the next load does; each one does the first time it is tried
    bool halts = false;
    u64 ticks = ~u64(0);
    std::optional<u64> trap;

    u64 Read() {
        if (faults) {
            jit->HaltExecution(HaltReason::MemoryAbort);
        } else if (halts) {
            jit->HaltExecution(HaltReason::UserDefined1);  // stops at the next place that looks for it
        }
        faults = true;
        return 0x5555;
    }
    std::optional<u32> MemoryReadCode(u64 pc) override {
        const u64 i = (pc - kCode) / 4;
        return i < code.size() ? std::optional{code[i]} : std::nullopt;
    }
    u8 MemoryRead8(u64) override { return static_cast<u8>(Read()); }
    u16 MemoryRead16(u64) override { return static_cast<u16>(Read()); }
    u32 MemoryRead32(u64) override { return static_cast<u32>(Read()); }
    u64 MemoryRead64(u64) override { return Read(); }
    A64::Vector MemoryRead128(u64) override { return {Read(), 0}; }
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
    void ExceptionRaised(u64 pc, A64::Exception e) override {
        REQUIRE(e == A64::Exception::Breakpoint);
        trap = pc;
        jit->HaltExecution();
    }
    void AddTicks(u64) override {}
    u64 GetTicksRemaining() override { return ticks; }
    u64 GetCNTPCT() override { return 0; }
};

struct State {
    std::array<u64, 31> regs;
    u32 pstate;

    bool operator==(const State&) const = default;
};

struct Process {
    Env env;
    ExclusiveMonitor monitor{1};
    A64::UserConfig conf{&env};
    std::shared_ptr<A64::Jit::SharedCode> shared;
    std::optional<A64::Jit> jit;
    size_t stops = 0, halts = 0;  // faults and traps; others
    std::vector<std::pair<u64, std::array<u64, 31>>> seen;  // PC and registers at each fault and trap of the last run
    std::map<u64, std::array<u64, 31>> first;               // registers when a PC is reached first, with steps
    std::optional<std::pair<u64, u32>> breakpoint;          // PC and instruction: stops there once, then goes on with that

    enum class Kind { Ahead, Plain, StopsAfterBlocks };

    explicit Process(std::vector<u32> code = {}, Kind kind = Kind::Ahead) {
        env.code = std::move(code);
        conf.global_monitor = &monitor;
        conf.fastmem_pointer = 0;
        conf.fastmem_address_space_bits = 47;
        conf.silently_mirror_fastmem = false;
        conf.fastmem_unchecked = true;
        conf.check_halt_on_memory_access = true;
        conf.enable_cycle_counting = kind == Kind::StopsAfterBlocks;
        env.ticks = kind == Kind::StopsAfterBlocks ? 1 : env.ticks;
        conf.shared_translations = kind != Kind::StopsAfterBlocks;  // its code can't count cycles
        conf.memory_callbacks_access_registers = false;
        conf.pinned_regs = {32, 0, 1, 8};
        conf.max_side_exits = 3;
        conf.side_exits_forward_only = true;
        conf.flags_undefined_across_calls = false;
        conf.flags_look_ahead = kind != Kind::Plain;
        conf.check_unread_flags = true;
        conf.persist_svc_lo = 0;
        conf.persist_svc_hi = ~u64(0);
        conf.code_cache_size = 64 << 20;
        conf.image_area_size = 64 << 20;
        if (conf.shared_translations) {
            shared = A64::Jit::MakeSharedCode(conf);
            jit.emplace(conf, shared);
        } else {
            jit.emplace(conf);
        }
        env.jit = &*jit;
    }

    // Runs to an svc. After a fault it goes on with the same instruction, after a trap with the next one; reload: with the
    // state read out and set again, as for a signal handler.
    State Run(u64 pc, const State& start, bool steps = false, bool reload = false) {
        const auto read_and_set = [&] {
            jit->SetRegisters(jit->GetRegisters());
            jit->SetPstate(jit->GetPstate());
        };
        jit->SetRegisters(start.regs);
        jit->SetPstate(start.pstate);
        jit->SetPC(pc);
        seen.clear();
        first.clear();
        env.done = false;
        env.faults = true;
        env.trap.reset();
        for (size_t n = 0; !env.done; n++) {
            REQUIRE(n < 100000);
            if (steps) {
                first.try_emplace(jit->GetPC(), jit->GetRegisters());
            }
            const HaltReason reason = steps ? jit->Step() : jit->Run();
            const bool fault = Has(reason, HaltReason::MemoryAbort);
            if (reload) {
                read_and_set();
            }
            if (!fault && !env.trap) {
                halts += Has(reason, HaltReason::UserDefined1);
                continue;
            }
            if (breakpoint && env.trap == breakpoint->first) {
                at_breakpoint = jit->GetRegisters();
                env.code[(breakpoint->first - kCode) / 4] = breakpoint->second;
                jit->InvalidateCacheRange(breakpoint->first, 4);
                jit->SetPC(breakpoint->first);
                breakpoint.reset();
                env.trap.reset();
                continue;
            }
            stops++;
            seen.emplace_back(env.trap.value_or(jit->GetPC()), jit->GetRegisters());
            if (fault) {
                env.faults = false;
                seen.back().second[env.code[(jit->GetPC() - kCode) / 4] & 31] = 0;  // a load that faults only keeps the registers of its address
            }
            if (const auto pc = std::exchange(env.trap, std::nullopt)) {
                jit->SetPC(*pc + 4);
            }
        }
        return {jit->GetRegisters(), jit->GetPstate()};
    }

    std::array<u64, 31> at_breakpoint{};

    size_t CodeBytes() const { return A64::Jit::GetSharedStats(*shared).code_bytes; }
};

class Generator {
public:
    explicit Generator(u64 seed) : engine{seed} {}
    u32 Below(u32 n) { return static_cast<u32>(engine() % n); }
    u64 Word() { return Below(3) ? u64(Below(4)) - 1 : engine(); }

    // A loop that ends in an svc: the other branches go forward only, calls go to functions after it.
    std::vector<u32> Program() {
        constexpr size_t kLoop = 37, kMain = 42, kFunctions = 4, kFunction = 10;
        std::vector<u32> code(kMain + kFunctions * kFunction, kSvc);
        for (size_t i = 0; i < kLoop; i++) {
            if (Below(8) == 0) {  // bl
                const size_t to = kMain + Below(kFunctions) * kFunction + Below(3);
                code[i] = 0x94000000 | static_cast<u32>(to - i);
                continue;
            }
            code[i] = Instruction(static_cast<u32>(kLoop - i));
        }
        code[kLoop] = 0xD503201F;                                                             // nop, which a function may skip
        code[kLoop + 1] = 0xD100054A;                                                         // sub x10, x10, #1
        code[kLoop + 2] = 0xB500000A | (static_cast<u32>(-static_cast<s32>(kLoop + 2)) & 0x7FFFF) << 5;  // cbnz x10, the start
        for (size_t f = 0; f < kFunctions; f++) {
            u32* const function = &code[kMain + f * kFunction];
            for (size_t i = 0; i + 1 < kFunction; i++) {
                function[i] = Below(6) == 0 ? kRet : Instruction(static_cast<u32>(kFunction - 1 - i));
            }
            if (Below(4) == 0) {
                function[kFunction - 2] = 0x910013DE;  // add x30, x30, #4: skips an instruction after the call
            }
            function[kFunction - 1] = kRet;
        }
        return code;
    }

private:
    u32 Reg() { return Below(9); }

    // to_end: how far it may branch
    u32 Instruction(u32 to_end) {
        const u32 rd = Reg(), rn = Reg(), rm = Reg(), cond = Below(14), forward = 1 + Below(to_end < 8 ? to_end : 8);
        switch (Below(22)) {
        case 0: return 0xF100001F | Below(3) << 10 | rn << 5;                    // cmp xn, #imm
        case 1: return 0xEB000000 | rm << 16 | rn << 5 | rd;                     // subs xd, xn, xm
        case 2: return 0x2B000000 | rm << 16 | rn << 5 | rd;                     // adds wd, wn, wm
        case 3: return 0xEA00001F | rm << 16 | rn << 5;                          // tst xn, xm
        case 4: return 0x6A200000 | rm << 16 | rn << 5 | rd;                     // bics wd, wn, wm
        case 5:
        case 6:
        case 7: return 0x54000000 | forward << 5 | cond;                         // b.cond
        case 8: return 0xB4000000 | Below(2) << 24 | forward << 5 | rn;          // cbz, cbnz
        case 9: return 0x36000000 | Below(2) << 24 | Below(2) << 19 | forward << 5 | rn;  // tbz, tbnz
        case 10: return 0x9A800400 | rm << 16 | cond << 12 | rn << 5 | rd;       // csinc
        case 11: return 0xFA400800 | Below(4) << 16 | cond << 12 | rn << 5 | Below(16);  // ccmp xn, #imm
        case 12: return 0x9A000000 | rm << 16 | rn << 5 | rd;                    // adc
        case 13: return 0xD53B4200 | rd;                                        // mrs xd, nzcv
        case 14: return 0x14000000 | forward;                                    // b
        case 15: return Below(2) ? 0xD4200020 : 0xD43E0000;                      // brk #1, brk #0xf000
        case 16:
        case 20: return 0xF9400120 | rd;                                        // ldr xd, [x9]: faults
        case 17: return 0xD50320DF | Below(2) << 6;                              // hints
        default: return 0x8B000000 | rm << 16 | rn << 5 | rd;                    // add
        }
    }

    std::mt19937_64 engine;
};

State Start(Generator& random) {
    State state{};
    for (auto& r : state.regs) {
        r = random.Word();
    }
    state.regs[9] = 0x1000;  // nothing is mapped there
    state.regs[10] = 1 + random.Below(3);
    state.pstate = random.Below(16) << 28;
    return state;
}

// cmp x2, x3; b target; with the two at these places, counted in instructions
std::vector<u32> CompareAndGo(const std::vector<u32>& target, size_t compare_at = 0, size_t target_at = 4) {
    std::vector<u32> code(std::max(compare_at + 4, target_at + target.size() + 1), kSvc);  // an svc looks at the instruction after it
    code[compare_at] = 0xEB03005F;
    code[compare_at + 1] = 0x14000000 | (static_cast<u32>(target_at - compare_at - 1) & 0x03FFFFFF);
    std::copy(target.begin(), target.end(), code.begin() + target_at);
    return code;
}

constexpr u32 kCsetX4Eq = 0x9A9F17E4;
const std::vector<u32> kWrites{0x91000400, 0xF100041F, kCsetX4Eq, kSvc};  // add x0, x0, #1; cmp x0, #1; cset x4, eq; svc
const std::vector<u32> kReads{0x91000400, kCsetX4Eq, 0xF100041F, kSvc};   // the cset first

u64 RunEqual(Process& process, u64 pc = kCode) {
    State start{};
    start.regs[2] = start.regs[3] = 7;
    start.regs[0] = 5;
    return process.Run(pc, start).regs[4];
}

using File = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;

}  // namespace

TEST_CASE("Flags ahead: random programs", "[a64][flags-ahead]") {
    Generator random{77};
    std::unique_ptr<Process> processes[4];
    size_t stops = 0, halts = 0;
    std::mutex halting;
    std::atomic<bool> stop{false};
    A64::Jit* running = nullptr;
    std::thread halter{[&] {
        while (!stop) {
            if (std::scoped_lock lock{halting}; running) {
                running->HaltExecution(HaltReason::UserDefined1);
            }
            std::this_thread::sleep_for(std::chrono::microseconds{5});
        }
    }};
    SCOPE_EXIT {
        stop = true;
        halter.join();
    };
    for (size_t k = 0; k < 1500; k++) {
        const auto code = random.Program();
        if (k % 100 == 0) {  // the code of shared translations is not freed before
            using Kind = Process::Kind;
            size_t i = 0;
            for (const Kind kind : {Kind::Ahead, Kind::Plain, Kind::Ahead, Kind::StopsAfterBlocks}) {
                processes[i++] = std::make_unique<Process>(std::vector<u32>{}, kind);
            }
        }
        Process &ahead = *processes[0], &plain = *processes[1], &steps = *processes[2], &edges = *processes[3];
        for (Process* p : {&ahead, &plain, &steps, &edges}) {
            p->env.code = code;
            p->jit->ClearCache();
        }
        for (int run = 0; run < 6; run++) {
            const State start = Start(random);
            const State expected = steps.Run(kCode, start, true);
            ahead.env.halts = run % 3 != 0;
            halting.lock();
            running = run % 3 == 2 ? &*ahead.jit : nullptr;
            halting.unlock();
            const State with = ahead.Run(kCode, start, false, run % 2 == 0);
            halting.lock();
            running = nullptr;
            halting.unlock();
            const State stopped = edges.Run(kCode, start, false, run % 2 == 0);  // after every block
            const State without = plain.Run(kCode, start);
            const bool stops_differ = ahead.seen != steps.seen || plain.seen != steps.seen || edges.seen != steps.seen;  // only the flags may be older ones there
            if (with != expected || without != expected || stopped != expected || stops_differ) {
                std::string text;
                for (const u32 i : code) {
                    text += fmt::format("{:08x} ", i);
                }
                for (const Process* p : {&ahead, &plain, &edges}) {
                    const auto [a, b] = std::mismatch(p->seen.begin(), p->seen.end(), steps.seen.begin(), steps.seen.end());
                    if (a != p->seen.end() && b != steps.seen.end()) {
                        text += fmt::format("\nstop {}: at {:x}, not {:x}", a - p->seen.begin(), a->first, b->first);
                        for (size_t r = 0; r < 31; r++) {
                            if (a->second[r] != b->second[r]) {
                                text += fmt::format(", x{} {:x}, not {:x}", r, a->second[r], b->second[r]);
                            }
                        }
                    } else if (p->seen.size() != steps.seen.size()) {
                        text += fmt::format("\n{} stops, not {}", p->seen.size(), steps.seen.size());
                    }
                }
                for (size_t r = 0; r < 31; r++) {
                    text += fmt::format("\nx{} {:x} -> {:x} {:x} {:x}", r, start.regs[r], expected.regs[r], with.regs[r], without.regs[r]);
                }
                FAIL("case " << k << " run " << run << (stops_differ ? " (registers at a stop)" : "") << fmt::format(" nzcv {:x} -> {:x} {:x} {:x}\n", start.pstate, expected.pstate, with.pstate, without.pstate) << text);
            }
        }
        stops += std::exchange(ahead.stops, 0);
        halts += std::exchange(ahead.halts, 0);
        REQUIRE((k % 100 != 99 || ahead.CodeBytes() < plain.CodeBytes()));
    }
    REQUIRE(stops > 1000);
    REQUIRE(halts > 1000);
}

TEST_CASE("Flags ahead: a stop at every instruction", "[a64][flags-ahead]") {
    Generator random{78};
    for (size_t k = 0; k < 300; k++) {
        Process ahead, steps;
        const auto code = random.Program();
        for (Process* p : {&ahead, &steps}) {
            p->env.code = code;
            p->jit->ClearCache();
        }
        const State start = Start(random);
        const State expected = steps.Run(kCode, start, true);
        for (const auto& [pc, regs] : steps.first) {
            for (const bool reload : {false, true}) {
                CAPTURE(k, pc, reload);
                const size_t i = (pc - kCode) / 4;
                ahead.env.code[i] = 0xD43E0000;  // brk #0xf000
                ahead.jit->InvalidateCacheRange(pc, 4);
                ahead.breakpoint = {pc, code[i]};
                const State with = ahead.Run(kCode, start, false, reload);
                REQUIRE(!ahead.breakpoint);
                REQUIRE(ahead.at_breakpoint == regs);
                REQUIRE(with == expected);
            }
        }
    }
}

TEST_CASE("Flags ahead: a change of the code that was looked at", "[a64][flags-ahead]") {
    Process process{CompareAndGo(kWrites)};
    REQUIRE(RunEqual(process) == 0);
    const auto reads = CompareAndGo(kReads);
    process.env.code = reads;
    process.jit->InvalidateCacheRange(kCode + 5 * 4, 4);  // not the compare's block, nor the first instruction after it
    REQUIRE(RunEqual(process) == 1);
}

TEST_CASE("Flags ahead: functions that do not return to the instruction after the call", "[a64][flags-ahead]") {
    // cmp x2, x3; bl f; <data>; cset x4, eq; svc; f: ldr w5, [x30], #4; ret. The data looks like a cmp.
    Process process{{0xEB03005F, 0x94000004, 0xF100041F, kCsetX4Eq, kSvc, 0xB84047C5, kRet}};
    REQUIRE(RunEqual(process) == 1);

    // A switch of contexts, which leaves the flags to the next one: that was switched away from before its cset
    // cmp x2, x3; bl switch; cmp x0, #1; cset x5, eq; svc;    switch: mov x6, x30; mov x30, x7; ret;    other: cset x4, eq; svc
    Process contexts{{0xEB03005F, 0x94000004, 0xF100041F, 0x9A9F17E5, kSvc, 0xAA1E03E6, 0xAA0703FE, kRet, kCsetX4Eq, kSvc}};
    State start{};
    start.regs[2] = start.regs[3] = 7;
    start.regs[7] = kCode + 8 * 4;
    REQUIRE(contexts.Run(kCode, start).regs[4] == 1);
}

TEST_CASE("Flags ahead: a handler goes on after a trap", "[a64][flags-ahead]") {
    for (const u32 brk : {0xD4200020u, 0xD43E0000u}) {
        CAPTURE(brk);
        Process process{CompareAndGo({brk, kCsetX4Eq, kSvc})};
        REQUIRE(RunEqual(process) == 1);
        REQUIRE(process.stops == 1);
    }
}

TEST_CASE("Flags ahead: saved blocks depend on the code that was looked at", "[a64][flags-ahead]") {
    // The code looked at after the compare or before it, near or as far away as it is looked for
    const auto [compare_at, target_at] = GENERATE(table<size_t, size_t>({{0, 4}, {0, 900}, {0, 5000}, {0, 0xFFFF}, {900, 0}, {5000, 0}, {0xFFFF, 0}}));
    CAPTURE(compare_at, target_at);
    const auto writes = CompareAndGo(kWrites, compare_at, target_at), reads = CompareAndGo(kReads, compare_at, target_at);
    const u64 compare = kCode + compare_at * 4, target = kCode + target_at * 4;
    const u64 end = kCode + writes.size() * 4;
    const std::vector<std::pair<u64, u64>> ranges{{kCode, end}};
    const auto pretranslate = [&](Process& process) {
        std::vector<u64> successors;
        REQUIRE(process.jit->PretranslateCollect(compare, successors));
        REQUIRE(process.jit->PretranslateCollect(target, successors));
    };
    const File cache{std::tmpfile(), &std::fclose}, region{std::tmpfile(), &std::fclose};
    std::vector<u8> data;
    {
        Process process{writes};
        pretranslate(process);
        data.resize(A64::Jit::SaveImageCache(*process.shared, cache.get(), kKey, 1, ranges));
        REQUIRE(!data.empty());
        std::rewind(cache.get());
        REQUIRE(std::fread(data.data(), 1, data.size(), cache.get()) == data.size());
    }
    {
        Process builder{writes};
        u64 area = 0, pool_begin = 0, pool_end = 0;
        A64::Jit::ImageAreaLayout(*builder.shared, area, pool_begin, pool_end);
        REQUIRE(A64::Jit::BeginImageRegion(*builder.shared, 0, 8 << 20, pool_begin, 0x10000));
        pretranslate(builder);
        REQUIRE(A64::Jit::SaveImageRegion(*builder.shared, region.get(), kKey, 1) > 0);
        REQUIRE(std::fflush(region.get()) == 0);
        A64::Jit::EndImageRegion(*builder.shared);
    }
    for (const bool from_region : {false, true}) {
        CAPTURE(from_region);
        const auto load = [&](Process& process) {
            REQUIRE((from_region ? A64::Jit::LoadImageRegion(*process.shared, fileno(region.get()), 0, kKey, 1)
                                 : A64::Jit::LoadImageCache(*process.shared, data.data(), data.size(), kKey, 1)) == 2);
        };
        {
            Process process{writes};
            load(process);
            REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, end) == 2);
            REQUIRE(RunEqual(process, compare) == 0);
            // The registered block goes too, and the one that was not looked up yet
            process.env.code = reads;
            process.jit->InvalidateCacheRange(target + 4, 4);
            REQUIRE(RunEqual(process, compare) == 1);
        }
        {
            Process process{reads};
            load(process);
            REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, end) == 2);
            process.jit->InvalidateCacheRange(target + 4, 4);
            REQUIRE(RunEqual(process, compare) == 1);
        }
        {
            Process process{reads};
            load(process);
            REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, compare, compare + 4 * 4) == 0);  // the rest is something else
            REQUIRE(RunEqual(process, compare) == 1);
        }
        {
            Process process{reads};
            load(process);
            A64::Jit::DiscardCachedRange(*process.shared, target + 4, target + 8);
            REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, end) == 0);
            REQUIRE(RunEqual(process, compare) == 1);
        }
    }
}
