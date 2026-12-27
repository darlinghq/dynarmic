/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

// UserConfig::flags_look_ahead: a compare may leave NZCV out where the next block writes it first. No program may notice,
// whatever its code does, and the flags have to be right wherever a thread stops, other than at a fault: here also with
// functions that return flags or don't return to the instruction after the call, with faults and traps after which it goes
// on, and with code that changes. All run with check_unread_flags, so an instruction that reads flags that were left out ends
// the test with a SIGILL.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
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
#include <catch2/generators/catch_generators_range.hpp>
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
    bool halts = false, never_faults = false;
    u64 ticks = ~u64(0);
    std::optional<u64> trap;

    u64 Read() {
        if (faults && !never_faults) {
            jit->HaltExecution(HaltReason::MemoryAbort);
        } else if (halts) {
            jit->HaltExecution(HaltReason::UserDefined1);  // stops at the next place that looks for it
        }
        faults = true;
        return 0x5555;
    }
    std::optional<u32> MemoryReadCode(u64 pc) override {
        const u64 i = (pc - kCode) / 4;
        return i < code.size() ? std::optional{__atomic_load_n(&code[i], __ATOMIC_ACQUIRE)} : std::nullopt;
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
    std::array<u64, 9> doubles;  // d0 to d8

    bool operator==(const State&) const = default;
};

struct Process {
    Env env;
    ExclusiveMonitor monitor{1};
    A64::UserConfig conf{&env};
    std::shared_ptr<A64::Jit::SharedCode> shared;
    std::optional<A64::Jit> jit;
    size_t stops = 0, halts = 0;  // faults and traps; others
    struct Seen {
        u64 pc;
        std::array<u64, 31> regs;
        u32 pstate;
        bool fault;
        size_t before = 0;  // of a stop: the faults and traps before it; of a fault with steps: where it is in trace
    };
    std::vector<Seen> seen;                                 // the state at each fault and trap of the last run
    std::vector<Seen> stopped;                              // ... and at each other stop
    std::vector<Seen> trace;                                // with steps: before each instruction
    size_t stale = 0;                                       // faults with old flags
    size_t still_stale = 0;                                 // ... and stops after one, before the next write
    std::map<u64, std::array<u64, 31>> first;               // registers when a PC is reached first, with steps
    std::function<void()> on_fault;                         // called once, at the next fault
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
        for (size_t v = 0; v < start.doubles.size(); v++) {
            jit->SetVector(v, {start.doubles[v], 0});
        }
        jit->SetPC(pc);
        seen.clear();
        stopped.clear();
        trace.clear();
        first.clear();
        env.done = false;
        env.faults = true;
        env.trap.reset();
        bool at_fault = false;  // the last stop was one, and nothing ran since
        for (size_t n = 0; !env.done; n++) {
            REQUIRE(n < 100000);
            const u64 pc_before = jit->GetPC();
            if (steps) {
                first.try_emplace(jit->GetPC(), jit->GetRegisters());
                trace.push_back({jit->GetPC(), jit->GetRegisters(), jit->GetPstate(), false});
            }
            const HaltReason reason = steps ? jit->Step() : jit->Run();
            const bool fault = Has(reason, HaltReason::MemoryAbort);
            if (reload) {
                read_and_set();
            }
            if (!fault && !env.trap) {
                halts += Has(reason, HaltReason::UserDefined1);
                if (!steps && !env.done) {
                    at_fault = at_fault && jit->GetPC() == pc_before;
                    if (!at_fault) {
                        stopped.push_back({jit->GetPC(), jit->GetRegisters(), jit->GetPstate(), false, seen.size()});
                    }
                }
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
            at_fault = fault;
            seen.push_back({env.trap.value_or(jit->GetPC()), jit->GetRegisters(), jit->GetPstate(), fault, trace.size()});
            if (auto handler = fault ? std::exchange(on_fault, nullptr) : nullptr) {
                handler();
            }
            if (fault) {
                env.faults = false;
                seen.back().regs[env.code[(jit->GetPC() - kCode) / 4] & 31] = 0;  // a load that faults only keeps the registers of its address
            }
            if (const auto pc = std::exchange(env.trap, std::nullopt)) {
                jit->SetPC(*pc + 4);
            }
        }
        State end{jit->GetRegisters(), jit->GetPstate(), {}};
        for (size_t v = 0; v < end.doubles.size(); v++) {
            end.doubles[v] = jit->GetVector(v)[0];
        }
        return end;
    }

    // Whether this process saw what the one with single steps did. Only at a fault may the flags be old ones, and from there
    // on, as nothing brings the right ones back, until the next instruction that writes them.
    bool SawTheSame(const Process& steps) {
        if (seen.size() != steps.seen.size()) {
            return false;
        }
        for (size_t i = 0; i < seen.size(); i++) {
            const Seen &a = seen[i], &b = steps.seen[i];
            if (a.pc != b.pc || a.regs != b.regs || (!a.fault && a.pstate != b.pstate)) {
                return false;
            }
            stale += a.pstate != b.pstate;
        }
        auto t = steps.trace.begin();
        for (const Seen& a : stopped) {
            const auto from = t;
            t = std::find_if(t, steps.trace.end(), [&](const Seen& b) { return a.pc == b.pc && a.regs == b.regs && a.pstate == b.pstate; });
            if (t == steps.trace.end()) {
                if (!StillStale(a, steps)) {
                    return false;
                }
                still_stale++;
                t = from;
            }
        }
        return true;
    }

    // Whether the flags at this stop are the old ones of the fault before it, with no write of flags since
    bool StillStale(const Seen& stop, const Process& steps) const {
        if (stop.before == 0) {
            return false;
        }
        const Seen &fault = seen[stop.before - 1], &right = steps.seen[stop.before - 1];
        if (!fault.fault || fault.pstate == right.pstate || fault.pstate != stop.pstate) {
            return false;
        }
        for (size_t i = right.before; i < steps.trace.size(); i++) {
            const Seen& at = steps.trace[i];
            if (at.pstate != right.pstate) {
                return false;
            }
            if (at.pc == stop.pc && at.regs == stop.regs) {
                return true;
            }
        }
        return false;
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
        if (Below(2)) {  // subs; b.ne
            code[kLoop + 1] |= 0x20000000;
            code[kLoop + 2] = 0x54000001 | (code[kLoop + 2] & 0x00FFFFE0);
        }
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
        switch (Below(25)) {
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
        case 22: return 0x9E670000 | rn << 5 | rd;                               // fmov dd, xn
        case 23:
        case 24: return 0x1E602000 | rm << 16 | rn << 5 | Below(4) << 3;         // fcmp, fcmpe dn, dm or #0.0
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
    size_t stops = 0, halts = 0, stale = 0, still_stale = 0;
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
            plain.env.halts = ahead.env.halts;
            const State without = plain.Run(kCode, start);
            const bool stops_differ = !ahead.SawTheSame(steps) || !plain.SawTheSame(steps) || !edges.SawTheSame(steps);
            if (with != expected || without != expected || stopped != expected || stops_differ) {
                std::string text;
                for (const u32 i : code) {
                    text += fmt::format("{:08x} ", i);
                }
                for (const Process* p : {&ahead, &plain, &edges}) {
                    for (const std::vector<Process::Seen>* list : {&p->seen, &p->stopped, &std::as_const(steps.seen)}) {
                        for (const auto& at : *list) {
                            text += fmt::format("\n{} {:x}: nzcv {:x} x10 {:x}", list == &p->stopped ? "stop" : at.fault ? "fault" : "trap", at.pc, at.pstate, at.regs[10]);
                        }
                    }
                }
                for (size_t r = 0; r < 31; r++) {
                    text += fmt::format("\nx{} {:x} -> {:x} {:x} {:x}", r, start.regs[r], expected.regs[r], with.regs[r], without.regs[r]);
                }
                FAIL("case " << k << " run " << run << (stops_differ ? " (state at a stop)" : "") << fmt::format(" nzcv {:x} -> {:x} {:x} {:x}\n", start.pstate, expected.pstate, with.pstate, without.pstate) << text);
            }
        }
        stops += std::exchange(ahead.stops, 0);
        halts += std::exchange(ahead.halts, 0);
        stale += std::exchange(ahead.stale, 0);
        still_stale += std::exchange(ahead.still_stale, 0);
        REQUIRE(plain.still_stale == 0);
    }
    REQUIRE(stops > 1000);
    REQUIRE(halts > 1000);
    REQUIRE(stale > 100);  // it does leave flags out
    INFO("stops after a fault, before the next write of flags, with the fault's old ones: " << still_stale);
    CHECK(still_stale < stale / 100);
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
    process.jit->InvalidateCacheRange(kCode + 5 * 4, 4);  // not the compare's block
    REQUIRE(RunEqual(process) == 1);
}

// Every kind of exit that may leave without right flags, and each way to store them later: the target is replaced by code that
// reads them, when the exit was linked to the old target and when it never ran. {the code from the compare on, where the
// target goes}; the exit is taken with x2 == x3 == 7, x5 == 0, d2 == d3 == 5, d7 == 7
TEST_CASE("Flags ahead: a target that is replaced, by each exit", "[a64][flags-ahead]") {
    const u32 b_eq = 0x54000000, b_ne = 0x54000001, cbz_x5 = 0xB4000005, b = 0x14000000;
    const auto [compare, exit] = GENERATE_COPY(table<std::vector<u32>, u32>({
        {{0xEB03005F}, b},                         // cmp x2, x3
        {{0xEB03005F}, b_eq},
        {{0xEB03005F}, cbz_x5},
        {{0xF1001C5F}, b_eq},                      // cmp x2, #7
        {{0x6B03005F}, cbz_x5},                    // cmp w2, w3
        {{0xEB030042}, b_eq},                      // subs x2, x2, x3
        {{0xF1001C42}, cbz_x5},                    // subs x2, x2, #7
        {{0xEB030043}, b_eq},                      // subs x3, x2, x3: both operands are gone
        {{0xEB020063, 0xAA0503E2}, cbz_x5},        // subs x3, x3, x2; mov x2, x5: the operands are gone
        {{0xAB05005F}, b_ne},                      // cmn x2, x5
        {{0xAB0500A5}, cbz_x5},                    // adds x5, x5, x5
        {{0xEA05005F}, b_eq},                      // tst x2, x5
        {{0xEA0500C6}, cbz_x5},                    // ands x6, x6, x5
        {{0xEB03005F, 0xFA431046}, b_eq},          // ccmp x2, x3, #6, ne (does not compare)
        {{0xEB03005F, 0xFA430040}, b_eq},          // ccmp x2, x3, #0, eq (does)
        {{0xEB05005F, 0xFA430040}, b_ne},          // cmp x2, x5; ccmp x2, x3, #0, eq (does not)
        {{0xEB05005F, 0xFA430042}, b_ne},          // ccmp x2, x3, #2, eq (does not)
        {{0xEB05005F, 0xFA430046}, b_eq},          // ccmp x2, x3, #6, eq (does not)
        {{0x1E632040}, b_eq},                      // fcmp d2, d3
        {{0x1E632040}, cbz_x5},
        {{0x1E602048}, b_ne},                      // fcmp d2, #0.0
        {{0x1E662040}, 0x54000006},                // fcmp d2, d6 (a nan); b.vs
        {{0x1E662040}, cbz_x5},
        {{0x1E672040}, 0x54000004},                // fcmp d2, d7 (less); b.mi
        {{0x1E672040}, 0x54000009},                // b.ls
        {{0x1E672040}, 0x5400000B},                // b.lt
        {{0x1E6220E0}, 0x5400000C},                // fcmp d7, d2; b.gt
        {{0x1E6220E0}, 0x5400000A},                // b.ge
        {{0x1E6220E0}, cbz_x5},
    }));
    const bool backward = GENERATE(false, true), linked = GENERATE(false, true), halt = GENERATE(false, true);
    const bool leaves = GENERATE(false, true);  // the new target leaves by a branch before it writes the flags
    CAPTURE(compare, exit, backward, linked, halt, leaves);

    // reads: x4 = nzcv
    const std::vector<u32> writes{0x91000400, 0xF100041F, kCsetX4Eq, kSvc};
    const std::vector<u32> reads = leaves ? std::vector<u32>{0x91000400, cbz_x5 | 3 << 5, 0xF100041F, kSvc, 0xD53B4204, kSvc}
                                          : std::vector<u32>{0x91000400, 0xD53B4204, 0xF100041F, kSvc};
    const auto program = [&](const std::vector<u32>& target) {
        const size_t compare_at = backward ? 8 : 0, target_at = backward ? 0 : 8;
        std::vector<u32> code(16, kSvc);
        std::copy(compare.begin(), compare.end(), code.begin() + compare_at);
        const size_t at = compare_at + compare.size();
        const u32 offset = static_cast<u32>(target_at - at);
        code[at] = exit | (exit == b ? offset & 0x3FFFFFF : (offset & 0x7FFFF) << 5);
        code[at + 1] = 0xF100041F;  // cmp x0, #1: the way not taken writes the flags first, too
        std::copy(target.begin(), target.end(), code.begin() + target_at);
        return code;
    };
    const u64 start_pc = kCode + (backward ? 8 * 4 : 0), target_pc = kCode + (backward ? 0 : 8 * 4);
    const auto run = [&](Process& process, bool stop, std::optional<u64> pc = std::nullopt) {
        State start{};
        start.regs[0] = 5;
        start.regs[2] = start.regs[3] = 7;
        start.doubles.fill(0x4014000000000000);
        start.doubles[6] = 0x7FF8000000000000;
        start.doubles[7] = 0x401C000000000000;
        if (stop) {
            process.jit->HaltExecution(HaltReason::UserDefined1);
        }
        return process.Run(pc.value_or(start_pc), start).regs[4];
    };
    Process plain{program(reads), Process::Kind::Plain};
    const u64 expected = run(plain, false);

    Process process{program(writes)};
    if (linked) {
        run(process, false);
        run(process, false);
    }
    process.env.code = program(reads);
    process.jit->InvalidateCacheRange(target_pc + 4, (reads.size() - 1) * 4);
    REQUIRE(run(process, halt) == expected);
    REQUIRE(run(process, halt) == expected);

    // The other way round: the target's code reads the flags still, as the change to code that writes them isn't announced yet
    Process older{program(reads)};
    run(older, false, target_pc);
    older.env.code = program(writes);
    REQUIRE(run(older, halt) == expected);
    REQUIRE(run(older, halt) == expected);
}

// A conditional exit where one side reads the flags and the other one writes them first: they are stored on the way to the one
// that reads them only, and not where a load between the compare and the exit may fault, after which the program goes on there.
struct OneSided {
    std::vector<u32> compare;  // equal operands but where the comment says something else
    u32 exit;                  // taken; its inverse is not
    bool leaves_out = true;    // the flags, for the side that writes them
    bool again = true;         // the compare can be done again from the guest's registers
};
constexpr u32 kCbzX5 = 0xB4000005, kLoadX11 = 0xF940012B, kTrap = 0xD43E0000;
const std::vector<OneSided> kOneSided{
    {{0xEB03005F}, 0x54000000},                     // cmp x2, x3; b.eq
    {{0xEB05005F}, 0x54000001},                     // cmp x2, x5 (0); b.ne
    {{0xF100245F}, 0x54000004},                     // cmp x2, #9; b.mi
    {{0xEB030042}, 0x54000000},                     // subs x2, x2, x3; b.eq
    {{0xAB06005F}, 0x54000001},                     // cmn x2, x6 (6, and a carry); b.ne
    {{0xEA05005F}, 0x54000000},                     // tst x2, x5; b.eq
    {{0xEB05005F, 0xFA430040}, 0x54000001, false},  // cmp x2, x5; ccmp x2, x3, #0, eq (does not compare); b.ne: 0, as flags left out look
    {{0xEB05005F, 0xFA430042}, 0x54000001, true, false},         // ccmp x2, x3, #2, eq
    {{0xEB05005F, 0xFA430046}, 0x54000000, true, false},         // ccmp x2, x3, #6, eq; b.eq
    {{0xEB05005F, 0xFA430041}, 0x54000001, false},  // ccmp x2, x3, #1, eq: flags the host's compare can't give
    {{0x1E632040}, 0x54000000},                     // fcmp d2, d3; b.eq
    {{0x1EE32040}, 0x54000000, true, false},        // fcmp h2, h3; b.eq
    {{0x1E672040}, 0x54000004},                     // fcmp d2, d7 (greater); b.mi
    {{0x1E6220E0}, 0x5400000A},                     // fcmp d7, d2; b.ge
    {{0xEB03005F}, kCbzX5, false},                  // cmp x2, x3; cbz x5: not a condition on the flags
};

struct OneSidedProgram {
    std::vector<u32> code = std::vector<u32>(40, kSvc);
    size_t taken_at, other_at;
    static constexpr size_t kStart = 16;
    static constexpr u64 kPC = kCode + kStart * 4;

    // ends_block: no side exit, as the block has all it may have; between: an instruction between the compare and the exit, or 0
    OneSidedProgram(const OneSided& c, bool taken_reads, bool taken, bool ends_block, bool backward, u32 between) {
        size_t at = kStart;
        for (int n = 0; ends_block && n < 3; n++, at++) {
            code[at] = 0xB5000005 | static_cast<u32>(36 - at) << 5;  // cbnz x5
        }
        std::copy(c.compare.begin(), c.compare.end(), code.begin() + at);
        at += c.compare.size();
        if (between) {
            code[at++] = between;
        }
        taken_at = backward ? 4 : 28;
        other_at = at + 1;
        code[at] = (taken ? c.exit : c.exit ^ (c.exit == kCbzX5 ? 1u << 24 : 1u)) | (static_cast<u32>(taken_at - at) & 0x7FFFF) << 5;
        Put(taken_at, taken_reads);
        Put(other_at, !taken_reads);
    }

    // Whether the flags are left out for the side that writes them, once it is linked
    static bool LeavesOut(const OneSided& c, bool taken_reads, bool ends_block, bool backward) {
        if (!taken_reads && !backward && !ends_block) {
            return false;  // a side exit: the other side is in the same block, and reads them after a load that may fault
        }
        if (!taken_reads && backward && !c.again) {
            return false;  // that link looks for a halt, by a compare, and this one can't be done again after it
        }
        return c.leaves_out;
    }

    // The load shows the flags when it faults
    void Put(size_t at, bool reads) {
        const std::array<u32, 4> side = reads ? std::array{kLoadX11, 0xD53B4204u, 0xF100041Fu, kSvc}   // mrs x4, nzcv; cmp x0, #1
                                              : std::array{kLoadX11, 0xF100041Fu, 0xD53B4204u, kSvc};
        std::copy(side.begin(), side.end(), code.begin() + at);
    }

    static State Start() {
        State start{};
        start.regs[0] = 5;
        start.regs[2] = start.regs[3] = 7;
        start.regs[6] = ~u64(0);
        start.regs[9] = 0x1000;
        start.pstate = 0x50000000;
        start.doubles.fill(0x4014000000000000);
        start.doubles[7] = 0x401C000000000000;
        return start;
    }
};

// What is right: the program one instruction at a time, and with the option off
TEST_CASE("Flags ahead: one side of an exit reads the flags", "[a64][flags-ahead]") {
    const OneSided c = GENERATE(from_range(kOneSided));
    const bool taken_reads = GENERATE(false, true), taken = GENERATE(false, true), ends_block = GENERATE(false, true), backward = GENERATE(false, true);
    const u32 between = GENERATE(0u, kLoadX11, kTrap);
    const bool set = GENERATE(false, true);  // the handler of the fault between the compare and the exit sets other flags
    if (set && between != kLoadX11) {
        return;
    }
    CAPTURE(c.compare, c.exit, taken_reads, taken, ends_block, backward, between, set);
    const OneSidedProgram program{c, taken_reads, taken, ends_block, backward, between};
    const State start = OneSidedProgram::Start();
    Process ahead{program.code}, plain{program.code, Process::Kind::Plain}, steps{program.code};
    const auto run = [&](Process& process, bool step = false) {
        if (set) {
            process.on_fault = [&process] { process.jit->SetPstate(0x90000000); };  // less: other sides than equal, or than greater
        }
        return process.Run(OneSidedProgram::kPC, start, step);
    };
    const State expected = run(steps, true);
    const size_t events = between ? 2 : 1;
    REQUIRE(steps.seen.size() == events);
    REQUIRE(run(plain) == expected);
    REQUIRE(plain.SawTheSame(steps));
    REQUIRE(plain.seen.back().pstate == steps.seen.back().pstate);

    // Neither side is translated at first, so nothing is linked; then both are; then the links are taken back, and made again.
    for (const bool linked : {false, true, true, false, true}) {
        CAPTURE(linked);
        if (!linked) {
            ahead.jit->InvalidateCacheRange(kCode + program.taken_at * 4, 4 * 4);
            ahead.jit->InvalidateCacheRange(kCode + program.other_at * 4, 4 * 4);
        }
        REQUIRE(run(ahead) == expected);
        REQUIRE(ahead.SawTheSame(steps));
        REQUIRE(ahead.seen.size() == events);
        const bool right = ahead.seen.back().pstate == steps.seen.back().pstate;
        if (taken == taken_reads || set) {
            REQUIRE(right);
        } else if (!between && linked) {
            REQUIRE(right == !OneSidedProgram::LeavesOut(c, taken_reads, ends_block, backward));
        }
    }
    // A stop that is asked for between the compare and the exit
    if (between == kLoadX11) {
        ahead.env.never_faults = steps.env.never_faults = true;
        ahead.env.halts = true;
        const State without_faults = run(steps, true);
        for (int n = 0; n < 2; n++) {
            REQUIRE(run(ahead) == without_faults);
            REQUIRE(ahead.SawTheSame(steps));
        }
    }
}

// The same from saved blocks, whose exits are linked when they are loaded, and then with the two sides changed for each other
TEST_CASE("Flags ahead: one side of an exit reads the flags, saved blocks", "[a64][flags-ahead]") {
    const OneSided c = GENERATE(from_range(kOneSided));
    const bool taken_reads = GENERATE(false, true), taken = GENERATE(false, true), ends_block = GENERATE(false, true), backward = GENERATE(false, true);
    const bool from_region = GENERATE(false, true);
    CAPTURE(c.compare, c.exit, taken_reads, taken, ends_block, backward, from_region);
    const OneSidedProgram program{c, taken_reads, taken, ends_block, backward, 0}, changed{c, !taken_reads, taken, ends_block, backward, 0};
    const State start = OneSidedProgram::Start();
    const u64 end = kCode + program.code.size() * 4;
    const File file{std::tmpfile(), &std::fclose};
    std::vector<u8> data;
    {
        Process builder{program.code};
        const auto pretranslate = [&] {
            std::vector<u64> successors;
            for (const u64 pc : {OneSidedProgram::kPC, kCode + program.taken_at * 4, kCode + program.other_at * 4}) {
                REQUIRE(builder.jit->PretranslateCollect(pc, successors));
            }
        };
        if (from_region) {
            u64 area = 0, pool_begin = 0, pool_end = 0;
            A64::Jit::ImageAreaLayout(*builder.shared, area, pool_begin, pool_end);
            REQUIRE(A64::Jit::BeginImageRegion(*builder.shared, 0, 8 << 20, pool_begin, 0x10000));
            pretranslate();
            REQUIRE(A64::Jit::SaveImageRegion(*builder.shared, file.get(), kKey, 1) > 0);
            REQUIRE(std::fflush(file.get()) == 0);
            A64::Jit::EndImageRegion(*builder.shared);
        } else {
            pretranslate();
            data.resize(A64::Jit::SaveImageCache(*builder.shared, file.get(), kKey, 1, std::vector<std::pair<u64, u64>>{{kCode, end}}));
            REQUIRE(!data.empty());
            std::rewind(file.get());
            REQUIRE(std::fread(data.data(), 1, data.size(), file.get()) == data.size());
        }
    }
    Process ahead{program.code}, steps{program.code};
    REQUIRE((from_region ? A64::Jit::LoadImageRegion(*ahead.shared, fileno(file.get()), 0, kKey, 1)
                         : A64::Jit::LoadImageCache(*ahead.shared, data.data(), data.size(), kKey, 1)) == 3);
    REQUIRE(A64::Jit::ActivateCachedRange(*ahead.shared, kCode, end) == 3);
    const auto check = [&](bool reads) {
        const State expected = steps.Run(OneSidedProgram::kPC, start, true);
        std::array<bool, 3> right;
        for (bool& r : right) {
            REQUIRE(ahead.Run(OneSidedProgram::kPC, start) == expected);
            REQUIRE(ahead.SawTheSame(steps));
            r = ahead.seen.back().pstate == steps.seen.back().pstate;
            REQUIRE((r || !reads));
        }
        // The fault of the first run has its block translated again. The file's jumps to it use the dispatcher from then on.
        return from_region ? right.front() : right.back();
    };
    REQUIRE(check(taken == taken_reads) == (taken == taken_reads || !OneSidedProgram::LeavesOut(c, taken_reads, ends_block, backward)));
    ahead.env.code = steps.env.code = changed.code;
    for (const size_t at : {program.taken_at, program.other_at}) {
        ahead.jit->InvalidateCacheRange(kCode + at * 4, 4 * 4);
        steps.jit->InvalidateCacheRange(kCode + at * 4, 4 * 4);
    }
    check(taken != taken_reads);
}

// Old flags outside a fault: only after a fault that showed them, until the next write, and a handler can set others.
TEST_CASE("Flags ahead: stops after a fault", "[a64][flags-ahead]") {
    const bool backward = GENERATE(false, true), faults = GENERATE(false, true), set = GENERATE(false, true), replace = GENERATE(false, true);
    if (replace && !(faults && set)) {
        return;  // without set it reads the old flags, which check_unread_flags stops
    }
    CAPTURE(backward, faults, set, replace);
    // cmp x2, x3; ldr x6, [x9]; b target    target: add x0, x0, #1; cmp x0, #1; ldr x6, [x9]; b +2; svc; cset x4, eq; svc
    const size_t compare_at = backward ? 12 : 0, target_at = backward ? 0 : 4;
    std::vector<u32> code(20, kSvc);
    code[compare_at] = 0xEB03005F;
    code[compare_at + 1] = 0xF9400126;
    code[compare_at + 2] = 0x14000000 | (static_cast<u32>(target_at - compare_at - 2) & 0x03FFFFFF);
    const std::vector<u32> target{0x91000400, 0xF100041F, 0xF9400126, 0x14000002, kSvc, kCsetX4Eq, kSvc};
    std::copy(target.begin(), target.end(), code.begin() + target_at);
    const u64 start_pc = kCode + compare_at * 4, target_pc = kCode + target_at * 4;
    constexpr u32 kSet = 0x90000000, kEqual = 0x60000000, kGreater = 0x20000000;

    Process process{code};
    State start{};
    start.regs[2] = start.regs[3] = 7;
    start.regs[0] = 5;
    for (int run = 0; run < 3; run++) {
        CAPTURE(run);
        process.env.code = code;
        process.jit->InvalidateCacheRange(target_pc, 8);
        if (run != 0) {  // the exit is linked
            process.env.halts = false;
            process.Run(start_pc, start);
        }
        process.env.halts = true;
        process.env.never_faults = !faults;
        if (faults) {
            process.on_fault = [&] {
                if (set) {
                    process.jit->SetPstate(kSet);
                }
                if (replace) {
                    process.env.code[target_at] = 0xD53B4205;  // mrs x5, nzcv
                    process.jit->InvalidateCacheRange(target_pc, 4);
                }
            };
        }
        const State end = process.Run(start_pc, start);
        process.env.never_faults = false;
        REQUIRE(end.regs[4] == 0);  // the cset's
        REQUIRE(end.regs[5] == (replace ? kSet : 0));
        const u32 at_fault = faults ? process.seen.at(0).pstate : kEqual;
        REQUIRE(process.seen.size() == (faults ? 2 : 0));
        if (faults) {
            REQUIRE(at_fault != kEqual);  // old ones
            REQUIRE(process.seen[1].pstate == kGreater);
        }
        size_t at_target = 0, after = 0;
        for (const Process::Seen& stop : process.stopped) {
            if (stop.pc == target_pc) {
                at_target++;
                REQUIRE(stop.pstate == (!faults ? kEqual : set ? kSet : at_fault));
            } else {
                after++;
                REQUIRE(stop.pstate == kGreater);
            }
        }
        REQUIRE((after > 0 || run != 0));  // forward, linked blocks don't look for a halt
        REQUIRE((at_target > 0 || (run != 0 && !backward)));
    }
}

// One thread runs from a compare into code that another thread keeps replacing: it finds the flags of the compare, or the old
// code. check_unread_flags stops it otherwise.
TEST_CASE("Flags ahead: a target that another thread replaces", "[a64][flags-ahead]") {
    Process process{CompareAndGo(kWrites)};
    // Both versions are one word apart: cmp x0, #1 or cset x4, eq at the second instruction, then cset x4, eq
    std::atomic<bool> stop = false;
    std::thread other{[&] {
        size_t changes = 0;
        for (bool reads = true; !stop; reads = !reads) {
            __atomic_store_n(&process.env.code[5], reads ? kCsetX4Eq : 0xF100041F, __ATOMIC_RELEASE);
            A64::Jit::InvalidateCacheRange(*process.shared, kCode + 5 * 4, 4);
            if (++changes % 8 == 0) {  // a translation of code that changes meanwhile is thrown away: leave time for one
                std::this_thread::sleep_for(std::chrono::microseconds{100});
            }
        }
    }};
    size_t old = 0, right = 0;
    for (size_t i = 0; i < 20000 || old == 0 || right == 0; i++) {
        REQUIRE(i < 100'000'000);
        const u64 x4 = RunEqual(process);
        (x4 == 1 ? right : old)++;
    }
    stop = true;
    other.join();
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

TEST_CASE("Flags ahead: saved blocks with other code after them", "[a64][flags-ahead]") {
    // The compare's block is good for any code at its target, after it or before it
    const auto [compare_at, target_at] = GENERATE(table<size_t, size_t>({{0, 4}, {900, 0}}));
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
            REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, compare, compare + 4 * 4) == 1);  // the rest is something else
            REQUIRE(RunEqual(process, compare) == 1);
        }
        {
            Process process{reads};
            load(process);
            A64::Jit::DiscardCachedRange(*process.shared, target + 4, target + 8);
            REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, end) == 1);
            REQUIRE(RunEqual(process, compare) == 1);
        }
    }
}
