/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

// Chains of scalar floating-point instructions: within a block a value goes from one instruction to the next without
// a trip through the 128-bit guest register. Random sequences run as one block and one instruction at a time (where every
// value does go through the guest register) and have to leave the same state, including the zeroes above each scalar and FPSR.

#include <array>
#include <bit>
#include <cstring>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>
#include <mcl/stdint.hpp>

#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;

namespace {

constexpr u64 kCode = 0x10000;
constexpr u64 kUnmapped = 0x1000;  // below vm.mmap_min_addr: accesses fault and the callbacks do them
constexpr size_t kMemorySize = 256;

struct Env final : A64::UserCallbacks {
    std::vector<u32> code;
    std::array<u8, kMemorySize> unmapped{};

    template<typename T>
    T Read(u64 a) {
        T v;
        std::memcpy(&v, a - kUnmapped < kMemorySize ? &unmapped[a - kUnmapped] : reinterpret_cast<const void*>(a), sizeof v);
        return v;
    }
    template<typename T>
    void Write(u64 a, T v) {
        std::memcpy(a - kUnmapped < kMemorySize ? &unmapped[a - kUnmapped] : reinterpret_cast<void*>(a), &v, sizeof v);
    }

    std::optional<u32> MemoryReadCode(u64 pc) override {
        const u64 i = (pc - kCode) / 4;
        return i < code.size() ? code[i] : 0x14000000;  // b .
    }
    u8 MemoryRead8(u64 a) override { return Read<u8>(a); }
    u16 MemoryRead16(u64 a) override { return Read<u16>(a); }
    u32 MemoryRead32(u64 a) override { return Read<u32>(a); }
    u64 MemoryRead64(u64 a) override { return Read<u64>(a); }
    A64::Vector MemoryRead128(u64 a) override { return Read<A64::Vector>(a); }
    void MemoryWrite8(u64 a, u8 v) override { Write(a, v); }
    void MemoryWrite16(u64 a, u16 v) override { Write(a, v); }
    void MemoryWrite32(u64 a, u32 v) override { Write(a, v); }
    void MemoryWrite64(u64 a, u64 v) override { Write(a, v); }
    void MemoryWrite128(u64 a, A64::Vector v) override { Write(a, v); }
    void InterpreterFallback(u64 pc, size_t) override { FAIL(fmt::format("interpreted {:08x}", code.at((pc - kCode) / 4))); }
    void CallSVC(u32) override { FAIL("svc"); }
    void ExceptionRaised(u64 pc, A64::Exception) override { FAIL(fmt::format("exception {:08x}", code.at((pc - kCode) / 4))); }
    void AddTicks(u64 n) override { ticks -= std::min(n, ticks); }
    u64 GetTicksRemaining() override { return ticks; }
    u64 GetCNTPCT() override { return 0; }

    u64 ticks = 0;
};

struct State {
    std::array<u64, 31> regs{};
    std::array<A64::Vector, 32> vecs{};
    u32 pstate = 0, fpsr = 0;
    std::array<u8, kMemorySize> memory{}, unmapped{};

    bool operator==(const State&) const = default;
};

struct Machine {
    Env env;
    ExclusiveMonitor monitor{1};
    std::optional<A64::Jit> jit;
    alignas(16) std::array<u8, kMemorySize> memory{};

    explicit Machine(bool pinned) {
        A64::UserConfig conf{&env};
        conf.global_monitor = &monitor;
        conf.fastmem_pointer = 0;
        conf.fastmem_address_space_bits = 47;
        conf.silently_mirror_fastmem = false;
        conf.fastmem_unchecked = pinned;
        conf.recompile_on_fastmem_failure = false;
        conf.check_halt_on_memory_access = true;
        if (pinned) {
            conf.pinned_regs = {32, 0, 1, 8};
        }
        conf.code_cache_size = 16 << 20;
        jit.emplace(conf);
    }

    State Run(const std::vector<u32>& code, const State& start, u32 fpcr, bool one_at_a_time) {
        env.code = code;
        env.unmapped = start.unmapped;
        memory = start.memory;
        jit->ClearCache();
        auto regs = start.regs;
        regs[4] = reinterpret_cast<u64>(memory.data());
        regs[5] = kUnmapped;
        jit->SetRegisters(regs);
        jit->SetVectors(start.vecs);
        jit->SetPstate(start.pstate);
        jit->SetFpcr(fpcr);
        jit->SetFpsr(0);
        jit->SetPC(kCode);
        if (one_at_a_time) {
            for (size_t i = 0; i < code.size(); i++) {
                env.ticks = 1;
                jit->Step();
            }
        } else {
            env.ticks = code.size();
            jit->Run();
        }
        REQUIRE(jit->GetPC() == kCode + code.size() * 4);
        State end{jit->GetRegisters(), jit->GetVectors(), jit->GetPstate(), jit->GetFpsr(), memory, env.unmapped};
        end.regs[4] = end.regs[5] = 0;
        return end;
    }
};

struct Form {
    u32 bits;
    u32 random;  // these bits take any value
};

constexpr u32 kRd = 3, kRn = 3 << 5, kRm = 3 << 16, kRa = 3 << 10;  // v0 to v3: long chains
constexpr u32 kDouble = 1 << 22, kX = 1u << 31;

constexpr Form kForms[] = {
    {0x1E204000, kDouble | kRn | kRd},  // fmov
    {0x1E20C000, kDouble | kRn | kRd},  // fabs
    {0x1E214000, kDouble | kRn | kRd},  // fneg
    {0x1E21C000, kDouble | kRn | kRd},  // fsqrt
    {0x1E244000, kDouble | kRn | kRd | 7 << 15},  // frint*, one of them unallocated (skipped below)
    {0x1E22C000, kRn | kRd},  // fcvt d, s
    {0x1E624000, kRn | kRd},  // fcvt s, d
    {0x1E23C000, kDouble | kRn | kRd},  // fcvt h, s or d
    {0x1EE24000, kRn | kRd},  // fcvt s, h
    {0x1EE2C000, kRn | kRd},  // fcvt d, h
    {0x1E200800, kDouble | kRm | kRn | kRd},  // fmul
    {0x1E201800, kDouble | kRm | kRn | kRd},  // fdiv
    {0x1E202800, kDouble | kRm | kRn | kRd},  // fadd
    {0x1E203800, kDouble | kRm | kRn | kRd},  // fsub
    {0x1E204800, kDouble | kRm | kRn | kRd | 3 << 12},  // fmax, fmin, fmaxnm, fminnm
    {0x1E208800, kDouble | kRm | kRn | kRd},  // fnmul
    {0x1F000000, kDouble | kRm | kRa | kRn | kRd | 1 << 21 | 1 << 15},  // fmadd, fmsub, fnmadd, fnmsub
    {0x1E202000, kDouble | kRm | kRn | 1 << 4},  // fcmp, fcmpe
    {0x1E200C00, kDouble | kRm | kRn | kRd | 0xF000},  // fcsel
    {0x1E200400, kDouble | kRm | kRn | 0xF000 | 0x1F},  // fccmp, fccmpe
    {0x1E201000, kDouble | kRd | 0xFF << 13},  // fmov #imm
    {0x1E220000, kX | kDouble | kRn | kRd | 1 << 16},  // scvtf, ucvtf
    {0x1E380000, kX | kDouble | kRn | kRd | 1 << 16},  // fcvtzs, fcvtzu
    {0x1E200000, kX | kDouble | kRn | kRd | 3 << 19 | 1 << 16},  // fcvt{n,p,m,z}{s,u}
    {0x1E260000, kRn | kRd | 1 << 16},  // fmov between w and s
    {0x9E660000, kRn | kRd | 1 << 16},  // fmov between x and d
    {0x9EAE0000, kRn | kRd | 1 << 16},  // fmov between x and v.d[1]
    {0x7EA0D400, kDouble | kRm | kRn | kRd},  // fabd
    {0x5E20DC00, kDouble | kRm | kRn | kRd},  // fmulx
    {0x5E20FC00, kDouble | kRm | kRn | kRd | 1 << 23},  // frecps, frsqrts
    {0x5EA1D800, kDouble | kRn | kRd | 1 << 29},  // frecpe, frsqrte
    {0x7E30D800, kDouble | kRn | kRd},  // faddp (scalar)
    {0x0E20D400, 1 << 30 | kRm | kRn | kRd},  // fadd (vector), 32-bit elements
    {0x0EA01C00, 1 << 30 | kRm | kRn | kRd},  // orr (vector)
    {0x0E205800, 1 << 30 | kRn | kRd},  // cnt
    {0x5E040400, kRn | kRd | 3 << 19},  // mov s, v.s[i]
    {0x6E040400, kRn | kRd | 3 << 19},  // mov v.s[i], v.s[0]
    {0xBD400080, kRd | 3 << 10 | 1 << 5},  // ldr s, [x4 or x5, #imm]
    {0xFD400080, kRd | 3 << 10 | 1 << 5},  // ldr d
    {0x3DC00080, kRd | 3 << 10 | 1 << 5},  // ldr q
    {0xBD000080, kRd | 3 << 10 | 1 << 5},  // str s
    {0xFD000080, kRd | 3 << 10 | 1 << 5},  // str d
    {0x3D800080, kRd | 3 << 10 | 1 << 5},  // str q
    {0x6D400080, kRd | 3 << 10 | 1 << 15 | 1 << 5},  // ldp d
    {0x2D400080, kRd | 3 << 10 | 1 << 15 | 1 << 5},  // ldp s
};

bool Unpredictable(u32 insn) {
    const bool frint = (insn & 0xFFBC7C00) == 0x1E244000;
    if (frint && (insn >> 15 & 7) == 5) {
        return true;
    }
    const bool ldp = (insn & 0xBFC00000) == 0x2D400000;
    return ldp && (insn & 0x1F) == (insn >> 10 & 0x1F);
}

class Random {
public:
    explicit Random(u64 seed) : engine{seed} {}

    u64 operator()() { return engine(); }
    size_t Below(size_t n) { return engine() % n; }

    u32 Instruction() {
        for (;;) {
            const Form& form = kForms[Below(std::size(kForms))];
            const u32 insn = form.bits | (static_cast<u32>(engine()) & form.random);
            if (!Unpredictable(insn)) {
                return insn;
            }
        }
    }

    u32 Single() {
        constexpr u32 special[] = {0, 0x80000000, 0x3F800000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7FC12345, 0xFFC54321, 0x7F800001,
                                   0xFFA00000, 1, 0x80000001, 0x007FFFFF, 0x00800000, 0x7F7FFFFF, 0x3F000000, 0x4F000000, 0xCF000000};
        return Below(4) ? special[Below(std::size(special))] : static_cast<u32>(engine());
    }
    u64 Double() {
        constexpr u64 special[] = {0, 0x8000000000000000, 0x3FF0000000000000, 0x7FF0000000000000, 0xFFF0000000000000, 0x7FF8000000000000,
                                   0x7FF8123456789ABC, 0xFFFC000000000001, 0x7FF0000000000001, 0xFFF4000000000000, 1, 0x800FFFFFFFFFFFFF,
                                   0x0010000000000000, 0x7FEFFFFFFFFFFFFF, 0x3690000000000000, 0x47EFFFFFF0000000, 0x3FE0000000000000, 0x43E0000000000000};
        return Below(4) ? special[Below(std::size(special))] : engine();
    }
    u64 Element() { return Below(2) ? Double() : u64(Single()) << 32 | Single(); }

    u32 Fpcr() {
        if (Below(3) == 0) {
            return 0;
        }
        return static_cast<u32>(engine()) & (1 << 25 | 1 << 24 | 3 << 22);  // DN, FZ, RMode
    }

private:
    std::mt19937_64 engine;
};

std::string Describe(const std::vector<u32>& code, const State& a, const State& b) {
    std::string s;
    for (const u32 insn : code) {
        s += fmt::format("{:08x} ", insn);
    }
    for (size_t i = 0; i < 4; i++) {
        s += fmt::format("\nv{} {:016x}{:016x} {:016x}{:016x}  x{} {:016x} {:016x}", i, a.vecs[i][1], a.vecs[i][0], b.vecs[i][1], b.vecs[i][0], i, a.regs[i], b.regs[i]);
    }
    return s + fmt::format("\nfpsr {:08x} {:08x} pstate {:08x} {:08x}", a.fpsr, b.fpsr, a.pstate, b.pstate);
}

void Compare(bool pinned, u64 seed, size_t cases) {
    Machine block{pinned}, steps{pinned};
    Random random{seed};
    for (size_t k = 0; k < cases; k++) {
        std::vector<u32> code(1 + random.Below(20));
        for (u32& insn : code) {
            insn = random.Instruction();
        }
        State start;
        for (auto& v : start.vecs) {
            v = {random.Element(), random.Element()};
        }
        for (auto& r : start.regs) {
            r = random.Below(2) ? random() : random.Element();
        }
        for (size_t i = 0; i < kMemorySize; i += 8) {
            const u64 a = random.Element(), b = random.Element();
            std::memcpy(&start.memory[i], &a, 8);
            std::memcpy(&start.unmapped[i], &b, 8);
        }
        start.pstate = static_cast<u32>(random()) & 0xF0000000;
        const u32 fpcr = random.Fpcr();

        State a, b;
        const auto same = [&](const std::vector<u32>& c) {
            a = block.Run(c, start, fpcr, false);
            b = steps.Run(c, start, fpcr, true);
            // Exceptions of an operation whose result is overwritten are not recorded in a block (README: FPSR is approximate)
            const u32 fpsr = std::exchange(a.fpsr, b.fpsr);
            const bool equal = a == b && (fpsr & ~b.fpsr) == 0;
            a.fpsr = fpsr;
            return equal;
        };
        if (!same(code)) {
            for (size_t i = code.size(); i-- > 0;) {  // the instructions it takes
                std::vector<u32> shorter = code;
                shorter.erase(shorter.begin() + static_cast<std::ptrdiff_t>(i));
                if (!same(shorter)) {
                    code = shorter;
                }
            }
            same(code);
            INFO("case " << k << ", fpcr " << fmt::format("{:08x}", fpcr) << "\n" << Describe(code, a, b));
            FAIL("another state");
        }
    }
}

}  // namespace

TEST_CASE("A64: scalar floating-point chains leave the same state as single instructions", "[a64]") {
    Compare(true, 1, 20000);
    Compare(false, 2, 5000);
}
