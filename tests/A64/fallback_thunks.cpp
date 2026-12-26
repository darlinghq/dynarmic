/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

// The thunks through which translated code calls the memory callbacks: every one gets its arguments and its result to
// the right places and leaves the other registers alone, whatever the callback does to them.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

#include <catch2/catch_test_macros.hpp>
#include <mcl/stdint.hpp>
#include <xbyak/xbyak.h>

// a64_emit_x64.h needs the complete type
#include "dynarmic/ir/basic_block.h"

#include "dynarmic/backend/x64/a64_emit_x64.h"
#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/callback.h"
#include "dynarmic/interface/A64/a64.h"

namespace Dynarmic::Backend::X64 {

struct FallbackThunkTest {
    static const FallbackTable& Reads(const A64EmitX64& e) { return e.read_fallbacks; }
    static const FallbackTable& Writes(const A64EmitX64& e) { return e.write_fallbacks; }
    static const FallbackTable& ExclusiveWrites(const A64EmitX64& e) { return e.exclusive_write_fallbacks; }
};

}  // namespace Dynarmic::Backend::X64

using namespace Dynarmic;
using namespace Dynarmic::Backend::X64;

namespace {

using Vector = A64::Vector;

constexpr Vector kResult{0x8899AABBCCDDEEFF, 0xF0E1D2C3B4A59687};

struct Env final : A64::UserCallbacks {
    size_t calls = 0;
    size_t bitsize = 0;
    bool aligned = false;
    u64 address = 0;
    Vector value{}, expected{};

    // what a called function may do to the registers
    __attribute__((noinline)) void Called(size_t size, u64 vaddr, Vector v = {}, Vector e = {}) {
        calls++;
        bitsize = size;
        address = vaddr;
        value = v;
        expected = e;
        alignas(16) volatile char on_stack[16];
        std::uintptr_t p = reinterpret_cast<std::uintptr_t>(on_stack);
        std::uintptr_t frame = reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0));
        aligned = p % 16 == 0 && frame % 16 == 0;
        asm volatile(
            "pcmpeqd %%xmm0, %%xmm0; movdqa %%xmm0, %%xmm1; movdqa %%xmm0, %%xmm2; movdqa %%xmm0, %%xmm3;"
            "movdqa %%xmm0, %%xmm4; movdqa %%xmm0, %%xmm5; movdqa %%xmm0, %%xmm6; movdqa %%xmm0, %%xmm7;"
            "movdqa %%xmm0, %%xmm8; movdqa %%xmm0, %%xmm9; movdqa %%xmm0, %%xmm10; movdqa %%xmm0, %%xmm11;"
            "movdqa %%xmm0, %%xmm12; movdqa %%xmm0, %%xmm13; movdqa %%xmm0, %%xmm14; movdqa %%xmm0, %%xmm15;"
            "mov $-1, %%rax; mov %%rax, %%rcx; mov %%rax, %%rdx; mov %%rax, %%rsi; mov %%rax, %%rdi;"
            "mov %%rax, %%r8; mov %%rax, %%r9; mov %%rax, %%r10; mov %%rax, %%r11"
            :
            :
            : "rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11", "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4",
              "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
    }

    std::optional<u32> MemoryReadCode(u64) override { return std::nullopt; }
    u8 MemoryRead8(u64 a) override { return Called(8, a), static_cast<u8>(kResult[0]); }
    u16 MemoryRead16(u64 a) override { return Called(16, a), static_cast<u16>(kResult[0]); }
    u32 MemoryRead32(u64 a) override { return Called(32, a), static_cast<u32>(kResult[0]); }
    u64 MemoryRead64(u64 a) override { return Called(64, a), kResult[0]; }
    Vector MemoryRead128(u64 a) override { return Called(128, a), kResult; }
    void MemoryWrite8(u64 a, u8 v) override { Called(8, a, {v, 0}); }
    void MemoryWrite16(u64 a, u16 v) override { Called(16, a, {v, 0}); }
    void MemoryWrite32(u64 a, u32 v) override { Called(32, a, {v, 0}); }
    void MemoryWrite64(u64 a, u64 v) override { Called(64, a, {v, 0}); }
    void MemoryWrite128(u64 a, Vector v) override { Called(128, a, v); }
    bool MemoryWriteExclusive8(u64 a, u8 v, u8 e) override { return Called(8, a, {v, 0}, {e, 0}), true; }
    bool MemoryWriteExclusive16(u64 a, u16 v, u16 e) override { return Called(16, a, {v, 0}, {e, 0}), true; }
    bool MemoryWriteExclusive32(u64 a, u32 v, u32 e) override { return Called(32, a, {v, 0}, {e, 0}), true; }
    bool MemoryWriteExclusive64(u64 a, u64 v, u64 e) override { return Called(64, a, {v, 0}, {e, 0}), true; }
    bool MemoryWriteExclusive128(u64 a, Vector v, Vector e) override { return Called(128, a, v, e), true; }

    void InterpreterFallback(u64, size_t) override {}
    void CallSVC(u32) override {}
    void ExceptionRaised(u64, A64::Exception) override {}
    void AddTicks(u64) override {}
    u64 GetTicksRemaining() override { return 0; }
    u64 GetCNTPCT() override { return 0; }
};

struct Registers {
    std::array<u64, 16> gpr{};
    std::array<Vector, 16> xmm{};
    bool operator==(const Registers&) const = default;
};

// call(function, in, out) with all registers but rsp from *in, and afterwards into *out
struct Caller : Xbyak::CodeGenerator {
    Xbyak::Label function, saved_rax;

    Caller() {
        using namespace Xbyak::util;
        const std::array callee_saved{rbx, rbp, r12, r13, r14, r15};
        for (const auto& r : callee_saved) {
            push(r);
        }
        push(rdx);
        mov(ptr[rip + function], rdi);
        for (int i = 0; i < 16; i++) {
            movups(Xbyak::Xmm(i), ptr[rsi + offsetof(Registers, xmm) + i * 16]);
        }
        for (int i = 0; i < 16; i++) {
            if (i != 4 && i != 6) {
                mov(Xbyak::Reg64(i), ptr[rsi + i * 8]);
            }
        }
        mov(rsi, ptr[rsi + 6 * 8]);
        call(ptr[rip + function]);
        mov(ptr[rip + saved_rax], rax);
        mov(rax, ptr[rsp]);
        for (int i = 0; i < 16; i++) {
            movups(ptr[rax + offsetof(Registers, xmm) + i * 16], Xbyak::Xmm(i));
        }
        for (int i = 1; i < 16; i++) {
            if (i != 4) {
                mov(ptr[rax + i * 8], Xbyak::Reg64(i));
            }
        }
        mov(rcx, ptr[rip + saved_rax]);
        mov(ptr[rax], rcx);
        pop(rdx);
        for (auto r = callee_saved.rbegin(); r != callee_saved.rend(); ++r) {
            pop(*r);
        }
        ret();
        align(8);
        L(function);
        dq(0);
        L(saved_rax);
        dq(0);
        ready();
    }
};

u64 Low(size_t bitsize, u64 value) {
    return bitsize >= 64 ? value : value & ((u64{1} << bitsize) - 1);
}

}  // namespace

TEST_CASE("A64: thunks of the memory callbacks", "[a64]") {
    Env env;
    A64::UserConfig conf{&env};
    BlockOfCode code{RunCodeCallbacks{std::make_unique<SimpleCallback>(+[] {}), std::make_unique<SimpleCallback>(+[] {}), std::make_unique<SimpleCallback>(+[] {}), false},
                     JitStateInfo{A64JitState{}}, 8 * 1024 * 1024, [](BlockOfCode&) {}};
    A64EmitX64 emitter{code, conf, nullptr};

    Registers in;
    for (size_t i = 0; i < 16; i++) {
        in.gpr[i] = i == 4 ? 0 : 0x91A2B3C4D5E6F708 + i * 0x0101010101010101;
        in.xmm[i] = {0x1020304050607080 + i * 0x0101010101010101, 0xA0B0C0D0E0F00010 + i * 0x0101010101010101};
    }

    Caller caller;
    const auto call = caller.getCode<void (*)(void (*)(), const Registers*, Registers*)>();
    size_t thunks = 0;
    enum { Read, Write, ExclusiveWrite };
    const auto test = [&](const FallbackTable& table, int kind) {
        for (const auto& [key, thunk] : table) {
            const auto [ordered, bitsize, vaddr, value] = key;
            Registers out;
            env.calls = 0;
            call(thunk, &in, &out);
            thunks++;

            bool ok = env.calls == 1 && env.bitsize == bitsize && env.aligned && env.address == in.gpr[vaddr];
            Registers want = in;
            if (kind == Read) {
                if (bitsize == 128) {
                    want.xmm[value] = kResult;
                } else {
                    want.gpr[value] = Low(bitsize, kResult[0]);
                }
            } else {
                ok &= env.value == (bitsize == 128 ? in.xmm[value] : Vector{Low(bitsize, in.gpr[value]), 0});
            }
            if (kind == ExclusiveWrite) {
                ok &= env.expected == (bitsize == 128 ? Vector{in.gpr[0], in.gpr[2]} : Vector{Low(bitsize, in.gpr[0]), 0});
                want.gpr[0] = 1;
                out.gpr[0] &= 0xFF;  // a bool
            }
            ok &= out == want;
            if (!ok) {
                CAPTURE(kind, ordered, bitsize, vaddr, value, env.calls, env.bitsize, env.aligned, env.address, in.gpr, out.gpr, env.value, env.expected);
                CHECK(ok);
            }
        }
    };
    test(FallbackThunkTest::Reads(emitter), Read);
    test(FallbackThunkTest::Writes(emitter), Write);
    test(FallbackThunkTest::ExclusiveWrites(emitter), ExclusiveWrite);
    // 14 address registers; 16 vector registers, or 14 general ones for each of four sizes
    CHECK(thunks == 3 * 2 * 14 * (16 + 4 * 14));
}
