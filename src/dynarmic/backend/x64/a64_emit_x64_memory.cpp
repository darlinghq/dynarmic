/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <cstring>
#include <initializer_list>
#include <map>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ostream.h>
#include <mcl/type_traits/integer_of_size.hpp>
#include <xbyak/xbyak.h>
#include <Zydis/Zydis.h>

#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/basic_block.h"

#include "dynarmic/backend/x64/a64_emit_x64.h"
#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/devirtualize.h"
#include "dynarmic/backend/x64/emit_x64_memory.h"
#include "dynarmic/backend/x64/exclusive_monitor_friend.h"
#include "dynarmic/backend/x64/perf_map.h"
#include "dynarmic/common/spin_lock_x64.h"
#include "dynarmic/common/x64_disassemble.h"
#include "dynarmic/interface/exclusive_monitor.h"

namespace Dynarmic::Backend::X64 {

using namespace Xbyak::util;

void A64EmitX64::GenMemory128Accessors() {
    code.align();
    memory_read_128 = code.getCurr<void (*)()>();
#ifdef _WIN32
    Devirtualize<&A64::UserCallbacks::MemoryRead128>(conf.callbacks).EmitCallWithReturnPointer(code, [&](Xbyak::Reg64 return_value_ptr, [[maybe_unused]] RegList args) {
        code.mov(code.ABI_PARAM3, code.ABI_PARAM2);
        code.sub(rsp, 8 + 16 + ABI_SHADOW_SPACE);
        code.lea(return_value_ptr, ptr[rsp + ABI_SHADOW_SPACE]);
    });
    code.movups(xmm1, xword[code.ABI_RETURN]);
    code.add(rsp, 8 + 16 + ABI_SHADOW_SPACE);
#else
    code.sub(rsp, 8);
    Devirtualize<&A64::UserCallbacks::MemoryRead128>(conf.callbacks).EmitCall(code);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.movq(xmm1, code.ABI_RETURN);
        code.pinsrq(xmm1, code.ABI_RETURN2, 1);
    } else {
        code.movq(xmm1, code.ABI_RETURN);
        code.movq(xmm2, code.ABI_RETURN2);
        code.punpcklqdq(xmm1, xmm2);
    }
    code.add(rsp, 8);
#endif
    code.ret();
    PerfMapRegister(memory_read_128, code.getCurr(), "a64_memory_read_128");

    code.align();
    memory_write_128 = code.getCurr<void (*)()>();
#ifdef _WIN32
    code.sub(rsp, 8 + 16 + ABI_SHADOW_SPACE);
    code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
    code.movaps(xword[code.ABI_PARAM3], xmm1);
    Devirtualize<&A64::UserCallbacks::MemoryWrite128>(conf.callbacks).EmitCall(code);
    code.add(rsp, 8 + 16 + ABI_SHADOW_SPACE);
#else
    code.sub(rsp, 8);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.movq(code.ABI_PARAM3, xmm1);
        code.pextrq(code.ABI_PARAM4, xmm1, 1);
    } else {
        code.movq(code.ABI_PARAM3, xmm1);
        code.punpckhqdq(xmm1, xmm1);
        code.movq(code.ABI_PARAM4, xmm1);
    }
    Devirtualize<&A64::UserCallbacks::MemoryWrite128>(conf.callbacks).EmitCall(code);
    code.add(rsp, 8);
#endif
    code.ret();
    PerfMapRegister(memory_write_128, code.getCurr(), "a64_memory_write_128");

    code.align();
    memory_exclusive_write_128 = code.getCurr<void (*)()>();
#ifdef _WIN32
    code.sub(rsp, 8 + 32 + ABI_SHADOW_SPACE);
    code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
    code.lea(code.ABI_PARAM4, ptr[rsp + ABI_SHADOW_SPACE + 16]);
    code.movaps(xword[code.ABI_PARAM3], xmm1);
    code.movaps(xword[code.ABI_PARAM4], xmm2);
    Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive128>(conf.callbacks).EmitCall(code);
    code.add(rsp, 8 + 32 + ABI_SHADOW_SPACE);
#else
    code.sub(rsp, 8);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.movq(code.ABI_PARAM3, xmm1);
        code.pextrq(code.ABI_PARAM4, xmm1, 1);
        code.movq(code.ABI_PARAM5, xmm2);
        code.pextrq(code.ABI_PARAM6, xmm2, 1);
    } else {
        code.movq(code.ABI_PARAM3, xmm1);
        code.punpckhqdq(xmm1, xmm1);
        code.movq(code.ABI_PARAM4, xmm1);
        code.movq(code.ABI_PARAM5, xmm2);
        code.punpckhqdq(xmm2, xmm2);
        code.movq(code.ABI_PARAM6, xmm2);
    }
    Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive128>(conf.callbacks).EmitCall(code);
    code.add(rsp, 8);
#endif
    code.ret();
    PerfMapRegister(memory_exclusive_write_128, code.getCurr(), "a64_memory_exclusive_write_128");
}

static bool OnlyAdds(const IR::Inst& add) {
    return !add.GetArg(0).IsImmediate() && add.GetArg(2).IsImmediate() && !add.GetArg(2).GetU1() && !add.HasAssociatedPseudoOperation();
}

void A64EmitX64::FindComputedAtUse(A64EmitContext& ctx) {
    for (const auto& inst : ctx.block) {
        const auto computes = [&](size_t arg, IR::Opcode op) {
            if (inst.GetArg(arg).IsImmediate()) {
                return false;
            }
            const IR::Inst* const value = inst.GetArg(arg).GetInst();
            return value->GetOpcode() == op && value->UseCount() == 1 && !value->GetArg(0).IsImmediate();
        };
        switch (inst.GetOpcode()) {
        case IR::Opcode::Add32:
        case IR::Opcode::Add64:
            if (OnlyAdds(inst) && computes(1, inst.GetOpcode() == IR::Opcode::Add64 ? IR::Opcode::LogicalShiftLeft64 : IR::Opcode::LogicalShiftLeft32)) {
                const IR::Inst* const shift = inst.GetArg(1).GetInst();
                if (shift->GetArg(1).IsImmediate() && shift->GetArg(1).GetU8() >= 1 && shift->GetArg(1).GetU8() <= 3) {
                    ctx.computed_at_use.push_back(shift);
                }
            }
            break;
        case IR::Opcode::CountLeadingZeros32:
        case IR::Opcode::CountLeadingZeros64:
            if (code.HasHostFeature(HostFeature::BMI1) && computes(0, inst.GetOpcode() == IR::Opcode::CountLeadingZeros64 ? IR::Opcode::ReverseBits64 : IR::Opcode::ReverseBits32)) {
                ctx.computed_at_use.push_back(inst.GetArg(0).GetInst());
            }
            break;
        default:
            break;
        }
    }
}

// x86Sim: address folding. An Add64(base, imm) whose every use is the address of a plain (not ordered, not exclusive)
// fastmem load or store becomes [base + imm] in each access: LDR/STR/LDUR/LDP/STP with an offset were an lea (or a
// mov + add) into another register before the access. Only with unchecked fastmem (no inline range check on the
// address) outside checked blocks. A fault of such an access is fixed up by FoldedFaultAdjust / GenFoldedFixups.
// An Add64(base, index) with one use, as such an address, is computed by the access: [base + index], or [base + index * 8] for a
// shifted index.
// X86SIM_A64_FOLD=0: off.
void A64EmitX64::FoldAddresses(A64EmitContext& ctx) {
    ctx.folded_adds.clear();
    static const bool enabled = [] { const char* e = std::getenv("X86SIM_A64_FOLD"); return !e || std::atoi(e) != 0; }();
    if (!enabled || !FastmemUnchecked(conf) || !exception_handler.SupportsFastmem() || ctx.checked_memory || (conf.check_halt_on_memory_access && !conf.fold_addresses_with_halt_check) || conf.page_table) {
        return;
    }
    ctx.folds_addresses = do_not_fastmem.empty();
    // Counts, per eligible Add64, its uses as such an address; it folds when that is all its uses
    std::vector<std::pair<const IR::Inst*, size_t>>& uses = fold_scratch;
    uses.clear();
    for (auto& inst : ctx.block) {
        size_t acc;
        switch (inst.GetOpcode()) {
        case IR::Opcode::A64ReadMemory8:
        case IR::Opcode::A64ReadMemory16:
        case IR::Opcode::A64ReadMemory32:
        case IR::Opcode::A64ReadMemory64:
        case IR::Opcode::A64ReadMemory128:
            acc = 2;
            break;
        case IR::Opcode::A64WriteMemory8:
        case IR::Opcode::A64WriteMemory16:
        case IR::Opcode::A64WriteMemory32:
        case IR::Opcode::A64WriteMemory64:
        case IR::Opcode::A64WriteMemory128:
            acc = 3;
            break;
        default:
            continue;
        }
        const IR::Value addr = inst.GetArg(1);
        if (addr.IsImmediate() || IsOrdered(inst.GetArg(acc).GetAccType()) || (!do_not_fastmem.empty() && !ShouldFastmem(ctx, &inst))) {
            continue;
        }
        const IR::Inst* add = addr.GetInst();
        if (add->GetOpcode() != IR::Opcode::Add64 || !OnlyAdds(*add)) {
            continue;
        }
        if (!add->GetArg(1).IsImmediate()) {
            if (add->UseCount() == 1) {
                ctx.computed_at_use.push_back(add);
            }
            continue;
        }
        const s64 d = static_cast<s64>(add->GetArg(1).GetImmediateAsU64());
        if (d == 0 || d <= -s64(0x7FFF'FFFF) || d > s64(0x7FFF'FFFF)) {
            continue;
        }
        bool found = false;
        for (auto& [a, n] : uses) {
            if (a == add) {
                n++;
                found = true;
                break;
            }
        }
        if (!found) {
            uses.emplace_back(add, 1);
        }
    }
    for (const auto& [a, n] : uses) {
        if (n == a->UseCount()) {
            ctx.folded_adds.emplace_back(a, static_cast<s32>(a->GetArg(1).GetImmediateAsU64()));
        }
    }
}

// x86Sim: see FoldedFaultAdjust. Entered by the fallback's ret with [rsp] = the access's resume rip and
// [rsp + 8] = what the register held that the fault handler put the address in.
void A64EmitX64::GenFoldedFixups() {
    if (!FastmemUnchecked(conf)) {
        return;
    }
    for (int i = 0; i < 16; i++) {
        if (i == 4 || i == 15) {  // rsp, r15 (the JitState) never hold an address
            continue;
        }
        code.align();
        folded_fixups[i] = code.getCurr<u64>();
        code.mov(Xbyak::Reg64{i}, code.qword[rsp + 8]);
        code.ret(8);
    }
}

void A64EmitX64::GenFastmemFallbacks() {
    // Every process has all of the ~6,000 thunks, so a thunk only moves its registers to and from the places of the
    // arguments and the result. Saving and restoring the caller-saved registers and calling the callback are done by
    // routines that the thunks share.
    struct SharedRoutines {
        const void* save;
        const void* restore;
    };
    std::map<std::optional<HostLoc>, SharedRoutines> save_restore;
    const auto emit_save_restore = [&](std::optional<HostLoc> except) {
        if (save_restore.contains(except)) {
            return;
        }
        SharedRoutines routines;
        // The stack at the entry of a thunk is as for any function. The return address into the thunk stays below the
        // saved registers, with 8 bytes for the alignment; a copy of it is used to return.
        code.align();
        routines.save = code.getCurr();
        code.lea(rsp, ptr[rsp - 8]);
        except ? ABI_PushCallerSaveRegistersAndAdjustStackExcept(code, *except) : ABI_PushCallerSaveRegistersAndAdjustStack(code);
        code.push(qword[rsp + ABI_CallerSaveStackSize(except) + 8]);
        code.ret();
        // Jumped to; returns to the caller of the thunk.
        code.align();
        routines.restore = code.getCurr();
        except ? ABI_PopCallerSaveRegistersAndAdjustStackExcept(code, *except) : ABI_PopCallerSaveRegistersAndAdjustStack(code);
        code.lea(rsp, ptr[rsp + 16]);
        code.ret();
        save_restore.emplace(except, routines);
    };
    const auto save_all = [&] { code.call(save_restore.at(std::nullopt).save); };
    const auto restore_all_and_return = [&] { code.jmp(save_restore.at(std::nullopt).restore, code.T_NEAR); };
    const auto save_except = [&](HostLoc loc) { code.call(save_restore.at(loc).save); };
    const auto restore_except_and_return = [&](HostLoc loc) { code.jmp(save_restore.at(loc).restore, code.T_NEAR); };

    const std::initializer_list<int> idxes{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const std::array<std::pair<size_t, ArgCallback>, 4> read_callbacks{{
        {8, Devirtualize<&A64::UserCallbacks::MemoryRead8>(conf.callbacks)},
        {16, Devirtualize<&A64::UserCallbacks::MemoryRead16>(conf.callbacks)},
        {32, Devirtualize<&A64::UserCallbacks::MemoryRead32>(conf.callbacks)},
        {64, Devirtualize<&A64::UserCallbacks::MemoryRead64>(conf.callbacks)},
    }};
    const std::array<std::pair<size_t, ArgCallback>, 4> write_callbacks{{
        {8, Devirtualize<&A64::UserCallbacks::MemoryWrite8>(conf.callbacks)},
        {16, Devirtualize<&A64::UserCallbacks::MemoryWrite16>(conf.callbacks)},
        {32, Devirtualize<&A64::UserCallbacks::MemoryWrite32>(conf.callbacks)},
        {64, Devirtualize<&A64::UserCallbacks::MemoryWrite64>(conf.callbacks)},
    }};
    const std::array<std::pair<size_t, ArgCallback>, 4> exclusive_write_callbacks{{
        {8, Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive8>(conf.callbacks)},
        {16, Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive16>(conf.callbacks)},
        {32, Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive32>(conf.callbacks)},
        {64, Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive64>(conf.callbacks)},
    }};

    emit_save_restore(std::nullopt);
    emit_save_restore(HostLoc::RAX);
    for (int idx : idxes) {
        emit_save_restore(HostLocXmmIdx(idx));
        if (idx != 4 && idx != 15) {
            emit_save_restore(HostLocRegIdx(idx));
        }
    }

    // The callbacks by (ordered, bit size): address in ABI_PARAM2, value in ABI_PARAM3 or xmm1, expected value of an
    // exclusive write in rax or rdx:rax; the result is in ABI_RETURN or xmm1.
    std::map<std::pair<bool, size_t>, const void*> call_read, call_write, call_exclusive_write;
    const auto emit_shared_call = [&](auto& routines, bool ordered, size_t bitsize, auto&& before, auto&& call, auto&& after) {
        code.align();
        routines[{ordered, bitsize}] = code.getCurr();
        code.sub(rsp, 8);
        before();
        EmitFallbackPinnedStore();
        call();
        EmitFallbackPinnedLoad();
        after();
        code.add(rsp, 8);
        code.ret();
    };
    for (bool ordered : {false, true}) {
        const auto fence = [&] {
            if (ordered) {
                code.mfence();
            }
        };
        const auto nothing = [] {};
        emit_shared_call(call_read, ordered, 128, fence, [&] { code.call(memory_read_128); }, nothing);
        emit_shared_call(call_write, ordered, 128, nothing, [&] { code.call(memory_write_128); }, fence);
        emit_shared_call(
            call_exclusive_write, ordered, 128, [&] {
                if (code.HasHostFeature(HostFeature::SSE41)) {
                    code.movq(xmm2, rax);
                    code.pinsrq(xmm2, rdx, 1);
                } else {
                    code.movq(xmm2, rax);
                    code.movq(xmm0, rdx);
                    code.punpcklqdq(xmm2, xmm0);
                }
            },
            [&] { code.call(memory_exclusive_write_128); }, nothing);
        for (const auto& [bitsize, callback] : read_callbacks) {
            emit_shared_call(call_read, ordered, bitsize, fence, [&, &callback = callback] { callback.EmitCall(code); }, nothing);
        }
        for (const auto& [bitsize, callback] : write_callbacks) {
            emit_shared_call(
                call_write, ordered, bitsize, [&, bitsize = bitsize] { code.ZeroExtendFrom(bitsize, code.ABI_PARAM3); },
                [&, &callback = callback] { callback.EmitCall(code); }, fence);
        }
        for (const auto& [bitsize, callback] : exclusive_write_callbacks) {
            emit_shared_call(
                call_exclusive_write, ordered, bitsize, [&, bitsize = bitsize] {
                    code.ZeroExtendFrom(bitsize, code.ABI_PARAM3);
                    code.mov(code.ABI_PARAM4, rax);
                    code.ZeroExtendFrom(bitsize, code.ABI_PARAM4);
                },
                [&, &callback = callback] { callback.EmitCall(code); }, nothing);
        }
    }

    // vaddr and value to ABI_PARAM2 and ABI_PARAM3
    const auto move_arguments = [&](int vaddr_idx, int value_idx) {
        if (vaddr_idx == code.ABI_PARAM3.getIdx() && value_idx == code.ABI_PARAM2.getIdx()) {
            code.xchg(code.ABI_PARAM2, code.ABI_PARAM3);
        } else if (vaddr_idx == code.ABI_PARAM3.getIdx()) {
            code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
            if (value_idx != code.ABI_PARAM3.getIdx()) {
                code.mov(code.ABI_PARAM3, Xbyak::Reg64{value_idx});
            }
        } else {
            if (value_idx != code.ABI_PARAM3.getIdx()) {
                code.mov(code.ABI_PARAM3, Xbyak::Reg64{value_idx});
            }
            if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
            }
        }
    };
    const auto start_thunk = [&](FallbackTable& table, bool ordered, size_t bitsize, int vaddr_idx, int value_idx) {
        code.align();
        table[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)] = code.getCurr<void (*)()>();
    };
    const auto end_thunk = [&](FallbackTable& table, const char* name, bool ordered, size_t bitsize, int vaddr_idx, int value_idx) {
        if (PerfMapEnabled()) {
            PerfMapRegister(table[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)], code.getCurr(), fmt::format("a64_{}_fallback_{}", name, bitsize));
        }
    };

    for (bool ordered : {false, true}) {
        for (int vaddr_idx : idxes) {
            if (vaddr_idx == 4 || vaddr_idx == 15) {
                continue;
            }

            for (int value_idx : idxes) {
                start_thunk(read_fallbacks, ordered, 128, vaddr_idx, value_idx);
                save_except(HostLocXmmIdx(value_idx));
                if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                    code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                }
                code.call(call_read.at({ordered, 128}));
                if (value_idx != 1) {
                    code.movaps(Xbyak::Xmm{value_idx}, xmm1);
                }
                restore_except_and_return(HostLocXmmIdx(value_idx));
                end_thunk(read_fallbacks, "read", ordered, 128, vaddr_idx, value_idx);

                start_thunk(write_fallbacks, ordered, 128, vaddr_idx, value_idx);
                save_all();
                if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                    code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                }
                if (value_idx != 1) {
                    code.movaps(xmm1, Xbyak::Xmm{value_idx});
                }
                code.call(call_write.at({ordered, 128}));
                restore_all_and_return();
                end_thunk(write_fallbacks, "write", ordered, 128, vaddr_idx, value_idx);

                start_thunk(exclusive_write_fallbacks, ordered, 128, vaddr_idx, value_idx);
                save_except(HostLoc::RAX);
                if (value_idx != 1) {
                    code.movaps(xmm1, Xbyak::Xmm{value_idx});
                }
                if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                    code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                }
                code.call(call_exclusive_write.at({ordered, 128}));
                restore_except_and_return(HostLoc::RAX);
                end_thunk(exclusive_write_fallbacks, "exclusive_write", ordered, 128, vaddr_idx, value_idx);

                if (value_idx == 4 || value_idx == 15) {
                    continue;
                }

                for (const size_t bitsize : {8, 16, 32, 64}) {
                    start_thunk(read_fallbacks, ordered, bitsize, vaddr_idx, value_idx);
                    save_except(HostLocRegIdx(value_idx));
                    if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                        code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                    }
                    code.call(call_read.at({ordered, bitsize}));
                    if (value_idx != code.ABI_RETURN.getIdx()) {
                        code.mov(Xbyak::Reg64{value_idx}, code.ABI_RETURN);
                    }
                    code.ZeroExtendFrom(bitsize, Xbyak::Reg64{value_idx});
                    restore_except_and_return(HostLocRegIdx(value_idx));
                    end_thunk(read_fallbacks, "read", ordered, bitsize, vaddr_idx, value_idx);

                    start_thunk(write_fallbacks, ordered, bitsize, vaddr_idx, value_idx);
                    save_all();
                    move_arguments(vaddr_idx, value_idx);
                    code.call(call_write.at({ordered, bitsize}));
                    restore_all_and_return();
                    end_thunk(write_fallbacks, "write", ordered, bitsize, vaddr_idx, value_idx);

                    start_thunk(exclusive_write_fallbacks, ordered, bitsize, vaddr_idx, value_idx);
                    save_except(HostLoc::RAX);
                    move_arguments(vaddr_idx, value_idx);
                    code.call(call_exclusive_write.at({ordered, bitsize}));
                    restore_except_and_return(HostLoc::RAX);
                    end_thunk(exclusive_write_fallbacks, "exclusive_write", ordered, bitsize, vaddr_idx, value_idx);
                }
            }
        }
    }
}

#define Axx A64
#define AxxJSO(field) JSO(field)
#include "dynarmic/backend/x64/emit_x64_memory.cpp.inc"
#undef AxxJSO
#undef Axx

void A64EmitX64::EmitA64ReadMemory8(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryRead<8, &A64::UserCallbacks::MemoryRead8>(ctx, inst);
}

void A64EmitX64::EmitA64ReadMemory16(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryRead<16, &A64::UserCallbacks::MemoryRead16>(ctx, inst);
}

void A64EmitX64::EmitA64ReadMemory32(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryRead<32, &A64::UserCallbacks::MemoryRead32>(ctx, inst);
}

void A64EmitX64::EmitA64ReadMemory64(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryRead<64, &A64::UserCallbacks::MemoryRead64>(ctx, inst);
}

void A64EmitX64::EmitA64ReadMemory128(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryRead<128, &A64::UserCallbacks::MemoryRead128>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory8(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<8, &A64::UserCallbacks::MemoryWrite8>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory16(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<16, &A64::UserCallbacks::MemoryWrite16>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory32(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<32, &A64::UserCallbacks::MemoryWrite32>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory64(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<64, &A64::UserCallbacks::MemoryWrite64>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory128(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<128, &A64::UserCallbacks::MemoryWrite64>(ctx, inst);
}

void A64EmitX64::EmitA64ClearExclusive(A64EmitContext&, IR::Inst*) {
    code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
}

void A64EmitX64::EmitA64ExclusiveReadMemory8(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<8, &A64::UserCallbacks::MemoryRead8>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<8, &A64::UserCallbacks::MemoryRead8>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveReadMemory16(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<16, &A64::UserCallbacks::MemoryRead16>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<16, &A64::UserCallbacks::MemoryRead16>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveReadMemory32(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<32, &A64::UserCallbacks::MemoryRead32>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<32, &A64::UserCallbacks::MemoryRead32>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveReadMemory64(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<64, &A64::UserCallbacks::MemoryRead64>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<64, &A64::UserCallbacks::MemoryRead64>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveReadMemory128(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<128, &A64::UserCallbacks::MemoryRead128>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<128, &A64::UserCallbacks::MemoryRead128>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory8(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<8, &A64::UserCallbacks::MemoryWriteExclusive8>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<8, &A64::UserCallbacks::MemoryWriteExclusive8>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory16(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<16, &A64::UserCallbacks::MemoryWriteExclusive16>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<16, &A64::UserCallbacks::MemoryWriteExclusive16>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory32(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<32, &A64::UserCallbacks::MemoryWriteExclusive32>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<32, &A64::UserCallbacks::MemoryWriteExclusive32>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory64(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<64, &A64::UserCallbacks::MemoryWriteExclusive64>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<64, &A64::UserCallbacks::MemoryWriteExclusive64>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory128(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<128, &A64::UserCallbacks::MemoryWriteExclusive128>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<128, &A64::UserCallbacks::MemoryWriteExclusive128>(ctx, inst);
    }
}

void A64EmitX64::EmitCheckMemoryAbort(A64EmitContext&, IR::Inst* inst, Xbyak::Label* end) {
    if (!conf.check_halt_on_memory_access) {
        return;
    }

    Xbyak::Label skip;

    const A64::LocationDescriptor current_location{IR::LocationDescriptor{inst->GetArg(0).GetU64()}};

    code.test(dword[r15 + JSO(halt_reason)], static_cast<u32>(HaltReason::MemoryAbort));
    if (end) {
        code.jz(*end, code.T_NEAR);
    } else {
        code.jz(skip, code.T_NEAR);
    }
    code.mov(rax, current_location.PC());
    code.mov(qword[r15 + JSO(pc)], rax);
    code.ForceReturnFromRunCode();
    code.L(skip);
}

}  // namespace Dynarmic::Backend::X64

// ---- LSE atomics (designgears/x86sim) --------------------------------------------------------------------------
// Inline lock-prefixed x86 on the fastmem address (r13 + vaddr). x86 locked RMWs are full barriers, so the
// acquire/release variants need nothing extra. Callback memory uses the embedder's compare-exchange.

namespace Dynarmic::Backend::X64 {

namespace {

u64 SizedRead(A64::UserCallbacks* cb, u64 vaddr, size_t log2) {
    switch (log2) {
    case 0: return cb->MemoryRead8(vaddr);
    case 1: return cb->MemoryRead16(vaddr);
    case 2: return cb->MemoryRead32(vaddr);
    default: return cb->MemoryRead64(vaddr);
    }
}

void SizedWrite(A64::UserCallbacks* cb, u64 vaddr, size_t log2, u64 value) {
    switch (log2) {
    case 0: cb->MemoryWrite8(vaddr, static_cast<u8>(value)); break;
    case 1: cb->MemoryWrite16(vaddr, static_cast<u16>(value)); break;
    case 2: cb->MemoryWrite32(vaddr, static_cast<u32>(value)); break;
    default: cb->MemoryWrite64(vaddr, value); break;
    }
}

s64 SignExtendSized(u64 v, size_t log2) {
    const int shift = 64 - (8 << log2);
    return static_cast<s64>(v << shift) >> shift;
}

u64 AtomicRMWFallback(A64::UserCallbacks* cb, u64 vaddr, u64 operand, u64 imm) {
    const size_t log2 = imm & 0xf;
    const size_t size = size_t{1} << log2;
    const u64 mask = log2 == 3 ? ~u64(0) : (u64(1) << (8 << log2)) - 1;
    u64 old = 0;
    operand &= mask;
    bool atomic = true;
    for (;;) {
        u64 nv = 0;
        switch (imm >> 4) {
        case 0: nv = old + operand; break;
        case 1: nv = old & ~operand; break;
        case 2: nv = old ^ operand; break;
        case 3: nv = old | operand; break;
        case 4: nv = SignExtendSized(old, log2) > SignExtendSized(operand, log2) ? old : operand; break;
        case 5: nv = SignExtendSized(old, log2) < SignExtendSized(operand, log2) ? old : operand; break;
        case 6: nv = old > operand ? old : operand; break;
        case 7: nv = old < operand ? old : operand; break;
        default: nv = operand; break;
        }
        if (!atomic) {
            SizedWrite(cb, vaddr, log2, nv);
            return old;
        }
        switch (cb->MemoryAtomicCompareExchange(vaddr, size, &old, &nv)) {
        case A64::AtomicCompareExchangeResult::Mismatch:
            continue;
        case A64::AtomicCompareExchangeResult::Unsupported:
            old = SizedRead(cb, vaddr, log2) & mask;
            atomic = false;
            continue;
        case A64::AtomicCompareExchangeResult::Exchanged:
        case A64::AtomicCompareExchangeResult::Abort:
            return old;
        }
    }
}

template<size_t log2>
u64 AtomicCASFallback(A64::UserCallbacks* cb, u64 vaddr, u64 expected, u64 desired) {
    const u64 mask = log2 == 3 ? ~u64(0) : (u64(1) << (8 << log2)) - 1;
    u64 old = expected & mask;
    if (cb->MemoryAtomicCompareExchange(vaddr, size_t{1} << log2, &old, &desired) ==
        A64::AtomicCompareExchangeResult::Unsupported) {
        old = SizedRead(cb, vaddr, log2) & mask;
        if (old == (expected & mask)) {
            SizedWrite(cb, vaddr, log2, desired);
        }
    }
    return old;
}

void AtomicCAS128Fallback(A64::UserCallbacks* cb, u64 vaddr, A64::Vector* expected, const A64::Vector* desired) {
    const auto result = cb->MemoryAtomicCompareExchange(vaddr, sizeof(*expected), expected, desired);
    ASSERT_MSG(result != A64::AtomicCompareExchangeResult::Unsupported,
               "CASP (128-bit) requires an atomic compare-exchange callback or fastmem");
}

Xbyak::Address SizedPtr(BlockOfCode& code, size_t log2, const Xbyak::RegExp& e) {
    switch (log2) {
    case 0: return code.byte[e];
    case 1: return code.word[e];
    case 2: return code.dword[e];
    default: return code.qword[e];
    }
}

Xbyak::Reg SizedReg(const Xbyak::Reg64& r, size_t log2) {
    switch (log2) {
    case 0: return r.cvt8();
    case 1: return r.cvt16();
    case 2: return r.cvt32();
    default: return r;
    }
}

// dst = zero- or sign-extension of the low (8 << log2) bits of src, as a 64-bit value.
void Extend(BlockOfCode& code, const Xbyak::Reg64& dst, const Xbyak::Reg64& src, size_t log2, bool sign) {
    switch (log2) {
    case 0: sign ? code.movsx(dst, src.cvt8()) : code.movzx(dst.cvt32(), src.cvt8()); break;
    case 1: sign ? code.movsx(dst, src.cvt16()) : code.movzx(dst.cvt32(), src.cvt16()); break;
    case 2: sign ? code.movsxd(dst, src.cvt32()) : code.mov(dst.cvt32(), src.cvt32()); break;
    default: if (dst != src) code.mov(dst, src); break;
    }
}

// Darwin's top-byte-ignore: plain loads/stores reach a tagged address through the fastmem fallback (inline check or
// fault -> callback), atomics have no fallback site (a tagged address used to assert "not a fastmem patch location").
// Drop the tag inline instead: two shifts on a scratch copy of the address.
void StripTag(BlockOfCode& code, const Xbyak::Reg64& vaddr) {
    code.shl(vaddr, 8);
    code.shr(vaddr, 8);
}

}  // namespace

void A64EmitX64::EmitA64AtomicRMW(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const u8 imm = args[3].GetImmediateU8();
    const size_t log2 = imm & 0xf;
    const unsigned op = imm >> 4;

    if (!InlineAtomic(inst)) {
        ctx.reg_alloc.HostCall(inst, {}, args[1], args[2], args[3]);
        code.mov(code.ABI_PARAM1, mcl::bit_cast<u64>(conf.callbacks));
        code.CallFunction(&AtomicRMWFallback);
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }

    if (op == 0 || op == 8) {
        const Xbyak::Reg64 value = ctx.reg_alloc.UseScratchGpr(args[2]);
        const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseScratchGpr(args[1]);
        StripTag(code, vaddr);
        const auto mem = SizedPtr(code, log2, FastmemBase(conf, vaddr));
        const void* site = code.getCurr();
        if (op == 0) {
            code.lock();
            code.xadd(mem, SizedReg(value, log2));
        } else {
            code.xchg(mem, SizedReg(value, log2));  // xchg with memory is implicitly locked
        }
        EmitAtomicRestart(ctx, inst, {site});
        Extend(code, value, value, log2, false);
        ctx.reg_alloc.DefineValue(inst, value);
        return;
    }

    ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
    const Xbyak::Reg64 operand = ctx.reg_alloc.UseScratchGpr(args[2]);
    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseScratchGpr(args[1]);
    StripTag(code, vaddr);
    const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr();
    const Xbyak::Reg64 cur = ctx.reg_alloc.ScratchGpr();
    const bool is_signed = op == 4 || op == 5;
    const bool is_minmax = op >= 4;
    if (is_minmax) {
        Extend(code, operand, operand, log2, is_signed);
    } else if (op == 1) {
        code.not_(operand);
    }

    const auto mem = SizedPtr(code, log2, FastmemBase(conf, vaddr));
    const void* load_site = code.getCurr();
    switch (log2) {
    case 0: code.movzx(eax, mem); break;
    case 1: code.movzx(eax, mem); break;
    case 2: code.mov(eax, mem); break;
    default: code.mov(rax, mem); break;
    }

    Xbyak::Label loop;
    code.L(loop);
    if (is_minmax) {
        Extend(code, cur, rax, log2, is_signed);
        code.mov(tmp, cur);
        code.cmp(cur, operand);
        switch (op) {
        case 4: code.cmovl(tmp, operand); break;   // SMAX: cur < operand -> operand
        case 5: code.cmovg(tmp, operand); break;   // SMIN
        case 6: code.cmovb(tmp, operand); break;   // UMAX
        case 7: code.cmova(tmp, operand); break;   // UMIN
        }
    } else {
        code.mov(tmp, rax);
        switch (op) {
        case 1: code.and_(tmp, operand); break;  // CLR (operand already inverted)
        case 2: code.xor_(tmp, operand); break;
        case 3: code.or_(tmp, operand); break;
        }
    }
    const void* store_site = code.getCurr();
    code.lock();
    code.cmpxchg(mem, SizedReg(tmp, log2));
    code.jnz(loop);
    EmitAtomicRestart(ctx, inst, {load_site, store_site});

    Extend(code, rax, rax, log2, false);
    ctx.reg_alloc.DefineValue(inst, rax);
}

void A64EmitX64::EmitA64AtomicCAS8(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicCAS(ctx, inst, 0);
}

void A64EmitX64::EmitA64AtomicCAS16(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicCAS(ctx, inst, 1);
}

void A64EmitX64::EmitA64AtomicCAS32(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicCAS(ctx, inst, 2);
}

void A64EmitX64::EmitA64AtomicCAS64(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicCAS(ctx, inst, 3);
}

void A64EmitX64::EmitAtomicCAS(A64EmitContext& ctx, IR::Inst* inst, size_t log2) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (!InlineAtomic(inst)) {
        ctx.reg_alloc.HostCall(inst, {}, args[1], args[2], args[3]);
        code.mov(code.ABI_PARAM1, mcl::bit_cast<u64>(conf.callbacks));
        static constexpr auto fallback = std::array{
            &AtomicCASFallback<0>, &AtomicCASFallback<1>, &AtomicCASFallback<2>, &AtomicCASFallback<3>,
        };
        code.CallFunction(fallback[log2]);
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }

    ctx.reg_alloc.UseScratch(args[2], HostLoc::RAX);
    const Xbyak::Reg64 desired = ctx.reg_alloc.UseGpr(args[3]);
    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseScratchGpr(args[1]);
    StripTag(code, vaddr);
    const void* site = code.getCurr();
    code.lock();
    code.cmpxchg(SizedPtr(code, log2, FastmemBase(conf, vaddr)), SizedReg(desired, log2));
    EmitAtomicRestart(ctx, inst, {site});
    Extend(code, rax, rax, log2, false);
    ctx.reg_alloc.DefineValue(inst, rax);
}

void A64EmitX64::EmitA64AtomicCAS128(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (!InlineAtomic(inst)) {
        constexpr u32 stack_space = 32 + ABI_SHADOW_SPACE;
        const auto vaddr = ctx.reg_alloc.UseGpr(args[1]);
        const auto expected = ctx.reg_alloc.UseXmm(args[2]);
        const auto desired = ctx.reg_alloc.UseXmm(args[3]);
        const auto result = ctx.reg_alloc.ScratchXmm();
        ctx.reg_alloc.EndOfAllocScope();

        ctx.reg_alloc.HostCall(nullptr);
        ctx.reg_alloc.AllocStackSpace(stack_space);
        code.mov(code.ABI_PARAM2, vaddr);
        code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
        code.lea(code.ABI_PARAM4, ptr[rsp + ABI_SHADOW_SPACE + 16]);
        code.movups(xword[code.ABI_PARAM3], expected);
        code.movups(xword[code.ABI_PARAM4], desired);
        code.mov(code.ABI_PARAM1, mcl::bit_cast<u64>(conf.callbacks));
        code.CallFunction(&AtomicCAS128Fallback);
        code.movups(result, xword[rsp + ABI_SHADOW_SPACE]);
        ctx.reg_alloc.ReleaseStackSpace(stack_space);
        ctx.reg_alloc.DefineValue(inst, result);
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }
    ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
    ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
    ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
    ctx.reg_alloc.ScratchGpr(HostLoc::RDX);
    const Xbyak::Xmm expected = ctx.reg_alloc.UseXmm(args[2]);
    const Xbyak::Xmm desired = ctx.reg_alloc.UseXmm(args[3]);
    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseScratchGpr(args[1]);
    StripTag(code, vaddr);
    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();

    code.movq(rax, expected);
    code.movq(rbx, desired);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.pextrq(rdx, expected, 1);
        code.pextrq(rcx, desired, 1);
    } else {
        code.movaps(result, expected);
        code.punpckhqdq(result, result);
        code.movq(rdx, result);
        code.movaps(result, desired);
        code.punpckhqdq(result, result);
        code.movq(rcx, result);
    }
    const void* site = code.getCurr();
    code.lock();
    code.cmpxchg16b(ptr[FastmemBase(conf, vaddr)]);
    EmitAtomicRestart(ctx, inst, {site});
    code.movq(result, rax);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.pinsrq(result, rdx, 1);
    } else {
        const Xbyak::Xmm hi = ctx.reg_alloc.ScratchXmm();
        code.movq(hi, rdx);
        code.punpcklqdq(result, hi);
    }
    ctx.reg_alloc.DefineValue(inst, result);
}

bool A64EmitX64::AtomicRestart() const {
    return conf.recompile_on_atomic_fastmem_failure && conf.check_halt_on_memory_access && exception_handler.SupportsFastmem();
}

bool A64EmitX64::InlineAtomic(IR::Inst* inst) const {
    if (!conf.fastmem_pointer || !conf.fastmem_atomics) {
        return false;
    }
    return !AtomicRestart() || do_not_inline_atomic.count(inst->GetArg(0).GetU64()) == 0;
}

// The host instructions in sites can fault (an unmapped or read-only guest page). None of them has changed memory or
// guest state when it faults, and the guest state in the JIT state is the state before this instruction (every write
// before a memory access is kept, check_halt_on_memory_access), so the instruction can start again.
void A64EmitX64::EmitAtomicRestart(A64EmitContext& ctx, IR::Inst* inst, std::vector<const void*> sites) {
    if (!AtomicRestart()) {
        return;
    }
    const IR::LocationDescriptor instruction{inst->GetArg(0).GetU64()};
    const IR::LocationDescriptor block = ctx.Location();
    ctx.deferred_emits.emplace_back([=, this] {
        const u64 stub = code.getCurr<u64>();
        code.lea(rsp, ptr[rsp + 8]);  // the return address the fault handler's fake call pushed
        code.mov(rax, A64::LocationDescriptor{instruction}.PC());
        code.mov(qword[r15 + JSO(pc)], rax);
        code.ReturnFromRunCode();  // the dispatcher translates the code at the PC again
        for (const void* site : sites) {
            const u64 rip = mcl::bit_cast<u64>(site);
            fastmem_patch_info.emplace(rip, FastmemPatchInfo{stub, stub});
            atomic_restart_sites.emplace(rip, std::make_pair(block, instruction));
        }
    });
}

// Runs in the fault handler (with the emitter lock held under shared translations).
std::optional<FakeCall> A64EmitX64::AtomicRestartCallback(u64 rip) {
    const auto site = FindAtomicRestart(rip);
    if (!site) {
        return std::nullopt;
    }
    const FastmemPatchInfo* info = fastmem_patch_info.Lookup(rip);
    if (!info) {
        return std::nullopt;
    }
    const auto [block, instruction] = *site;
    do_not_inline_atomic.insert(instruction.Value());
    InvalidateBasicBlocks({block});
    if (shared_invalidate_gen) {
        ++*shared_invalidate_gen;
    }
    return FakeCall{.call_rip = info->callback, .ret_rip = info->resume_rip};
}

}  // namespace Dynarmic::Backend::X64
