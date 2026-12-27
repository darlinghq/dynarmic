/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/x64/a64_flags_ahead.h"

#include <boost/variant/get.hpp>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opcodes.h"

namespace Dynarmic::Backend::X64 {

// The guest code's side of WritesFlagsFirst: a straight line of instructions up to one that writes all four flags.
static bool SeemsToWriteFlagsFirst(u64 pc, const A64::UserConfig& conf) {
    for (int budget = 64; budget > 0; budget--, pc += 4) {
        const auto word = conf.callbacks->MemoryReadCode(pc);
        if (!word) {
            return false;
        }
        const u32 i = *word;
        // adds/subs (immediate, shifted, extended), ands/bics (immediate, shifted), fcmp
        if ((i & 0x3F80'0000) == 0x3100'0000 || (i & 0x3F20'0000) == 0x2B00'0000 || (i & 0x3FE0'0000) == 0x2B20'0000 ||
            (i & 0x7F80'0000) == 0x7200'0000 || (i & 0x7F00'0000) == 0x6A00'0000 || (i & 0xFF20'FC07) == 0x1E20'2000) {
            return true;
        }
        const bool neutral = (i & 0xFFFF'F01F) == 0xD503'201F || ((i & 0xFFFF'F01F) == 0xD503'301F && (i & 0xE0) != 0xC0);  // nop, bti, pac*; barriers, not isb
        if ((i & 0x1C00'0000) == 0x1400'0000 && !neutral) {  // branches, exceptions, system
            return false;
        }
        if ((i & 0x1E00'0000) == 0 || (i & 0x1FE0'0000) == 0x1A00'0000 || (i & 0x1FE0'0000) == 0x1A40'0000 || (i & 0x1FE0'0000) == 0x1A80'0000 ||
            (i & 0xFF20'0C00) == 0x1E20'0C00 || (i & 0xFF20'0C00) == 0x1E20'0400 || (i & 0x3B20'0C00) == 0x1900'0400 ||
            (i & 0x3F00'0000) == 0x0800'0000 || (i & 0x3B20'0C00) == 0x3820'0000) {
            return false;  // reserved / SVE / SME, adc/sbc/rmif/setf, ccmp, csel, fcsel, fccmp, cpy/set, exclusives, atomics
        }
    }
    return false;
}

FlagsAhead LookAheadForFlags(const IR::Block& block, const A64::UserConfig& conf) {
    FlagsAhead result;
    if (!conf.flags_look_ahead || !conf.shared_translations || A64::LocationDescriptor{block.Location()}.SingleStepping()) {
        return result;
    }
    const auto look = [&](u64 location) {
        if (!result.UnreadAt(location) && SeemsToWriteFlagsFirst(A64::LocationDescriptor{IR::LocationDescriptor{location}}.PC(), conf)) {
            result.unread_at.push_back(location);
        }
    };
    bool sets_flags = false;
    for (const auto& inst : block) {
        if (inst.GetOpcode() == IR::Opcode::A64SetNZCV) {
            sets_flags = true;
        } else if (sets_flags && inst.GetOpcode() == IR::Opcode::A64SideExitIf) {
            look(inst.GetArg(1).GetU64());
        } else if (sets_flags && inst.GetOpcode() == IR::Opcode::A64SideExitIfBit) {
            look(inst.GetArg(2).GetU64());
        }
    }
    const auto links = [&](const IR::Terminal& t) {
        if (const auto* l = boost::get<IR::Term::LinkBlock>(&t)) {
            look(l->next.Value());
        } else if (const auto* l = boost::get<IR::Term::LinkBlockFast>(&t)) {
            look(l->next.Value());
        }
    };
    if (sets_flags) {
        const IR::Terminal& terminal = block.GetTerminal();
        links(terminal);
        if (const auto* t = boost::get<IR::Term::If>(&terminal)) {
            links(t->then_);
            links(t->else_);
        } else if (const auto* t = boost::get<IR::Term::CheckBit>(&terminal)) {
            links(t->then_);
            links(t->else_);
        }
    }
    return result;
}

bool WritesFlagsFirst(const IR::Block& block) {
    for (const auto& inst : block) {
        switch (inst.GetOpcode()) {
        case IR::Opcode::A64SetNZCV:
        case IR::Opcode::A64SetNZCVRaw:
            return true;
        case IR::Opcode::A64GetCFlag:
        case IR::Opcode::A64GetNZCVRaw:
        case IR::Opcode::ConditionalSelect32:
        case IR::Opcode::ConditionalSelect64:
        case IR::Opcode::ConditionalSelectNZCV:
        case IR::Opcode::A64SideExitIf:
        case IR::Opcode::A64SideExitIfBit:
        case IR::Opcode::A64CallSupervisor:
        case IR::Opcode::A64ExceptionRaised:
        case IR::Opcode::A64DataCacheOperationRaised:
        case IR::Opcode::A64InstructionCacheOperationRaised:
        case IR::Opcode::A64InstructionSynchronizationBarrier:
        // these can start again, by the dispatcher (A64EmitX64::EmitAtomicRestart)
        case IR::Opcode::A64ExclusiveReadMemory8:
        case IR::Opcode::A64ExclusiveReadMemory16:
        case IR::Opcode::A64ExclusiveReadMemory32:
        case IR::Opcode::A64ExclusiveReadMemory64:
        case IR::Opcode::A64ExclusiveReadMemory128:
        case IR::Opcode::A64ExclusiveWriteMemory8:
        case IR::Opcode::A64ExclusiveWriteMemory16:
        case IR::Opcode::A64ExclusiveWriteMemory32:
        case IR::Opcode::A64ExclusiveWriteMemory64:
        case IR::Opcode::A64ExclusiveWriteMemory128:
        case IR::Opcode::A64AtomicRMW:
        case IR::Opcode::A64AtomicCAS8:
        case IR::Opcode::A64AtomicCAS16:
        case IR::Opcode::A64AtomicCAS32:
        case IR::Opcode::A64AtomicCAS64:
        case IR::Opcode::A64AtomicCAS128:
            return false;
        default:
            break;
        }
    }
    return false;
}

}  // namespace Dynarmic::Backend::X64
