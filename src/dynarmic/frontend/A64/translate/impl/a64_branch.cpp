/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

// x86Sim: whether this conditional branch to target may be a side exit (TranslationOptions::max_side_exits): not when
// single stepping, within the budget, not running into the stop PC, and not a block grown past 256 instructions. With
// side_exits_forward_only, not a branch back to this block's start or before it either.
bool TranslatorVisitor::CanSideExit(u64 target) {
    if (options.max_side_exits == 0 || side_exits >= options.max_side_exits || ir.current_location->SingleStepping())
        return false;
    if (options.side_exits_forward_only && target <= A64::LocationDescriptor{ir.block.Location()}.PC())
        return false;
    if (ir.block.CycleCount() >= 256)
        return false;
    const u64 next = ir.PC() + 4;
    if (options.side_exit_stop_pc != 0 && next == options.side_exit_stop_pc)
        return false;
    side_exits++;
    return true;
}

// Superblocks: whether the block may go on at the target of this unconditional direct branch.
bool TranslatorVisitor::CanFollow(u64 target) {
    if (options.follow_direct_branches == 0 || branches_followed >= options.follow_direct_branches ||
        ir.current_location->SingleStepping() || !options.memory_read_code) {
        return false;
    }
    if (ir.block.CycleCount() + 1 >= options.max_superblock_instructions || (target & 3) != 0) {
        return false;
    }
    if (options.side_exit_stop_pc != 0 && target == options.side_exit_stop_pc) {
        return false;
    }
    // Not into code this block covers already (a loop, or code reached twice): the block would repeat it.
    const u64 pc = ir.PC();
    if (target >= range_begin && target <= pc) {
        return false;
    }
    for (const auto& [begin, end] : ir.block.GuestRanges()) {
        if (target >= begin && target < end) {
            return false;
        }
    }
    // Only into readable code: a fault there belongs to the branch's target, in a block of its own.
    if (!options.memory_read_code(target)) {
        return false;
    }
    branches_followed++;
    return true;
}

bool TranslatorVisitor::B_cond(Imm<19> imm19, Cond cond) {
    const s64 offset = concatenate(imm19, Imm<2>{0}).SignExtend<s64>();
    const u64 target = ir.PC() + offset;

    if (cond != Cond::AL && cond != Cond::NV && CanSideExit(target)) {
        ir.SideExitIf(cond, ir.current_location->SetPC(target));
        return true;
    }

    const auto cond_pass = IR::Term::LinkBlock{ir.current_location->SetPC(target)};
    const auto cond_fail = IR::Term::LinkBlock{ir.current_location->AdvancePC(4)};
    ir.SetTerm(IR::Term::If{cond, cond_pass, cond_fail});
    return false;
}

bool TranslatorVisitor::B_uncond(Imm<26> imm26) {
    const s64 offset = concatenate(imm26, Imm<2>{0}).SignExtend<s64>();
    const u64 target = ir.PC() + offset;

    if (CanFollow(target)) {
        branch_to = target;
        return true;
    }
    ir.SetTerm(IR::Term::LinkBlock{ir.current_location->SetPC(target)});
    return false;
}

bool TranslatorVisitor::BL(Imm<26> imm26) {
    const s64 offset = concatenate(imm26, Imm<2>{0}).SignExtend<s64>();

    X(64, Reg::R30, ir.Imm64(ir.PC() + 4));
    ir.PushRSB(ir.current_location->AdvancePC(4));

    const u64 target = ir.PC() + offset;
    if (CanFollow(target)) {
        branch_to = target;
        return true;
    }
    ir.SetTerm(IR::Term::LinkBlock{ir.current_location->SetPC(target)});
    return false;
}

bool TranslatorVisitor::BLR(Reg Rn) {
    const auto target = X(64, Rn);

    X(64, Reg::R30, ir.Imm64(ir.PC() + 4));
    ir.PushRSB(ir.current_location->AdvancePC(4));

    ir.SetPC(target);
    ir.SetTerm(IR::Term::FastDispatchHint{});
    return false;
}

bool TranslatorVisitor::BR(Reg Rn) {
    const auto target = X(64, Rn);

    ir.SetPC(target);
    ir.SetTerm(IR::Term::FastDispatchHint{});
    return false;
}

bool TranslatorVisitor::RET(Reg Rn) {
    const auto target = X(64, Rn);

    ir.SetPC(target);
    ir.SetTerm(IR::Term::PopRSBHint{});
    return false;
}

bool TranslatorVisitor::BRA(bool Z, bool /*M*/, Reg Rn, Reg Rm) {
    if (!options.ptrauth_address_keys_disabled) {
        return InterpretThisInstruction();
    }
    if (!Z && Rm != Reg::R31) {
        return UnallocatedEncoding();
    }
    return BR(Rn);
}

bool TranslatorVisitor::BLRA(bool Z, bool /*M*/, Reg Rn, Reg Rm) {
    if (!options.ptrauth_address_keys_disabled) {
        return InterpretThisInstruction();
    }
    if (!Z && Rm != Reg::R31) {
        return UnallocatedEncoding();
    }
    return BLR(Rn);
}

bool TranslatorVisitor::RETA(bool /*M*/) {
    if (!options.ptrauth_address_keys_disabled) {
        return InterpretThisInstruction();
    }
    return RET(Reg::R30);
}

bool TranslatorVisitor::CBZ(bool sf, Imm<19> imm19, Reg Rt) {
    const size_t datasize = sf ? 64 : 32;
    const s64 offset = concatenate(imm19, Imm<2>{0}).SignExtend<s64>();

    const IR::U32U64 operand1 = X(datasize, Rt);

    if (CanSideExit(ir.PC() + offset)) {
        ir.SideExitIfBit(ir.IsZero(operand1), true, ir.current_location->SetPC(ir.PC() + offset));
        return true;
    }
    ir.SetCheckBit(ir.IsZero(operand1));

    const u64 target = ir.PC() + offset;
    const auto cond_pass = IR::Term::LinkBlock{ir.current_location->SetPC(target)};
    const auto cond_fail = IR::Term::LinkBlock{ir.current_location->AdvancePC(4)};
    ir.SetTerm(IR::Term::CheckBit{cond_pass, cond_fail});
    return false;
}

bool TranslatorVisitor::CBNZ(bool sf, Imm<19> imm19, Reg Rt) {
    const size_t datasize = sf ? 64 : 32;
    const s64 offset = concatenate(imm19, Imm<2>{0}).SignExtend<s64>();

    const IR::U32U64 operand1 = X(datasize, Rt);

    if (CanSideExit(ir.PC() + offset)) {
        ir.SideExitIfBit(ir.IsZero(operand1), false, ir.current_location->SetPC(ir.PC() + offset));
        return true;
    }
    ir.SetCheckBit(ir.IsZero(operand1));

    const u64 target = ir.PC() + offset;
    const auto cond_pass = IR::Term::LinkBlock{ir.current_location->AdvancePC(4)};
    const auto cond_fail = IR::Term::LinkBlock{ir.current_location->SetPC(target)};
    ir.SetTerm(IR::Term::CheckBit{cond_pass, cond_fail});
    return false;
}

bool TranslatorVisitor::TBZ(Imm<1> b5, Imm<5> b40, Imm<14> imm14, Reg Rt) {
    const size_t datasize = b5 == 1 ? 64 : 32;
    const u8 bit_pos = concatenate(b5, b40).ZeroExtend<u8>();
    const s64 offset = concatenate(imm14, Imm<2>{0}).SignExtend<s64>();

    const auto operand = X(datasize, Rt);

    if (CanSideExit(ir.PC() + offset)) {
        ir.SideExitIfBit(ir.TestBit(operand, ir.Imm8(bit_pos)), false, ir.current_location->SetPC(ir.PC() + offset));
        return true;
    }
    ir.SetCheckBit(ir.TestBit(operand, ir.Imm8(bit_pos)));

    const u64 target = ir.PC() + offset;
    const auto cond_1 = IR::Term::LinkBlock{ir.current_location->AdvancePC(4)};
    const auto cond_0 = IR::Term::LinkBlock{ir.current_location->SetPC(target)};
    ir.SetTerm(IR::Term::CheckBit{cond_1, cond_0});
    return false;
}

bool TranslatorVisitor::TBNZ(Imm<1> b5, Imm<5> b40, Imm<14> imm14, Reg Rt) {
    const size_t datasize = b5 == 1 ? 64 : 32;
    const u8 bit_pos = concatenate(b5, b40).ZeroExtend<u8>();
    const s64 offset = concatenate(imm14, Imm<2>{0}).SignExtend<s64>();

    const auto operand = X(datasize, Rt);

    if (CanSideExit(ir.PC() + offset)) {
        ir.SideExitIfBit(ir.TestBit(operand, ir.Imm8(bit_pos)), true, ir.current_location->SetPC(ir.PC() + offset));
        return true;
    }
    ir.SetCheckBit(ir.TestBit(operand, ir.Imm8(bit_pos)));

    const u64 target = ir.PC() + offset;
    const auto cond_1 = IR::Term::LinkBlock{ir.current_location->SetPC(target)};
    const auto cond_0 = IR::Term::LinkBlock{ir.current_location->AdvancePC(4)};
    ir.SetTerm(IR::Term::CheckBit{cond_1, cond_0});
    return false;
}

}  // namespace Dynarmic::A64
