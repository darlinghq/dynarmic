/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <iterator>
#include <vector>

#include <mcl/stdint.hpp>

#include "dynarmic/frontend/A64/a64_types.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/ir_emitter.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/opt/passes.h"
#include "dynarmic/ir/value.h"

namespace Dynarmic::Optimization {

namespace {

// A plain guest load or store: with deferred stores, its out-of-line abort path stores the pending register values
// (A64PendingSet*), so it need not keep the register writes before it.
bool IsDeferrableExit(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::A64ReadMemory8:
    case IR::Opcode::A64ReadMemory16:
    case IR::Opcode::A64ReadMemory32:
    case IR::Opcode::A64ReadMemory64:
    case IR::Opcode::A64ReadMemory128:
    case IR::Opcode::A64WriteMemory8:
    case IR::Opcode::A64WriteMemory16:
    case IR::Opcode::A64WriteMemory32:
    case IR::Opcode::A64WriteMemory64:
    case IR::Opcode::A64WriteMemory128:
    case IR::Opcode::A64SideExitIf:
    case IR::Opcode::A64SideExitIfBit:
        return true;
    default:
        return false;
    }
}

}  // namespace

void A64GetSetElimination(IR::Block& block, bool defer_stores) {
    using Iterator = IR::Block::iterator;

    enum class TrackingType {
        W,
        X,
        S,
        D,
        Q,
        SP,
        NZCV,
        NZCVRaw,
    };
    struct RegisterInfo {
        IR::Value register_value;
        TrackingType tracking_type;
        bool set_instruction_present = false;
        Iterator last_set_instruction;
        // Deferred stores: the exits (loads, stores, side exits) passed since last_set_instruction. When a later write
        // replaces that one, it is removed, and each of these exits gets an A64PendingSet* of its value right after it:
        // the value the guest register has should the exit leave the block there.
        std::vector<Iterator> exits_passed;
    };
    std::array<RegisterInfo, 31> reg_info;
    std::array<RegisterInfo, 32> vec_info;
    RegisterInfo sp_info;
    RegisterInfo nzcv_info;

    const auto do_set = [&block](RegisterInfo& info, IR::Value value, Iterator set_inst, TrackingType tracking_type) {
        if (info.set_instruction_present) {
            if (!info.exits_passed.empty()) {
                IR::Inst& old_set = *info.last_set_instruction;
                for (const Iterator exit : info.exits_passed) {
                    const Iterator after = std::next(exit);
                    switch (old_set.GetOpcode()) {
                    case IR::Opcode::A64SetW:
                        block.PrependNewInst(after, IR::Opcode::A64PendingSetW, {old_set.GetArg(0), old_set.GetArg(1)});
                        break;
                    case IR::Opcode::A64SetX:
                        block.PrependNewInst(after, IR::Opcode::A64PendingSetX, {old_set.GetArg(0), old_set.GetArg(1)});
                        break;
                    case IR::Opcode::A64SetSP:
                        block.PrependNewInst(after, IR::Opcode::A64PendingSetSP, {old_set.GetArg(0)});
                        break;
                    default:
                        UNREACHABLE();
                    }
                }
            }
            info.last_set_instruction->Invalidate();
            block.Instructions().erase(info.last_set_instruction);
        }
        info.exits_passed.clear();

        info.register_value = value;
        info.tracking_type = tracking_type;
        info.set_instruction_present = true;
        info.last_set_instruction = set_inst;
    };

    // x86Sim Perf 4: a W write followed by an X read of the same register (or X then W) is answered from the value
    // too: SetW zero-extends into the X register, and a W read is the low word of the X value. Arm64 code mixes the
    // two views of a register all the time; each miss was a store of the guest register to the JIT state and a load
    // back (a quarter of the image's instructions address the state).
    IR::IREmitter ir{block};
    const auto do_get = [&ir](RegisterInfo& info, Iterator get_inst, TrackingType tracking_type) {
        const auto do_nothing = [&] {
            info = {};
            info.register_value = IR::Value(&*get_inst);
            info.tracking_type = tracking_type;
        };

        if (info.register_value.IsEmpty()) {
            do_nothing();
            return;
        }

        if (info.tracking_type == tracking_type) {
            get_inst->ReplaceUsesWith(info.register_value);
            return;
        }

        // Only a W *write* says the upper half is zero; a value known from a W read says nothing about it.
        if (info.tracking_type == TrackingType::W && tracking_type == TrackingType::X && info.set_instruction_present) {
            ir.SetInsertionPointBefore(get_inst);
            get_inst->ReplaceUsesWith(ir.ZeroExtendWordToLong(IR::U32{info.register_value}));
            return;
        }
        if (info.tracking_type == TrackingType::X && tracking_type == TrackingType::W) {
            ir.SetInsertionPointBefore(get_inst);
            get_inst->ReplaceUsesWith(ir.LeastSignificantWord(IR::U64{info.register_value}));
            return;
        }

        do_nothing();
    };

    for (auto inst = block.begin(); inst != block.end(); ++inst) {
        // x86Sim: a guest load or store may fault, and the guest's signal handler then gets the guest state from the
        // JIT state (a crash reporter's report; .NET NativeAOT unwinds from it to throw a NullReferenceException): every
        // write before the access stays, as before a side exit. A dropped one left e.g. sp of the caller with fp of the
        // new frame (a prologue's sub sp, later replaced by the epilogue's add), and the managed unwinder lost the frame.
        //
        // Deferred stores (defer_stores): a plain load or store, and a side exit, store the general-purpose registers'
        // pending values on their way out of the block instead (the backend's abort path and the side exit's taken
        // path), so the writes before them may still be replaced. Vector registers and NZCV keep their writes.
        const bool deferrable_exit = defer_stores && IsDeferrableExit(*inst);
        if (deferrable_exit) {
            for (auto& r : reg_info) {
                if (r.set_instruction_present) r.exits_passed.push_back(inst);
            }
            if (sp_info.set_instruction_present) sp_info.exits_passed.push_back(inst);
            for (auto& r : vec_info) r.set_instruction_present = false;
            nzcv_info.set_instruction_present = false;
        } else if (inst->IsMemoryReadOrWrite()) {
            for (auto& r : reg_info) { r.set_instruction_present = false; r.exits_passed.clear(); }
            for (auto& r : vec_info) r.set_instruction_present = false;
            sp_info.set_instruction_present = false;
            sp_info.exits_passed.clear();
            nzcv_info.set_instruction_present = false;
        }
        switch (inst->GetOpcode()) {
        case IR::Opcode::A64GetW: {
            const size_t index = A64::RegNumber(inst->GetArg(0).GetA64RegRef());
            do_get(reg_info.at(index), inst, TrackingType::W);
            break;
        }
        case IR::Opcode::A64GetX: {
            const size_t index = A64::RegNumber(inst->GetArg(0).GetA64RegRef());
            do_get(reg_info.at(index), inst, TrackingType::X);
            break;
        }
        case IR::Opcode::A64GetS: {
            const size_t index = A64::VecNumber(inst->GetArg(0).GetA64VecRef());
            do_get(vec_info.at(index), inst, TrackingType::S);
            break;
        }
        case IR::Opcode::A64GetD: {
            const size_t index = A64::VecNumber(inst->GetArg(0).GetA64VecRef());
            do_get(vec_info.at(index), inst, TrackingType::D);
            break;
        }
        case IR::Opcode::A64GetQ: {
            const size_t index = A64::VecNumber(inst->GetArg(0).GetA64VecRef());
            do_get(vec_info.at(index), inst, TrackingType::Q);
            break;
        }
        case IR::Opcode::A64GetSP: {
            do_get(sp_info, inst, TrackingType::SP);
            break;
        }
        case IR::Opcode::A64GetNZCVRaw: {
            do_get(nzcv_info, inst, TrackingType::NZCVRaw);
            break;
        }
        case IR::Opcode::A64SetW: {
            const size_t index = A64::RegNumber(inst->GetArg(0).GetA64RegRef());
            do_set(reg_info.at(index), inst->GetArg(1), inst, TrackingType::W);
            break;
        }
        case IR::Opcode::A64SetX: {
            const size_t index = A64::RegNumber(inst->GetArg(0).GetA64RegRef());
            do_set(reg_info.at(index), inst->GetArg(1), inst, TrackingType::X);
            break;
        }
        case IR::Opcode::A64SetS: {
            const size_t index = A64::VecNumber(inst->GetArg(0).GetA64VecRef());
            do_set(vec_info.at(index), inst->GetArg(1), inst, TrackingType::S);
            break;
        }
        case IR::Opcode::A64SetD: {
            const size_t index = A64::VecNumber(inst->GetArg(0).GetA64VecRef());
            do_set(vec_info.at(index), inst->GetArg(1), inst, TrackingType::D);
            break;
        }
        case IR::Opcode::A64SetQ: {
            const size_t index = A64::VecNumber(inst->GetArg(0).GetA64VecRef());
            do_set(vec_info.at(index), inst->GetArg(1), inst, TrackingType::Q);
            break;
        }
        case IR::Opcode::A64SetSP: {
            do_set(sp_info, inst->GetArg(0), inst, TrackingType::SP);
            break;
        }
        case IR::Opcode::A64SetNZCV: {
            do_set(nzcv_info, inst->GetArg(0), inst, TrackingType::NZCV);
            break;
        }
        case IR::Opcode::A64SetNZCVRaw: {
            do_set(nzcv_info, inst->GetArg(0), inst, TrackingType::NZCVRaw);
            break;
        }
        case IR::Opcode::A64SideExitIf:
        case IR::Opcode::A64SideExitIfBit: {
            // x86Sim: a side exit leaves for another block, which reads the guest state from the JIT state: every
            // write before it stays (a later write to the same register no longer replaces it). The values are still
            // known to the instructions after it (the exit not taken). With deferred stores, see above.
            if (deferrable_exit) {
                break;
            }
            for (auto& r : reg_info) { r.set_instruction_present = false; r.exits_passed.clear(); }
            for (auto& r : vec_info) r.set_instruction_present = false;
            sp_info.set_instruction_present = false;
            nzcv_info.set_instruction_present = false;
            break;
        }
        default: {
            if (inst->ReadsFromCPSR() || inst->WritesToCPSR()) {
                nzcv_info = {};
            }
            if (inst->ReadsFromCoreRegister() || inst->WritesToCoreRegister()) {
                reg_info = {};
                vec_info = {};
                sp_info = {};
            }
            break;
        }
        }
    }
}

}  // namespace Dynarmic::Optimization
