/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <array>

#include <boost/container/small_vector.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/frontend/A64/a64_types.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/ir_emitter.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/opt/passes.h"
#include "dynarmic/ir/value.h"

namespace Dynarmic::Optimization {

// A scalar floating-point instruction reads the lowest element of a register: where nothing else reads the value, it is
// enough to load that element.
static void NarrowVectorReads(IR::Block& block) {
    struct Read {
        IR::Inst* get;
        size_t single = 0, dual = 0;
    };
    boost::container::small_vector<Read, 32> reads;
    for (auto& inst : block) {
        if (inst.GetOpcode() == IR::Opcode::A64GetQ && inst.HasUses()) {
            reads.push_back({&inst});
            continue;
        }
        const bool single = inst.GetOpcode() == IR::Opcode::VectorGetElement32;
        if ((!single && inst.GetOpcode() != IR::Opcode::VectorGetElement64) || inst.GetArg(1).GetU8() != 0 || inst.GetArg(0).IsImmediate()) {
            continue;
        }
        for (auto it = reads.rbegin(); it != reads.rend(); ++it) {
            if (it->get == inst.GetArg(0).GetInst()) {
                ++(single ? it->single : it->dual);
                break;
            }
        }
    }
    for (const auto& read : reads) {
        if (read.single + read.dual != read.get->UseCount()) {
            continue;
        }
        const A64::Vec vec = read.get->GetArg(0).GetA64VecRef();
        const auto get = block.PrependNewInst(IR::Block::iterator{*read.get}, read.dual != 0 ? IR::Opcode::A64GetD : IR::Opcode::A64GetS, {IR::Value{vec}});
        read.get->ReplaceUsesWith(IR::Value{&*get});
    }
}

void A64GetSetElimination(IR::Block& block) {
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
        bool written = false;  // register_value was written in this block, so the bits above it are zero
        Iterator last_set_instruction;
    };
    std::array<RegisterInfo, 31> reg_info;
    std::array<RegisterInfo, 32> vec_info;
    RegisterInfo sp_info;
    RegisterInfo nzcv_info;

    const auto do_set = [&block](RegisterInfo& info, IR::Value value, Iterator set_inst, TrackingType tracking_type) {
        if (info.set_instruction_present) {
            info.last_set_instruction->Invalidate();
            block.Instructions().erase(info.last_set_instruction);
        }

        info.register_value = value;
        info.tracking_type = tracking_type;
        info.set_instruction_present = true;
        info.written = true;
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
        if (info.tracking_type == TrackingType::W && tracking_type == TrackingType::X && info.written) {
            ir.SetInsertionPointBefore(get_inst);
            get_inst->ReplaceUsesWith(ir.ZeroExtendWordToLong(IR::U32{info.register_value}));
            return;
        }
        if (info.tracking_type == TrackingType::X && tracking_type == TrackingType::W) {
            ir.SetInsertionPointBefore(get_inst);
            get_inst->ReplaceUsesWith(ir.LeastSignificantWord(IR::U64{info.register_value}));
            return;
        }

        // The same for the views of a vector register. A value from SetD or GetD may have anything above its 64 bits.
        const bool from_vector = info.tracking_type == TrackingType::S || info.tracking_type == TrackingType::D || info.tracking_type == TrackingType::Q;
        const bool to_vector = tracking_type == TrackingType::S || tracking_type == TrackingType::D || tracking_type == TrackingType::Q;
        if (from_vector && to_vector) {
            const IR::U128 value{info.register_value};
            ir.SetInsertionPointBefore(get_inst);
            if (tracking_type == TrackingType::S || (info.tracking_type == TrackingType::S && info.written)) {
                get_inst->ReplaceUsesWith(ir.ZeroExtendToQuad(ir.VectorGetElement(32, value, 0)));
                return;
            }
            if (info.tracking_type == TrackingType::Q || (info.tracking_type == TrackingType::D && info.written)) {
                get_inst->ReplaceUsesWith(ir.VectorZeroUpper(value));
                return;
            }
        }

        do_nothing();
    };

    for (auto inst = block.begin(); inst != block.end(); ++inst) {
        // x86Sim: a guest load or store may fault, and the guest's signal handler then gets the guest state from the
        // JIT state (a crash reporter's report; .NET NativeAOT unwinds from it to throw a NullReferenceException): every
        // write before the access stays, as before a side exit. A dropped one left e.g. sp of the caller with fp of the
        // new frame (a prologue's sub sp, later replaced by the epilogue's add), and the managed unwinder lost the frame.
        if (inst->IsMemoryReadOrWrite()) {
            for (auto& r : reg_info) r.set_instruction_present = false;
            for (auto& r : vec_info) r.set_instruction_present = false;
            sp_info.set_instruction_present = false;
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
            // known to the instructions after it (the exit not taken).
            for (auto& r : reg_info) r.set_instruction_present = false;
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

    NarrowVectorReads(block);
}

}  // namespace Dynarmic::Optimization
