/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/x64/a64_flags_ahead.h"

#include <optional>

#include <boost/variant/get.hpp>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opcodes.h"

namespace Dynarmic::Backend::X64 {

namespace {

u64 PC(const IR::LocationDescriptor& location) {
    return A64::LocationDescriptor{location}.PC();
}

s64 SignedBits(u32 i, int lowest, int count) {
    return static_cast<s64>(static_cast<s32>(i << (32 - lowest - count)) >> (32 - count));
}

// Whether an instruction that leaves the flags alone does something for the function's caller: it computes x0 or v0, or stores.
// Not from or to the stack: that may save a register, or give it back.
bool WorksForCaller(u32 i) {
    const bool on_stack = (i >> 5 & 31) == 31;
    if ((i & 0x3A40'0000) == 0x2800'0000 || (i & 0x3AC0'0000) == 0x3800'0000) {  // stp; str and stur
        return !on_stack;
    }
    if ((i & 0x3A40'0000) == 0x3840'0000) {  // ldr, ldur of one register (not str q, prfm)
        return (i & 31) == 0 && !on_stack;
    }
    return (i & 31) == 0 && ((i & 0x1C00'0000) == 0x1000'0000 || (i & 0x0E00'0000) == 0x0A00'0000 || (i & 0x0E00'0000) == 0x0E00'0000);
}

// Whether an instruction that is no branch may write x30. For some that do not (a vector register 30), it says so too.
bool MayWriteX30(u32 i) {
    const u32 rd = i & 31, rn = i >> 5 & 31, rt2 = i >> 10 & 31;
    if ((i & 0x0A00'0000) != 0x0800'0000) {
        return rd == 30;  // no load or store
    }
    if (rn == 30) {
        return true;  // the forms that write the address back are among these
    }
    if ((i & 0x3A00'0000) == 0x2800'0000) {  // pairs
        return (i & 0x0440'0000) == 0x0040'0000 && (rd == 30 || rt2 == 30);
    }
    const bool plain_store = (i & 0x3EC0'0000) == 0x3800'0000 && ((i & 0x0100'0000) != 0 || (i & 0x0020'0C00) != 0x0020'0000);
    return rd == 30 && !plain_store;
}

// The compare and what reads its flags are nearly always close together, but the block that ends in the branch can't see that
// nothing else does. This looks ahead in the guest code: whether every path writes NZCV before it reads it.
class Scan {
public:
    Scan(const A64::UserConfig& conf, FlagsAhead& result, u64 first, u64 last)
            : conf(conf), result(result), first(first > kFlagsAheadReach ? first - kFlagsAheadReach : 0), last(last + kFlagsAheadReach) {}

    bool UnreadAfter(const IR::Terminal& terminal, std::optional<u64> return_pc, bool frame_restored, bool branched) {
        const auto at = [&](const IR::LocationDescriptor& l) {
            if (!return_pc) {
                return UnreadAt(PC(l), {branched ? Path::Branched : Path::Straight});
            }
            bool returned;
            return UnreadInCall(PC(l), returned) && (!returned || UnreadAt(*return_pc, {Path::Straight}));
        };
        if (return_pc && ReadAt(*return_pc)) {
            return false;
        }
        if (boost::get<IR::Term::PopRSBHint>(&terminal)) {
            return frame_restored && conf.flags_undefined_across_calls;
        }
        if (boost::get<IR::Term::FastDispatchHint>(&terminal)) {
            return return_pc && conf.flags_undefined_across_calls;
        }
        if (const auto* t = boost::get<IR::Term::LinkBlock>(&terminal)) {
            return at(t->next);
        }
        if (const auto* t = boost::get<IR::Term::LinkBlockFast>(&terminal)) {
            return at(t->next);
        }
        if (const auto* t = boost::get<IR::Term::If>(&terminal)) {
            return UnreadAfter(t->then_, {}, frame_restored, true) && UnreadAfter(t->else_, {}, frame_restored, true);
        }
        if (const auto* t = boost::get<IR::Term::CheckBit>(&terminal)) {
            return UnreadAfter(t->then_, {}, frame_restored, true) && UnreadAfter(t->else_, {}, frame_restored, true);
        }
        return false;
    }

    bool UnreadAtExit(u64 pc) { return UnreadAt(pc, {Path::Branched}); }

    std::optional<u32> Read(u64 pc) const {
        return pc >= first && pc < last ? conf.callbacks->MemoryReadCode(pc) : std::nullopt;
    }

private:
    // What a ret says about flags that were set before it: nothing by itself. Those of a function that restores a frame are of
    // no use to its caller, nor, in code that was checked for it, those of one that branched on a condition since and then did
    // something for the caller (Worked). Called: set before the call of the function; its ret says so (flags_returned), as the
    // code after the call decides then
    struct Path {
        enum Kind { Straight, Branched, Worked, Called } kind;
        bool x30_written = false;  // since the call: the ret may go elsewhere
    };
    static constexpr int kBudget = 64, kDepth = 6;

    bool UnreadAt(u64 pc, Path path, int budget = kBudget, int depth = kDepth) {
        const u64 start = pc;
        bool frame_restored = false;
        const auto done = [&](bool unread) {
            if (unread) {
                result.looked_at.emplace_back(start, pc + 4);
            }
            return unread;
        };
        for (; budget > 0; budget--, pc += 4) {
            const auto word = Read(pc);
            if (!word) {
                return false;
            }
            const u32 i = *word;
            // writes all four: adds/subs (immediate, shifted, extended), ands/bics (immediate, shifted), fcmp
            if ((i & 0x3F80'0000) == 0x3100'0000 || (i & 0x3F20'0000) == 0x2B00'0000 || (i & 0x3FE0'0000) == 0x2B20'0000 ||
                (i & 0x7F80'0000) == 0x7200'0000 || (i & 0x7F00'0000) == 0x6A00'0000 || (i & 0xFF20'FC07) == 0x1E20'2000) {
                return done(true);
            }
            // Calls and returns. The procedure call standard leaves the flags undefined across them, but not every bl calls a
            // function by it: the compiler's outlined pieces of functions may end in "cmp; ret" or start with a csel, and Dart's
            // identity stub returns the flags of a compare that it branched on itself. They are called directly and restore no
            // frame. The outlined pieces are one straight line, and in code that was checked for it (no_flags_returned) nothing
            // else returns flags.
            if ((i & 0xFFFF'FFE0) == 0xD65F'03C0 || (i & 0xFFFF'FBFF) == 0xD65F'0BFF) {  // ret, retaa, retab
                if (path.kind == Path::Called && !(frame_restored && conf.flags_undefined_across_calls)) {
                    // Without the assumption, only a ret that surely goes to the instruction after the call: a function may
                    // skip data there, or go on in another context
                    if (path.x30_written && !conf.flags_undefined_across_calls) {
                        return false;
                    }
                    flags_returned = true;
                    return done(true);
                }
                const bool checked = path.kind == Path::Worked && std::any_of(conf.no_flags_returned.begin(), conf.no_flags_returned.end(), [&](const auto& r) { return pc >= r.first && pc < r.second; });
                return (frame_restored || checked) && conf.flags_undefined_across_calls && done(true);
            }
            if ((i & 0xFFFF'FC1F) == 0xD63F'0000 || i == 0xD61F'0200 || i == 0xD61F'0220) {  // blr; br x16, br x17: an import's stub
                const bool call = (i & 0xFFFF'FC1F) == 0xD63F'0000;
                return conf.flags_undefined_across_calls && !(call && ReadAt(pc + 4)) && done(true);
            }
            if ((i & 0xFC00'0000) == 0x9400'0000) {  // bl
                bool returned;
                if (depth <= 0 || ReadAt(pc + 4) || !UnreadInCall(pc + SignedBits(i, 0, 26) * 4, returned, budget - 1, depth - 1)) {
                    return false;
                }
                if (!returned) {
                    return done(true);
                }
                path.x30_written = true;
                continue;
            }
            if ((i & 0x7E40'7FFF) == 0x2840'7BFD) {  // ldp x29, x30, [sp...]
                frame_restored = true;
            }
            if ((i & 0xFC00'0000) == 0x1400'0000) {  // b
                return depth > 0 && UnreadAt(pc + SignedBits(i, 0, 26) * 4, path, budget - 1, depth - 1) && done(true);
            }
            if ((i & 0x7E00'0000) == 0x3400'0000 || (i & 0x7E00'0000) == 0x3600'0000) {  // cbz/cbnz, tbz/tbnz
                const bool bit = (i & 0x0200'0000) != 0;
                const s64 off = bit ? SignedBits(i, 5, 14) * 4 : SignedBits(i, 5, 19) * 4;
                if (path.kind == Path::Straight) {
                    path.kind = Path::Branched;
                }
                if (depth <= 0 || !UnreadAt(pc + off, path, budget - 1, depth - 1)) {
                    return false;
                }
                continue;
            }
            if (i == 0xD420'0020) {  // brk #1, the compiler's trap: the program ends here. It goes on after others (a debug trap)
                if (conf.flags_undefined_across_calls) {
                    return done(true);
                }
                continue;  // a handler may go on after this one too: then what follows counts
            }
            const bool neutral_hint = (i & 0xFFFF'F01F) == 0xD503'201F || (i & 0xFFFF'F01F) == 0xD503'301F;  // nop, bti, pac*; barriers
            if ((i & 0x1C00'0000) == 0x1400'0000 && !neutral_hint) {  // other branches (b.cond, br), exceptions, system
                return false;
            }
            if ((i & 0x1E00'0000) == 0 || (i & 0x1FE0'0000) == 0x1A00'0000 || (i & 0x1FE0'0000) == 0x1A40'0000 || (i & 0x1FE0'0000) == 0x1A80'0000 ||
                (i & 0xFF20'0C00) == 0x1E20'0C00 || (i & 0xFF20'0C00) == 0x1E20'0400 || (i & 0x3B20'0C00) == 0x1900'0400) {
                return false;  // reserved / SVE / SME, adc/sbc/rmif/setf, ccmp, csel, fcsel, fccmp, cpy/set
            }
            if (path.kind == Path::Branched && WorksForCaller(i)) {
                path.kind = Path::Worked;
            }
            path.x30_written |= !neutral_hint && MayWriteX30(i);
        }
        return false;
    }

    // returned: whether the function may come back with the flags it was called with.
    bool UnreadInCall(u64 pc, bool& returned, int budget = kBudget, int depth = kDepth) {
        const bool outer = std::exchange(flags_returned, false);
        const bool unread = UnreadAt(pc, {Path::Called}, budget, depth);
        returned = std::exchange(flags_returned, outer);
        return unread;
    }

    // Whether the code a call returns to reads NZCV before it writes it: hand-written code keeps a compare across a call that it
    // knows to leave the flags alone (dav1d's save_tmvs in WebCore: cmp; blr; b.lt).
    bool ReadAt(u64 pc) {
        const u64 start = pc;
        for (; pc < start + 16 * 4; pc += 4) {
            const auto word = Read(pc);
            if (!word) {
                return true;  // not known
            }
            const u32 i = *word;
            if ((i & 0xFF00'0010) == 0x5400'0000 || (i & 0x1FE0'0000) == 0x1A80'0000 || (i & 0x1FE0'FC00) == 0x1A00'0000 || (i & 0x3FE0'0000) == 0x3A40'0000 ||
                (i & 0xFF20'0C00) == 0x1E20'0C00 || (i & 0xFF20'0C00) == 0x1E20'0400 || (i & 0xFFFF'FFE0) == 0xD53B'4200) {
                return true;  // b.cond, csel, adc / sbc, ccmp, fcsel, fccmp, mrs nzcv
            }
            if ((i & 0x3F80'0000) == 0x3100'0000 || (i & 0x3F00'0000) == 0x2B00'0000 || (i & 0x7F80'0000) == 0x7200'0000 || (i & 0x7F00'0000) == 0x6A00'0000 ||
                (i & 0xFF20'FC07) == 0x1E20'2000 || (i & 0xFFFF'FC00) == 0x1E7E'0000 || (i & 0x1C00'0000) == 0x1400'0000) {
                break;  // written (by fjcvtzs too), or the code goes elsewhere
            }
        }
        const u64 end = std::min(pc + 4, last);
        if (start >= first && start < end) {
            result.looked_at.emplace_back(start, end);
        }
        return false;
    }

    const A64::UserConfig& conf;
    FlagsAhead& result;
    const u64 first, last;  // code outside is not looked at
    bool flags_returned = false;
};

}  // namespace

FlagsAhead LookAheadForFlags(const IR::Block& block, const A64::UserConfig& conf) {
    FlagsAhead result;
    if (!conf.flags_look_ahead || !conf.shared_translations || A64::LocationDescriptor{block.Location()}.SingleStepping()) {
        return result;
    }
    const u64 first = PC(block.Location()), last = PC(block.EndLocation());
    Scan scan{conf, result, first, last};
    bool sets_flags = false;
    std::optional<u64> return_pc;
    for (const auto& inst : block) {
        switch (inst.GetOpcode()) {
        case IR::Opcode::A64SetNZCV:
            sets_flags = true;
            break;
        case IR::Opcode::A64SideExitIf:
        case IR::Opcode::A64SideExitIfBit: {
            const u64 target = inst.GetArg(inst.GetOpcode() == IR::Opcode::A64SideExitIf ? 1 : 2).GetU64();
            if (sets_flags && !result.UnreadAt(target) && scan.UnreadAtExit(PC(IR::LocationDescriptor{target}))) {
                result.unread_exits.push_back(target);
            }
            break;
        }
        case IR::Opcode::PushRSB:
            return_pc = PC(IR::LocationDescriptor{inst.GetArg(0).GetU64()});
            break;
        default:
            break;
        }
    }
    if (!sets_flags) {
        return result;
    }
    bool frame_restored = false;  // by an ldp x29, x30, [sp...] of the block
    for (u64 pc = first; conf.flags_undefined_across_calls && pc < last && !frame_restored; pc += 4) {
        const auto word = scan.Read(pc);
        frame_restored = word && (*word & 0x7E40'7FFF) == 0x2840'7BFD;
    }
    result.unread_after = scan.UnreadAfter(block.GetTerminal(), return_pc, frame_restored, false);
    return result;
}

}  // namespace Dynarmic::Backend::X64
