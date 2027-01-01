/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <atomic>
#include <cstdio>

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "dynarmic/backend/block_range_information.h"
#include "dynarmic/backend/x64/a64_flags_ahead.h"
#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/emit_x64.h"
#include "dynarmic/backend/x64/fallback_table.h"
#include "dynarmic/backend/x64/fastmem_table.h"
#include "dynarmic/backend/x64/recompile_marker_table.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/config.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::Backend::X64 {

// x86Sim RAM 3: see A64::UserConfig::fastmem_unchecked
inline bool FastmemUnchecked(const A64::UserConfig& conf) {
    return conf.fastmem_unchecked && conf.fastmem_pointer && *conf.fastmem_pointer == 0 && !conf.silently_mirror_fastmem
        && conf.fastmem_address_space_bits == 47;
}
// The fastmem address of vaddr for code that does not check the range itself (LSE atomics, CAS).
inline Xbyak::RegExp FastmemBase(const A64::UserConfig& conf, Xbyak::Reg64 vaddr) {
    if (FastmemUnchecked(conf)) {
        return vaddr;
    }
    return Xbyak::util::r13 + vaddr;
}


class RegAlloc;

struct A64EmitContext final : public EmitContext {
    A64EmitContext(const A64::UserConfig& conf, RegAlloc& reg_alloc, IR::Block& block);

    A64::LocationDescriptor Location() const;
    bool IsSingleStep() const;
    FP::FPCR FPCR(bool fpcr_controlled = true) const override;

    bool HasOptimization(OptimizationFlag flag) const override {
        return conf.HasOptimization(flag);
    }

    const A64::UserConfig& conf;
    /// x86Sim: set when the block emits a HostCall (CallSVC, etc.); those blocks are not persisted.
    bool has_host_call = false;
    /// x86Sim RAM 3: unchecked fastmem, but this block's accesses faulted often: emit the inline check here.
    bool checked_memory = false;

    // Guest code for a compare that a block does again when it is left without having stored the flags: from the guest's
    // registers, which nothing has written since
    struct Redo {
        enum class Op : u8 { Sub, Add, And, Fp } op;
        bool wide;         // 64 bits
        bool from_result;  // a is not there any more, but the result is (And: the result is enough)
        int a, b;          // guest registers; < 0: the immediate
        s32 imm_a, imm_b;
    };
    // An exit (a side exit, or the block's terminal: nullptr) where the flags of a compare were left out
    struct ExitWithoutFlags {
        const IR::Inst* exit;
        HostFlags kind;
        bool in_host;  // the host flags have them still
        std::optional<Redo> redo;
        // The targets that may read them (bit 0: a side exit's, or then_; bit 1: else_): the way there stores them, from the host flags
        u8 stored_for = 0;
    };
    std::vector<ExitWithoutFlags> exits_without_flags;
    std::optional<ExitWithoutFlags> ExitOf(const IR::Inst* exit) const {
        for (const auto& e : exits_without_flags) {
            if (e.exit == exit) {
                return e;
            }
        }
        return std::nullopt;
    }
};

class A64EmitX64 final : public EmitX64 {
    friend struct FallbackThunkTest;

public:
    A64EmitX64(BlockOfCode& code, A64::UserConfig conf, A64::Jit* jit_interface);
    ~A64EmitX64() override;

    /**
     * Emit host machine code for a basic block with intermediate representation `block`.
     * @note block is modified.
     */
    /// flags_ahead: what LookAheadForFlags found for the block, without the lock
    BlockDescriptor Emit(IR::Block& block, const FlagsAhead& flags_ahead);

    /// x86Sim: emit a hand-written x86 objc_msgSend cache probe for conf.inline_objc_*.
    BlockDescriptor EmitInlineObjCMsgSend(IR::LocationDescriptor descriptor);

    /// x86Sim: persistent translation cache (dyld shared-cache blocks without host calls).
    size_t SavePersistentCache(const std::string& path, const u8 cache_uuid[16], u64 build_id,
                               u64 cache_lo, u64 cache_hi);
    /// shared_image: map the code from a relocated, linked copy of the file (`<path>.<layout hash>.map`, written by the
    /// first process with this layout when ASLR is off) so processes share its pages (Stage 4 step 2).
    size_t LoadPersistentCache(const std::string& path, const u8 cache_uuid[16], u64 build_id,
                               u64 cache_lo, u64 cache_hi, bool shared_image = false);
    std::vector<u64> DynamicDescriptors(u64 lo, u64 hi);  // Speed 31 (Jit::GetDynamicDescriptors)
    // x86Sim: fastmem faults taken, blocks retranslated with the address check (X86SIM_A64_PROFILE)
    u64 FastmemFaults() const { return fastmem_faults; }
    static std::string BlockCountHistogram();  // x86Sim: X86SIM_A64_BLOCKCOUNT
    CodePtr EmitInterpStub(const void* fn);  // x86Sim: tiered translation (UserConfig::interpret_threshold)
    u64 CheckedRetranslations() const { return checked_retranslations; }
    std::vector<u64> UsedImageDescriptors(u64 lo, u64 hi);  // RAM 2 (Jit::GetUsedImageDescriptors)
    static std::vector<u64> ReadPersistentDescriptors(const std::string& path, const u8 cache_uuid[16], u64 build_id);
    /// x86Sim Speed 18 (chunked AOT image): when set, Emit appends the block's direct successors (link targets, call
    /// return addresses) here, so a static builder can follow them.
    std::vector<u64>* aot_successors = nullptr;
    /// Save only the code from code_off on (one chunk's slot) as an "A64CK01" chunk file; offsets stay slab-absolute.
    size_t SaveChunk(const std::string& path, const u8 cache_uuid[16], u64 build_id, u64 cache_lo, u64 cache_hi, u64 code_off);
    /// Start a chunk: drop every registered block and emit from code_off on.
    void BeginChunk(u64 code_off);
    /// Constant pool bytes of a chunk or image file (empty on failure).
    static std::vector<u8> ReadPersistentPool(const std::string& path);
    /// Restore the union pool and put new constants from byte offset region_off on (parallel builders: disjoint regions).
    void SetConstantPoolRegion(const std::vector<u8>& pool, size_t region_off);

    void ClearCache() override;
    // After ClearCache: gives back what it keeps for the next translations. Only while no thread runs or looks up code.
    void ReleaseMemory();
    /// x86sim-retail: drops every live-translated block (not the static image's) and gives their memory back: the code
    /// pages (but those holding a pointer in `pinned`), the block, link, fastmem, reloc and range records, the fast
    /// dispatch table. The caller holds the shared lock and knows no thread runs translated code. Returns code bytes
    /// released.
    size_t DropLiveTranslations(const std::vector<CodePtr>& pinned);

    /// x86Sim: every link to its unlinked form, before a ClearCache while threads run translated code
    void UnlinkAll();

    /// Image cache (Jit::SaveImageCache and friends): translations of guest code from files, saved by one process
    /// and loaded by later ones. Loaded blocks stay unreachable until their guest range is activated.
    size_t SaveImageCache(std::FILE* f, const u8 key[16], u64 build_id, const std::vector<std::pair<u64, u64>>& ranges);
    size_t LoadImageCache(const u8* data, size_t size, const u8 key[16], u64 build_id);
    /// Guest code that will be in SaveImageCache's ranges (Jit::ExpectToSave): from now on, translations of other code
    /// go to another part of the code cache.
    void ExpectToSave(u64 lo, u64 hi);
    /// Before the block at pc is emitted: the part of the code cache it goes to
    void SelectPartFor(u64 pc);
    size_t ActivateCachedRange(u64 lo, u64 hi);
    /// The armed loaded block for location, registered now; nullptr when there is none. Not while emitting.
    CodePtr ActivateCachedBlock(IR::LocationDescriptor location);
    /// Whether a loaded block for location waits for its first lookup (a hint without the lock: ActivateCachedBlock
    /// decides)
    bool CachedBlockWaiting(IR::LocationDescriptor location) const;
    bool DiscardCachedRange(u64 lo, u64 hi);
    /// Image regions (Jit::BeginImageRegion and friends): code at a fixed offset of the image area, saved and loaded
    /// on its own, with its constants in a slice of the constant pool.
    bool BeginImageRegion(u64 region_off, u64 region_size, u64 pool_off, u64 pool_size);
    size_t ExtendImageRegion(int fd, u64 offset, const u8 key[16], u64 build_id);
    u64 ImageRegionUsed() const;
    size_t SaveImageRegion(std::FILE* f, const u8 key[16], u64 build_id);
    void EndImageRegion();
    size_t LoadImageRegion(int fd, u64 offset, const u8 key[16], u64 build_id);
    static size_t CountInImageRegion(int fd, u64 offset, const u8 key[16], u64 build_id, const std::vector<u64>& descriptors);
    // Entries of a region file's block and link tables
    struct RegionBlock {
        u64 desc;
        u32 off, size, guest_bytes, writes_flags_first;  // see BlockDescriptor
    };
    struct RegionLink {
        u64 target;
        u32 site_off;
        s32 stub;  // from the site
    };
    /// Persistable blocks translated since the cache was created or last emptied.
    u64 ImageCacheGrowth() const { return image_cache_growth; }
    /// Those of blocks with code in ranges, since the last load or save.
    u64 ImageCacheGrowth(const std::vector<std::pair<u64, u64>>& ranges) const;

    // x86sim: true when any translated (or static-image) block was found in the ranges
    bool InvalidateCacheRanges(const boost::icl::interval_set<u64>& ranges);

    /// x86Sim Speed 8 (shared translations): GetBlock's FastDispatch probe (one atomic 16-byte read of the entry the
    /// dispatcher would use) and fill (only with the shared mutex held).
    CodePtr FastDispatchProbe(u64 location_descriptor) const;
    void FastDispatchFill(u64 location_descriptor, CodePtr code_ptr);
    size_t FastDispatchEntries() const { return fast_dispatch_entries.load(std::memory_order_relaxed); }
    /// Default on (Speed 9); X86SIM_A64_GETBLOCK_FD=0: the old way (the dispatcher's miss path fills).
    static bool GetBlockFillsFastDispatch();

    // x86Sim: with shared_translations, guards the block map, patch/fastmem info and emission.
    std::recursive_mutex shared_mutex;

    struct PersistEntry {
        u64 location_descriptor;
        CodePtr entrypoint;
        size_t size;
    };
    /// x86Sim: approximate host bytes held by the emitter's maps, one "name MB" list for memlog.
    std::string MemoryReport() const;

    /// x86Sim: emitter-recorded relocation for absolute host Imm64 embeds (AOT stage 4 precursor).
    /// On load: *(u64*)(code_begin + offset) += new_base[kind] - old_base[kind].
    enum class RelocKind : u8 {
        CodeBegin = 0,          // JIT translated-code slab (GetCodeBegin)
        ReturnFromRun = 1,      // dispatcher leave
        ForceReturn = 2,
        TermFastDispatch = 3,   // terminal_handler_fast_dispatch_hint
        TermPopRSB = 4,
        FastDispatchTable = 5,  // fast_dispatch_table.near
        ObjcHitCounter = 6,
        ObjcMissCounter = 7,
        CallbackThis = 8,       // conf.callbacks
        Count = 9,
    };
    struct RelocEntry {
        u32 offset;  // byte offset from GetCodeBegin()
        RelocKind kind;
    };
    std::vector<RelocEntry, MetaAlloc<RelocEntry, kMetaRelocs>> reloc_entries;

    /// Emit `mov reg, Imm64(value)` and record a reloc when value is relative to `kind`.
    void EmitMovAbs64(const Xbyak::Reg64& reg, u64 value, RelocKind kind);
    // x86Sim Typing 1: the fast dispatch probe inline (see EmitInlineFastDispatch)
    void EmitNearDispatchProbe(Xbyak::Label& miss);
    void EmitIndirectBranchHaltCheck();
    void EmitStaticLocationDescriptor(IR::LocationDescriptor location, const Xbyak::Reg64& pc);
    bool block_sets_fpcr = true;  // whether the block being emitted writes FPCR (its exits' FPCR is not its entry's)
    bool NearDispatch(IR::LocationDescriptor location) const;

protected:
    const A64::UserConfig conf;
    A64::Jit* jit_interface;
    BlockRangeInformation<u64> block_ranges;

    struct FastDispatchEntry {
        u64 location_descriptor = 0;  // x86Sim: stored inverted (~desc), so all-zero memory is an empty entry
        const void* code_ptr = nullptr;
    };
    static_assert(sizeof(FastDispatchEntry) == 0x10);
    // x86Sim: 64K entries (1 MB) instead of 1M (16 MB, all touched when cleared): there is one Jit per guest thread
    // x86Sim: 256K entries (4 MB); 64K thrashed with 175K-750K-block hot sets (SpringBoard startup: ~35% in GetBlock).
    // x86Sim Speed 7: set per process before the emitter exists (SetFastDispatchEntries): 64K for daemons.
    const size_t fast_dispatch_table_size = NextFastDispatchEntries();
    // How many of the entries are in use. The hash spreads a few thousand entries over every page of the whole table, so
    // with shared translations the table starts with this many and doubles when entries begin to replace each other
    // (FastDispatchFill). The emitted lookup has the number in the mask of one instruction, fast_dispatch_mask_imm.
    static constexpr size_t kFirstFastDispatchEntries = 0x4000;
    std::atomic<size_t> fast_dispatch_entries{fast_dispatch_table_size};
    size_t fast_dispatch_replaced = 0;  // live entries replaced by another block's since the table last grew
    u32* fast_dispatch_mask_imm = nullptr;
    static u32 FastDispatchMask(size_t entries) { return static_cast<u32>((entries - 1) * sizeof(FastDispatchEntry)); }
    void GrowFastDispatchTable();
    static size_t NextFastDispatchEntries();
    // x86Sim: mapped right after the code cache (a fixed address relative to it, so code that embeds the table's
    // address is identical in processes with the same code cache address: shared AOT image). 16-byte atomic entries.
    // Before it a small table that the code of indirect jumps reads itself (EmitNearDispatchProbe): what cost most in an
    // indirect call was not its instructions but the entry of the large table, a cache miss. Entries: the guest PC and its
    // code, written and read as one aligned 16-byte access. The index has bits from 21 on mixed in: libraries that start at
    // round addresses have their code at the same low bits.
    // It is 512 KB, of which a process uses 128 KB until it has looked up many blocks: it grows with the large one. The mask of
    // the index is in the word before the table. A thread may still use an old mask, so an entry can be in the place that any
    // mask since the start gives it; it has the whole PC, so none is found by mistake.
    struct alignas(16) NearEntry {
        u64 pc;
        u64 code;
    };
    static constexpr size_t kNearEntries = 32768;
    static constexpr size_t kFirstNearEntries = 8192;
    static constexpr size_t kNearMaskBytes = 4096;  // the page before the table
    static constexpr size_t NearIndex(u64 pc, size_t entries) { return ((pc ^ (pc >> 21)) >> 2) & (entries - 1); }
    struct FastDispatchStorage {
        explicit FastDispatchStorage(BlockOfCode& code);
        ~FastDispatchStorage();
        FastDispatchEntry* data() const { return reinterpret_cast<FastDispatchEntry*>(near + kNearEntries); }
        size_t Bytes() const { return kNearMaskBytes + kNearEntries * sizeof(NearEntry) + size * sizeof(FastDispatchEntry); }
        u32* NearMask() const { return reinterpret_cast<u32*>(near) - 1; }  // in units of a quarter entry
        size_t size;
        NearEntry* near;
        bool mapped;  // by itself, not with the code
    } fast_dispatch_table{code};
    size_t near_entries = kNearEntries;  // in use. Under the lock
    void SetNearEntries(size_t entries);
    // Stores an empty entry, a new one each time (GenTerminalHandlers). Under the lock
    void EmptyNearEntry(size_t index);
    u64 near_empty = 0;
    void ClearFastDispatchTable();
    // x86Sim Perf 14: pinned guest registers (UserConfig::pinned_regs) in r12/r13/r14
    static size_t GuestRegOffset(int guest) {
        return guest == 32 ? JSO(cpsr_nzcv) : guest == 31 ? JSO(sp) : JSO(reg) + sizeof(u64) * static_cast<size_t>(guest);
    }
    std::optional<Xbyak::Reg64> PinnedHost(int guest) const {
        static const Xbyak::Reg64 hosts[4] = {Xbyak::util::r12, Xbyak::util::r13, Xbyak::util::r14, Xbyak::util::rbp};
        for (size_t i = 0; i < 4; i++) {
            if (conf.pinned_regs[i] == guest) {
                return hosts[i];
            }
        }
        return std::nullopt;
    }
    bool IsPinnedHost(int host) const {
        return std::any_of(conf.pinned_regs.begin(), conf.pinned_regs.end(), [&](int guest) { return guest >= 0 && PinnedHost(guest)->getIdx() == host; });
    }
    // The guest registers that the block being emitted reads and that it keeps in host registers from round to round, because
    // it jumps to its own start. Every write goes to the JitState too: whatever leaves the block or looks at the guest's
    // registers finds them there. The loads are at the block's start, and only its own jump goes past them (LoopLoads).
    static constexpr std::array<int, 4> kLoopHosts{8, 9, 10, 11};  // (no operation asks for one of these)
    std::array<int, 4> loop_regs{-1, -1, -1, -1};
    const u8* loop_entry = nullptr;
    u32 loop_loads = 0;
    void FindLoopRegisters(A64EmitContext& ctx);
    std::optional<Xbyak::Reg64> LoopHost(int guest) const {
        for (size_t i = 0; i < loop_regs.size(); i++) {
            if (loop_regs[i] == guest) {
                return Xbyak::Reg64{kLoopHosts[i]};
            }
        }
        return std::nullopt;
    }
    std::optional<Xbyak::Reg64> KeptHost(int guest) const {
        const auto p = PinnedHost(guest);
        return p ? p : LoopHost(guest);
    }
    static bool IsLoopHost(int host) { return std::find(kLoopHosts.begin(), kLoopHosts.end(), host) != kLoopHosts.end(); }
    // Set of a guest register that LoopHost gives
    void EmitSetLoopRegister(A64EmitContext& ctx, const Xbyak::Reg64& host, int guest, IR::Inst* inst, size_t arg, bool wide);
    void EmitPinnedStore();
    void EmitPinnedLoad();
    // around a memory callback in a fastmem fallback (UserConfig::memory_callbacks_access_registers)
    void EmitFallbackPinnedStore() {
        if (conf.memory_callbacks_access_registers) {
            EmitPinnedStore();
        }
    }
    void EmitFallbackPinnedLoad() {
        if (conf.memory_callbacks_access_registers) {
            EmitPinnedLoad();
        }
    }
    void LoadGuestX(const Xbyak::Reg64& dst, int guest);
    void StoreGuestX(int guest, const Xbyak::Reg64& src);
    FastDispatchEntry* FastDispatchSlot(u64 location_descriptor) const;

    void (*memory_read_128)();
    void (*memory_write_128)();
    void (*memory_exclusive_write_128)();
    void GenMemory128Accessors();

    FallbackTable read_fallbacks;
    FallbackTable write_fallbacks;
    FallbackTable exclusive_write_fallbacks;
    void GenFastmemFallbacks();

    const void* terminal_handler_pop_rsb_hint;
    const void* terminal_handler_call_stack_miss = nullptr;
    const void* terminal_handler_br_check = nullptr;
    const void* terminal_handler_call_check = nullptr;
    std::optional<u64> x30_stored;  // the constant the block being emitted stored to x30 last
    const void* terminal_handler_fast_dispatch_hint = nullptr;
    // x86Sim Load 1: unlinked links go here with the guest PC in rax (EmitRel32Link)
    const void* terminal_handler_store_pc_dispatch = nullptr;
    void GenTerminalHandlers();
    void GenImageSlots();
    // where a block whose next PC is stored goes on
    const void* DispatchAddress() const { return terminal_handler_fast_dispatch_hint ? terminal_handler_fast_dispatch_hint : code.GetReturnFromRunCodeAddress(); }

    // Microinstruction emitters
    void EmitPushRSB(EmitContext& ctx, IR::Inst* inst);
    // x86Sim: the return location of the call the block being emitted ends in (its PushRSB)
    std::optional<IR::LocationDescriptor> pending_call;
    // code of the terminal that rarely runs: the unlinked halves of its links (first, see ColdCode), and the rest
    std::vector<std::function<void()>> terminal_links, terminal_cold;
    std::vector<std::function<void()>> terminal_tail;  // what comes behind a block's end, in its hot code: links in it are saved with the block
    static std::pair<const u8*, const u8*> ColdCode(const u8* link_stub);
    void EmitCallTerminal(const IR::Terminal& terminal, IR::LocationDescriptor initial_location, bool is_single_step);
    void EmitCallReturnSite(IR::LocationDescriptor next);
    void EmitNoRoom(std::shared_ptr<Xbyak::Label> full, std::shared_ptr<Xbyak::Label> go_on, std::optional<IR::LocationDescriptor> target);
    bool IsForward(const IR::Term::LinkBlock& link, IR::LocationDescriptor from) const;
    static constexpr int kJmp = -1, kCall = -2;
    // The image builder (aot_successors) drops a block's final jump to the block emitted right after it: that one starts
    // where the jump was. Only there: no thread runs the code yet.
    struct FinalJump {
        IR::LocationDescriptor block, target;
        const u8* start;  // with the padding before it
        const u8* site;
        s32 stub;
        u64 chain_pc;   // the guest PC of the first of the blocks that run into each other up to this one
        bool after_call;  // the return site of a call
    };
    std::optional<FinalJump> final_jump;
    IR::LocationDescriptor emitting{0};
    bool JoinFinalJump(const IR::Block& block);
    std::optional<HostLoc> ResultHint(IR::Block& block, IR::Block::iterator it) const;
    void RestoreFinalJump(const FinalJump& jump);
    std::vector<IR::LocationDescriptor> JoinedBefore(IR::LocationDescriptor block);
    bool RunsIntoNext(const StaticImage::Block& b) const;
    void EmitRel32Link(int op, IR::LocationDescriptor target);  // op: kJmp, kCall or the condition code of a jcc
    void EmitBranch(int cc, const IR::Terminal& then_, const IR::Terminal& else_, IR::LocationDescriptor initial_location, bool is_single_step);
    // the guest PC the terminal goes to is in rax and not stored: the block's last instruction was its SetPC
    bool pc_in_rax = false;
    void LoadTerminalPC();
    void StoreTerminalPC();

    // x86Sim: finds the compares whose flags nothing reads but the branches and selects right after them
    void FindUnreadFlags(A64EmitContext& ctx, const FlagsAhead& ahead);

    // The flags of a compare may be left out at the end of a block too. The rule: a block may be entered without right flags
    // only if it writes NZCV before it reads it and before it can be left (BlockDescriptor::writes_flags_first). Such an exit
    // is a link to WithoutFlags(target), a name that only those blocks answer to. Until one does, and at a halt, the exit goes
    // through its rarely run code, which stores the flags. So nothing depends on what the guest's code was when the exit was
    // translated, and a thread that stops, by a halt or because its target is gone, has right flags. What is left: a load or
    // store faults between a compare and the instruction that overwrites its flags. They are old in the state seen there and at
    // any halt from there until the program next writes them (SetPstate is kept), and the thread finds old flags if that code
    // is replaced, before it goes on, by code that reads them.
    static constexpr u64 kWithoutFlags = u64(1) << 58;  // no bit of A64::LocationDescriptor
    static IR::LocationDescriptor WithoutFlags(IR::LocationDescriptor location) { return IR::LocationDescriptor{location.Value() | kWithoutFlags}; }
    CodePtr LinkedTo(IR::LocationDescriptor target) const;
    std::optional<A64EmitContext::ExitWithoutFlags> exit_without_flags;  // for the exit that is being emitted
    void EmitStoreFlags(const A64EmitContext::ExitWithoutFlags& e);
    void EmitRedo(const A64EmitContext::Redo& redo, HostFlags kind);
    std::array<const void*, 4> terminal_handler_store_flags{};  // by HostFlags

#define OPCODE(...)
#define A32OPC(...)
#define A64OPC(name, type, ...) void EmitA64##name(A64EmitContext& ctx, IR::Inst* inst);
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC

    // Helpers
    std::string LocationDescriptorToFriendlyName(const IR::LocationDescriptor&) const override;

    // Fastmem information
    using DoNotFastmemMarker = std::tuple<IR::LocationDescriptor, unsigned>;
    // x86Sim: keep the fault→fallback map to two u64s. The marker/recompile flag live in a
    // side map that stays empty when recompile_on_fastmem_failure is false (our default),
    // shrinking ~1.5M-entry bucket storage from ~224 MB (56 B/entry) to ~128 MB (32 B/entry).
    FastmemTable fastmem_patch_info;
    // x86Sim RAM 3 (under the fastmem callback's lock): fastmem faults; fault rip -> count; blocks retranslated with
    // the inline address check after one of their sites faulted kCheckAfterFaults times (unchecked fastmem only).
    u64 fastmem_faults = 0;
    std::map<u64, u64> fault_sites;
    tsl::robin_set<u64> checked_blocks;
    // x86Sim Perf 1d: the image block containing a host address, without a scan of every block (OnFastmemFault).
    // The image's blocks are sorted by guest PC and a library's blocks share a slot of the code, so consecutive groups
    // of kStaticGroup blocks span narrow code ranges: [lo, hi) per group. They come with the mapped .idx (~350 KB for
    // 11M blocks): built by each process on its first use they read the whole block array (~180 MB), under the emitter
    // lock. A block containing the address belongs to a group whose range contains it, so only those are scanned.
    static constexpr size_t kStaticGroup = 256;
    struct StaticGroup {
        u32 lo, hi;
    };
    const StaticGroup* static_groups = nullptr;  // in the .idx, or own_groups; null: not built yet
    std::vector<StaticGroup> own_groups;         // without a mapped .idx
    size_t StaticGroupCount() const { return (static_image.n_blocks + kStaticGroup - 1) / kStaticGroup; }
    std::vector<StaticGroup> BuildStaticGroups() const;
    std::optional<u64> StaticImageBlockAt(u64 off);
    size_t checked_retranslations = 0;
    static constexpr u64 kCheckAfterFaults = 8;
    void OnFastmemFault(u64 rip);
public:
    /// x86Sim: the location descriptor of the block (dynamic or static image) whose code contains host address rip.
    std::optional<u64> BlockContaining(u64 rip);
    std::atomic<u64>* shared_invalidate_gen = nullptr;  // SharedCode::invalidate_gen (bumped when a block is retranslated checked)
protected:
    std::vector<FastmemTable::StaticEntry> static_fm_own;  // static fastmem sites when the index file is not mapped
    void PublishStaticIndex(const std::string& idx_path, std::vector<FastmemTable::StaticEntry> fm, std::vector<u64> cbs, bool complete);
    bool MapStaticIndex(const std::string& idx_path, u8* begin);
    // The guest access of each fastmem site: of the blocks translated here, and of those loaded from an image cache. A
    // loaded region has its own table (LoadedRegion::markers).
    RecompileMarkerTable fastmem_recompile_markers, loaded_markers;
    void AddRecompileMarker(u64 site, const DoNotFastmemMarker& marker) {
        fastmem_recompile_markers.Add(site, {std::get<0>(marker).Value(), std::get<1>(marker)});
    }
    std::set<DoNotFastmemMarker> do_not_fastmem;
    // Inline atomics that restart on a host fault (UserConfig::recompile_on_atomic_fastmem_failure): faulting host
    // instruction -> (block, guest instruction), and the guest instructions that call the callback from then on.
    tsl::robin_map<u64, std::pair<IR::LocationDescriptor, IR::LocationDescriptor>> atomic_restart_sites;
    std::set<u64> do_not_inline_atomic;
    // The restart sites of the blocks loaded from an image cache, sorted by host offset from loaded_sites_base: searched on
    // a fault (FindAtomicRestart) instead of being inserted into the map above one by one when the file is loaded.
public:
    struct LoadedMarker {
        u32 site_off, inst;
        u64 block_desc;
    };
    struct LoadedRestart {
        u32 site_off, pad;
        u64 block_desc, instruction_desc;
    };
protected:
    u64 loaded_sites_base = 0;
    std::vector<LoadedRestart> loaded_restarts;
    // A loaded image region: its code is mapped from the file (pages are read when they run, and shared with other
    // processes until one is written), its tables are read from the file where they are mapped, sorted, when they
    // are needed. Offsets are from base.
    struct ArmedRanges {
        // Changed under the emitter's lock, and what runs is decided under it. CachedBlockWaiting reads without the lock,
        // for a hint only: it can miss a new range, or see the end of one with the start of an older one in its place.
        struct Range {
            std::atomic<u64> lo{0}, hi{0};
        };
        std::array<Range, 8> ranges;
        bool Cover(u64 lo, u64 hi) const;
        bool Empty() const;
        void Add(u64 lo, u64 hi);
    };
    struct LoadedRegion {
        u64 base, size, mapped;
        u64 pool_off, pool_size;
        u64 guest_lo, guest_hi;  // the guest code of its blocks
        u32 max_guest_bytes;
        const RegionBlock* blocks;  // sorted by guest PC
        size_t n_blocks;
        const u32* by_offset;  // the blocks' indices, sorted by their places in the code
        // The jumps between these blocks, sorted by target. They are finished in the file, so nothing is written into the
        // code while the blocks are used, and its pages stay shared; and a block may run without having been looked up.
        // Only when a part of the region's guest code is mapped, the jumps to the blocks outside of it are taken back.
        const RegionLink* links;
        size_t n_links;
        const LoadedMarker* markers;  // sorted by site
        size_t n_markers;
        const LoadedRestart* restarts;  // sorted by site
        size_t n_restarts;
        StaticImage::ZeroBits dropped;          // blocks that are not used any more: no jump leads to them
        StaticImage::ZeroBits closed;           // blocks whose code is not mapped while that of others is: no jump either
        size_t n_dropped, n_closed;
        std::unique_ptr<ArmedRanges> armed;     // the guest code that is mapped (threads read it without the lock)
        void* tables;                           // mapping of the file's tables
        size_t tables_size;
    };
    std::vector<LoadedRegion> loaded_regions;  // sorted by base
    std::vector<std::pair<u64, size_t>> regions_by_guest;  // (guest_lo, index into loaded_regions), sorted
    const LoadedRegion* RegionAt(u64 rip) const;
    LoadedRegion* RegionForGuest(u64 pc);
    static size_t RegionBlockIndex(const LoadedRegion& r, u64 desc);  // n_blocks: none
    static std::optional<u64> RegionBlockAt(const LoadedRegion& r, u64 off);
    static size_t ArmedBlocks(const LoadedRegion& r);
    void LinkRegionBlock(const LoadedRegion& r, size_t i, bool link);
    void DropRegionBlock(LoadedRegion& r, size_t i);
    bool DropLoadedBlock(IR::LocationDescriptor location) override;
    CodePtr ActivateRegionBlock(IR::LocationDescriptor location, u64 pc);
    bool InImageRegion(u64 desc);
    void UnloadImageRegions();
    // The callbacks of a region file's fastmem fallback classes in this process, or nothing when one is unknown.
    std::optional<std::vector<u64>> RegionCallbacks(int fd, u64 offset, size_t n) const;
    // The host values code in the image area loads from the prelude (GenImageSlots), by RelocKind
    u64* image_slots = nullptr;
    // Relocations of code emitted into the image area (host address of the immediate)
    std::vector<std::pair<u64, RelocKind>> image_relocs;
    // The image region code is being emitted into (BeginImageRegion), or null
    const u8* image_region_begin = nullptr;
    u64 image_region_mapped = 0;  // bytes at its start that ExtendImageRegion mapped from a file
    u64 image_region_pool_off = 0;
    std::optional<DoNotFastmemMarker> FindRecompileMarker(u64 rip) const;
    std::optional<std::pair<IR::LocationDescriptor, IR::LocationDescriptor>> FindAtomicRestart(u64 rip) const;
    bool AtomicRestart() const;
    bool InlineAtomic(IR::Inst* inst) const;

    // Image cache: the blocks of a loaded file, sorted by guest PC, and their link sites, sorted by site offset.
    struct CachedBlock {
        enum State : u32 {
            Dropped,  // invalidated or replaced: never used nor saved
            Pending,  // loaded; its code is not mapped in this process (yet)
            Armed,    // its code is mapped: registered on first lookup
            Active,   // registered (block_descriptors has it)
        };
        u64 desc;
        u64 ep;  // host address of the code
        u32 size;
        u32 guest_bytes;
        bool writes_flags_first;
        State state;
    };
    static u64 CachedPC(const CachedBlock& b) { return A64::LocationDescriptor{IR::LocationDescriptor{b.desc}}.PC(); }
    struct CachedLink {
        u64 target;
        u64 site;  // host address
        s32 stub;  // from the site
    };
    std::vector<CachedBlock> cached_blocks;
    std::vector<CachedLink> cached_links;
    u32 cached_max_guest_bytes = 0;
    size_t cached_armed = 0;           // of cached_blocks
    bool region_blocks_armed = false;  // any, of any region
    u64 image_cache_growth = 0;
    u64 image_cache_end = 0;  // where the code of the last load or save ends
    std::vector<std::pair<u64, u64>> expected_ranges;  // ExpectToSave: sorted, disjoint
    void ClearImageCache();
    bool DropCachedBlocks(u64 lo, u64 hi, bool armed_only, tsl::robin_set<IR::LocationDescriptor>* registered);
    // The tables of the loaded blocks, for CachedBlockWaiting
    struct CachedIndex {
        struct Region {
            u64 guest_lo, guest_hi;
            const RegionBlock* blocks;
            size_t n_blocks;
            const u64* dropped;
            const ArmedRanges* armed;
        };
        std::vector<Region> regions;  // sorted by guest_lo
        const CachedBlock* blocks = nullptr;
        size_t n_blocks = 0;
    };
    std::atomic<const CachedIndex*> cached_index{nullptr};
    std::vector<std::unique_ptr<const CachedIndex>> cached_indexes;
    void PublishCachedIndex();
    u64 PreludeLayoutHash() const;
    void CurrentRelocBases(u64* bases) const;  // RelocKind::Count entries
    void EmitAtomicRestart(A64EmitContext& ctx, IR::Inst* inst, std::vector<const void*> sites);
    std::optional<FakeCall> AtomicRestartCallback(u64 rip);
    std::optional<DoNotFastmemMarker> ShouldFastmem(A64EmitContext& ctx, IR::Inst* inst) const;
    FakeCall FastmemCallback(u64 rip);
    // x86Sim: folded [base + disp] accesses (EmitContext::folded_adds)
    void FindComputedAtUse(A64EmitContext& ctx);
    void FoldAddresses(A64EmitContext& ctx);
    void FoldedFaultAdjust(u64 rip, FakeCall& fc);
    void GenFoldedFixups();
    std::vector<std::pair<const IR::Inst*, size_t>> fold_scratch;
    std::array<u64, 16> folded_fixups{};

    // Memory access helpers
    void EmitCheckMemoryAbort(A64EmitContext& ctx, IR::Inst* inst, Xbyak::Label* end = nullptr);
    void EmitAtomicCAS(A64EmitContext& ctx, IR::Inst* inst, size_t log2);
    template<std::size_t bitsize, auto callback>
    void EmitMemoryRead(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitMemoryWrite(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveReadMemory(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveWriteMemory(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveReadMemoryInline(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveWriteMemoryInline(A64EmitContext& ctx, IR::Inst* inst);

    // Terminal instruction emitters
    // x86Sim: a side exit's taken path (EmitA64SideExitIf/IfBit)
    void EmitSideExitLink(A64EmitContext& ctx, const IR::Inst* inst, IR::LocationDescriptor target);
    bool SideExitIsOneJump(const A64EmitContext& ctx, const IR::Inst* inst, IR::LocationDescriptor target) const;
    void EmitSideExitJump(const A64EmitContext& ctx, const IR::Inst* inst, int cc, IR::LocationDescriptor target);
    int side_exit_cc = 5;  // the host condition of the side exit's bit: ZF, CF as the IsZero, TestBit right before left it, or NZ
    void EmitTerminalImpl(IR::Term::Interpret terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::ReturnToDispatch terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::LinkBlock terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::LinkBlockFast terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::PopRSBHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::FastDispatchHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::If terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::CheckBit terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::CheckHalt terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;

    // Patching
    void Unpatch(const IR::LocationDescriptor& target_desc) override;
    void EmitPatchJg(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchJz(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchJmp(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchMovRcx(CodePtr target_code_ptr = nullptr) override;
};

}  // namespace Dynarmic::Backend::X64
