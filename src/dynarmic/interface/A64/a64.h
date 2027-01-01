/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "dynarmic/interface/A64/config.h"
#include "dynarmic/interface/halt_reason.h"

namespace Dynarmic {
namespace A64 {

class Jit final {
public:
    explicit Jit(UserConfig conf);

    /// x86Sim: one translation cache (code, block map, fast dispatch table) shared by several Jits, e.g. one per
    /// host thread of a process. conf.shared_translations must be set; conf.callbacks must be thread-agnostic.
    struct SharedCode;
    static std::shared_ptr<SharedCode> MakeSharedCode(UserConfig conf);
    /// A Jit with its own guest state over a shared translation cache. Of conf only processor_id, tpidr_el0 and
    /// tpidrro_el0 are used (they are per-thread); everything else comes from the shared cache's config.
    Jit(UserConfig conf, std::shared_ptr<SharedCode> shared);
    /// x86Sim: translation statistics of a shared cache (profiling).
    struct SharedStats {
        std::uint64_t blocks = 0, guest_instructions = 0, code_bytes = 0, translate_ns = 0, lookups = 0;
        /// x86Sim Perf 1 (X86SIM_A64_PROFILE only): GetBlock calls, of them from the emitted dispatcher's miss path
        /// (LookupBlockThunk), and where they were answered (per-thread L0, FastDispatch probe, lock-free map)
        std::uint64_t getblock = 0, thunk = 0, l0_hits = 0, probe_hits = 0, lf_hits = 0;
        /// x86Sim: fastmem faults taken, and blocks retranslated with the address check after them
        std::uint64_t fastmem_faults = 0, checked_retranslations = 0;
        /// x86Sim: interpreted (UserConfig::interpret_threshold): blocks run, guest instructions run, PCs sent to translation
        std::uint64_t interp_blocks = 0, interp_insns = 0, interp_unsupported = 0;
        /// x86Sim (X86SIM_A64_PROFILE only): of translate_ns, the translating threads' CPU time, and the time spent
        /// waiting for the shared lock before emitting (translate_ns is wall time: a thread preempted while
        /// translating counts too)
        std::uint64_t translate_cpu_ns = 0, translate_lock_ns = 0;
        /// Entries of the fast dispatch table in use: it grows with the blocks that are looked up
        std::uint64_t fast_dispatch_entries = 0;
    };
    static SharedStats GetSharedStats(const SharedCode& shared);
    /// x86Sim (X86SIM_A64_BLOCKCOUNT=1): how often the translated blocks ran, as a histogram line (empty when off)
    static std::string BlockCountHistogram();
    /// x86Sim Perf 1 (X86SIM_A64_PROFILE): the guest PCs looked up most through the dispatcher's C++ path, (count, pc)
    static std::vector<std::pair<std::uint64_t, std::uint64_t>> TopThunkTargets(std::size_t n, bool callers = false);
    /// x86Sim RAM 4: runs fn(arg) with the shared emitter lock held (every write to translated code, including the
    /// AOT image's link sites, happens under it): libarm64jit drops page-table entries of clean image pages.
    static void WithSharedLock(SharedCode& shared, void (*fn)(void*), void* arg);
    /// x86Sim: the translation lock held across a fork() (libarm64jit's malloc fork hooks): a child forked while
    /// another thread translated would wait for it forever.
    static void LockShared(SharedCode& shared);
    static void UnlockShared(SharedCode& shared);
    /// Invalidates the translations of guest code in [start_address, start_address + length) for every Jit on the
    /// shared cache, like InvalidateCacheRange on one of them. The blocks are unlinked at once; a Jit executing one
    /// finishes it.
    static void InvalidateCacheRange(SharedCode& shared, std::uint64_t start_address, std::size_t length);
    /// Bytes of the shared code cache not yet used.
    static std::size_t SpaceRemaining(SharedCode& shared);
    /// Drops every translation of the shared cache and emits new code from the start of the cache again. Shared code
    /// is otherwise never freed (see UserConfig::code_cache_low_water). The memory goes back to the system. The caller
    /// guarantees that no Jit on the shared cache runs, or is inside a callback, until this returns.
    static void ResetCode(SharedCode& shared);
    /// x86sim-retail: in a child forked with the translation lock held (LockShared in a pthread_atfork prepare
    /// handler): the lock as new. Unlocking it there fails (a recursive mutex checks its owner, whose thread id the
    /// child does not have), and the child would wait for it at its first translation.
    static void ResetSharedLockInChild(SharedCode& shared);
    /// x86sim-retail: drops every block this process translated itself (not the AOT image's) and gives their memory back
    /// (code pages, records, the fast dispatch table). No thread may be running translated code: the caller holds them
    /// out of Run. Returns the code bytes released.
    static std::size_t DropLiveTranslations(SharedCode& shared);
    /// x86Sim Speed 31: descriptors of the blocks this process translated itself (not the image's), persistable ones
    /// with a guest PC in [lo, hi) (training feedback from processes that run on the AOT image).
    static std::vector<std::uint64_t> GetDynamicDescriptors(SharedCode& shared, std::uint64_t lo, std::uint64_t hi);
    /// x86Sim RAM 2 (JIT): descriptors of the AOT image's blocks this process has run (registered on lookup), guest PC
    /// in [lo, hi): with GetDynamicDescriptors, everything the process used (the .live training file's aging).
    static std::vector<std::uint64_t> GetUsedImageDescriptors(SharedCode& shared, std::uint64_t lo, std::uint64_t hi);
    /// x86Sim: host memory held by the shared emitter's maps (memlog; takes the shared lock).
    static std::string GetMemoryReport(SharedCode& shared);
    /// x86Sim: dump translated blocks whose guest PC is in [cache_lo, cache_hi) to path.
    /// Keyed by cache_uuid (16 bytes) + build_id. Returns bytes written, or 0 on failure.
    static std::size_t SavePersistentCache(SharedCode& shared, const std::string& path,
                                           const std::uint8_t cache_uuid[16], std::uint64_t build_id,
                                           std::uint64_t cache_lo, std::uint64_t cache_hi);
    /// Image cache: translations of guest code that comes from files, reused by later processes. ranges are sorted,
    /// disjoint [lo, hi) guest address ranges; the persistable blocks with a guest PC in one of them are written to f
    /// at its current position (blocks loaded by LoadImageCache that were neither activated nor invalidated
    /// included). The file holds key and build_id and is only loaded with the same ones, by a Jit with the same
    /// configuration and host CPU features. Returns the bytes written, 0 when nothing was written.
    static std::size_t SaveImageCache(SharedCode& shared, std::FILE* f, const std::uint8_t key[16], std::uint64_t build_id,
                                      const std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges);
    /// Guest code in [lo, hi) will be in SaveImageCache's ranges. Once this was called, translations of all other code go
    /// to another part of the cache, so that they leave no holes in the file, which would take memory in every process
    /// that loads it. Only a hint: SaveImageCache decides by its ranges, and leaves out what it finds in the other part.
    static void ExpectToSave(SharedCode& shared, std::uint64_t lo, std::uint64_t hi);
    /// Loads a file written by SaveImageCache into a shared cache that has not translated anything yet. None of the
    /// loaded blocks runs before ActivateCachedRange covers its guest code. Returns the blocks loaded, 0 when the file
    /// does not fit (other key, build or configuration, damaged), in which case the cache is unchanged.
    static std::size_t LoadImageCache(SharedCode& shared, const std::uint8_t* data, std::size_t size,
                                      const std::uint8_t key[16], std::uint64_t build_id);
    /// Makes the loaded blocks whose guest code lies in [lo, hi) available: each is used, instead of a translation,
    /// when its location is first looked up. The caller guarantees that this memory holds the same code as when the
    /// file was saved. Returns the blocks made available. Invalidating memory withdraws the available blocks in it;
    /// loaded blocks not made available yet are not affected (they are not in use): the caller drops them with
    /// DiscardCachedRange when other code takes the place of the code they were made from.
    static std::size_t ActivateCachedRange(SharedCode& shared, std::uint64_t lo, std::uint64_t hi);
    /// Drops the loaded blocks whose guest code overlaps [lo, hi) and that are not in use yet: they are neither used
    /// nor saved any more.
    static void DiscardCachedRange(SharedCode& shared, std::uint64_t lo, std::uint64_t hi);
    /// Image regions (UserConfig::image_area_size): translations made into a region at a fixed offset of the image area,
    /// with their constants in a slice of the constant pool, are saved on their own and can be loaded by any process
    /// with the same prelude layout, at any time and next to other regions (one per guest library, say).
    /// The image area's size, and the byte range of the constant pool open to slices (0, 0, 0: no image area).
    static void ImageAreaLayout(SharedCode& shared, std::uint64_t& area_size, std::uint64_t& pool_slice_begin, std::uint64_t& pool_end);
    /// Emits the following translations (Pretranslate, PretranslateCollect) into [region_off, region_off + region_size)
    /// of the image area, with new constants in [pool_off, pool_off + pool_size) of the pool. Drops every translation
    /// the cache has. Only for a builder whose Jits do not run. False when the ranges do not fit.
    static bool BeginImageRegion(SharedCode& shared, std::uint64_t region_off, std::uint64_t region_size,
                                 std::uint64_t pool_off, std::uint64_t pool_size);
    /// Continues a region that SaveImageRegion wrote: right after BeginImageRegion with the same offsets, takes over the
    /// blocks of the file open as fd (from offset on), so that only new blocks are translated and what SaveImageRegion
    /// writes next has both. Jumps of the old blocks to new ones are linked. The old code is mapped from the file, which
    /// must not change until EndImageRegion. Returns the blocks taken over, or 0, with the region left empty, when the
    /// file does not fit (as for LoadImageRegion) or needs more than the region has.
    static std::size_t ExtendImageRegion(SharedCode& shared, int fd, std::uint64_t offset, const std::uint8_t key[16], std::uint64_t build_id);
    /// Bytes of the region in use (and of its pool slice, when pool_used is given).
    static std::uint64_t ImageRegionUsed(SharedCode& shared, std::uint64_t* pool_used = nullptr);
    /// Writes the region's persistable blocks to f, at its current position, which must be a multiple of the page size
    /// (with key and build_id, checked on load). Returns the bytes written.
    static std::size_t SaveImageRegion(SharedCode& shared, std::FILE* f, const std::uint8_t key[16], std::uint64_t build_id);
    /// Back to the cache's own code; the region's translations are dropped.
    static void EndImageRegion(SharedCode& shared);
    /// Loads the region file open as fd (from offset, a multiple of the page size, on) into its place in the image area while Jits on the cache may run: its code is
    /// mapped from the file (read as it runs; the file must not change while it is mapped: replace it with a new one)
    /// and its tables are used where they are mapped. Its blocks are used like those of LoadImageCache, once
    /// ActivateCachedRange covers their guest code. fd may be closed afterwards. Returns the blocks loaded, 0 when the
    /// file does not fit (other key, build, configuration or prelude layout, damaged, or its place, pool slice or guest
    /// code taken by another region). The file's tables are trusted as far as its header allows: only load files of a
    /// trusted origin.
    static std::size_t LoadImageRegion(SharedCode& shared, int fd, std::uint64_t offset, const std::uint8_t key[16], std::uint64_t build_id);
    /// How many of these blocks (descriptors, in the order of their guest code) the region file open as fd has: whether it is
    /// worth to load it. 0 as well when its header does not fit.
    static std::size_t CountInImageRegion(int fd, std::uint64_t offset, const std::uint8_t key[16], std::uint64_t build_id,
                                          const std::vector<std::uint64_t>& descriptors);
    /// Persistable blocks translated since the shared cache was created, loaded or reset.
    static std::uint64_t ImageCacheGrowth(SharedCode& shared);
    /// Of the blocks SaveImageCache would save for these ranges, those translated since the cache was last loaded or saved
    /// (or created). Code outside of every range, as that of a trampoline, is translated by each process again.
    static std::uint64_t ImageCacheGrowth(SharedCode& shared, const std::vector<std::pair<std::uint64_t, std::uint64_t>>& ranges);
    /// x86Sim: the host CPU features emitted code may use (Backend::X64::HostFeature bits). Code saved under one
    /// set is not safe to load under another: a persistent cache's key holds them.
    static std::uint64_t HostFeatures();
    /// Load a previously saved cache. Returns blocks restored, or 0 on mismatch/failure.
    static std::size_t LoadPersistentCache(SharedCode& shared, const std::string& path,
                                           const std::uint8_t cache_uuid[16], std::uint64_t build_id,
                                           std::uint64_t cache_lo, std::uint64_t cache_hi, bool shared_image = false);
    /// x86Sim: place the next code cache at this address if free (shared AOT image: same layout in every process).
    static void SetCodeCacheAddress(std::uint64_t address);
    /// x86Sim: the next code cache also reserves an overflow region of up to `bytes` ending at `end`, where new code
    /// goes once the cache is full (shared translations never free code). It must be within rel32 reach of the cache's
    /// first MBs (prelude, constant pool); a smaller region is taken when the range is partly in use, none if no 64 MB fit.
    static void SetCodeCacheOverflow(std::uint64_t end, std::size_t bytes);
    /// x86Sim: bytes of the overflow region in use (0: still in the main code cache) and its size
    static std::uint64_t OverflowUsed(SharedCode& shared);
    static std::uint64_t OverflowSize(SharedCode& shared);
    /// x86Sim: one-line notices (e.g. the switch to the overflow region) go here instead of stderr
    static void SetNoticeHook(void (*hook)(const char* line));
    /// x86Sim RAM 13: page of host-call stubs (RWX, 16 bytes per stub) every CallFunction goes through.
    static void SetHostCallStubs(void* base, std::size_t bytes);
    /// x86Sim: FastDispatch table entries (power of two, 4K-1M) for emitters created after this call.
    static void SetFastDispatchEntries(std::size_t n);
    /// x86Sim: AOT. Location descriptors of the blocks in a saved cache (empty on mismatch or failure).
    /// build_id 0 accepts any build (the hot set outlives codegen changes; only the image UUID must match).
    static std::vector<std::uint64_t> ReadPersistentDescriptors(const std::string& path,
                                                                const std::uint8_t cache_uuid[16],
                                                                std::uint64_t build_id);
    /// x86Sim: AOT. Translate the block at a location descriptor without running it.
    void Pretranslate(std::uint64_t location_descriptor);

    /// x86Sim Speed 18 (chunked AOT image). Translate a block and append its direct successors (link targets, call
    /// return addresses); false if it was already translated.
    bool PretranslateCollect(std::uint64_t location_descriptor, std::vector<std::uint64_t>& successors);
    /// Drop every registered block and emit from this offset (from the code begin) on.
    static void BeginChunk(SharedCode& shared, std::uint64_t code_off);
    /// Current emit offset from the code begin; total slab capacity.
    static std::uint64_t ChunkCodeEnd(SharedCode& shared);
    static std::uint64_t CodeCapacity(SharedCode& shared);
    /// Release the pages of [from_off, to_off) (a saved chunk).
    static void DiscardCode(SharedCode& shared, std::uint64_t from_off, std::uint64_t to_off);
    /// Save the blocks emitted from code_off on as a chunk file. Returns bytes written.
    static std::size_t SaveChunk(SharedCode& shared, const std::string& path, const std::uint8_t cache_uuid[16],
                                 std::uint64_t build_id, std::uint64_t cache_lo, std::uint64_t cache_hi, std::uint64_t code_off);
    /// Restore a merged constant pool; new constants go from byte offset region_off on.
    static void SetConstantPoolRegion(SharedCode& shared, const std::vector<std::uint8_t>& pool, std::size_t region_off);
    static std::size_t ConstantPoolUsed(SharedCode& shared);
    static std::vector<std::uint8_t> ReadPersistentPool(const std::string& path);
    ~Jit();

    /**
     * Runs the emulated CPU.
     * Cannot be recursively called.
     */
    HaltReason Run();

    /**
     * Step the emulated CPU for one instruction.
     * Cannot be recursively called.
     */
    HaltReason Step();

    /**
     * Clears the code cache of all compiled code.
     * Can be called at any time. Halts execution if called within a callback.
     */
    void ClearCache();

    /**
     * Invalidate the code cache at a range of addresses.
     * @param start_address The starting address of the range to invalidate.
     * @param length The length (in bytes) of the range to invalidate.
     */
    void InvalidateCacheRange(std::uint64_t start_address, std::size_t length);

    /**
     * Reset CPU state to state at startup. Does not clear code cache.
     * Cannot be called from a callback.
     */
    void Reset();

    /**
     * Stops execution in Jit::Run.
     */
    void HaltExecution(HaltReason hr = HaltReason::UserDefined1);

    /**
     * Clears a halt reason from flags.
     * Warning: Only use this if you're sure this won't introduce races.
     */
    void ClearHalt(HaltReason hr = HaltReason::UserDefined1);

    /// Read Stack Pointer
    std::uint64_t GetSP() const;
    /// Modify Stack Pointer
    void SetSP(std::uint64_t value);

    /// Read Program Counter
    std::uint64_t GetPC() const;
    /// Modify Program Counter
    void SetPC(std::uint64_t value);

    /// Read general-purpose register.
    /// x86Sim Perf 1e: where the guest registers live (fixed for the Jit's lifetime): the native-call boundary reads
    /// and writes them directly instead of one out-of-line accessor call per register (~28 per native call).
    struct StatePointers {
        std::uint64_t* reg;  // x0..x30
        std::uint64_t* sp;
        std::uint64_t* pc;
        std::uint64_t* vec;  // 32 x 128-bit, two u64 each
    };
    StatePointers GetStatePointers();

    std::uint64_t GetRegister(std::size_t index) const;
    /// Modify general-purpose register.
    void SetRegister(size_t index, std::uint64_t value);

    /// Read all general-purpose registers.
    std::array<std::uint64_t, 31> GetRegisters() const;
    /// Modify all general-purpose registers.
    void SetRegisters(const std::array<std::uint64_t, 31>& value);

    /// Read floating point and SIMD register.
    Vector GetVector(std::size_t index) const;
    /// Modify floating point and SIMD register.
    void SetVector(std::size_t index, Vector value);

    /// Read all floating point and SIMD registers.
    std::array<Vector, 32> GetVectors() const;
    /// Modify all floating point and SIMD registers.
    void SetVectors(const std::array<Vector, 32>& value);

    /// View FPCR.
    std::uint32_t GetFpcr() const;
    /// Modify FPCR.
    void SetFpcr(std::uint32_t value);

    /// View FPSR.
    std::uint32_t GetFpsr() const;
    /// Modify FPSR.
    void SetFpsr(std::uint32_t value);

    /// View PSTATE
    std::uint32_t GetPstate() const;
    /// Modify PSTATE
    void SetPstate(std::uint32_t value);

    /// x86Sim: guest signals for faults in translated code (libarm64jit signals.cpp). The guest PC of the block whose
    /// code contains host address `rip` (nullopt: not in a block, e.g. a prelude helper). Takes the shared lock.
    std::optional<std::uint64_t> GuestBlockAtHostAddress(std::uint64_t rip);
    /// Pinned guest registers (UserConfig::pinned_regs) live in host r12/r13/r14/rbp inside translated code:
    /// host = {r12, r13, r14, rbp} of an interrupted block, into the JIT state / from it.
    void LoadPinnedFromHost(const std::uint64_t host[4]);
    void StorePinnedToHost(std::uint64_t host[4]) const;
    /// Where interrupted translated code (at a block's own stack depth) jumps to leave Run() at once (the pinned
    /// registers and MXCSR are written back on the way).
    const void* ForceReturnAddress() const;
    /// Whether this thread is in the interpreter of cold code (UserConfig::interpret_threshold), in its innermost Run:
    /// a fault in a memory callback there is the guest access at GetPC() (the state before that instruction).
    bool InInterpreter() const;
    /// From a signal handler on this thread, after a guest signal handler changed the state (SetRegisters, SetPC...):
    /// abandon the interpreted instruction and continue from the new state. The caller restores the signal mask first.
    [[noreturn]] void LeaveInterpreter();

    /// Clears exclusive state for this core.
    void ClearExclusiveState();

    /**
     * Returns true if Jit::Run was called but hasn't returned yet.
     * i.e.: We're in a callback.
     */
    bool IsExecuting() const;

    /// Debugging: Dump a disassembly all of compiled code to the console.
    void DumpDisassembly() const;

    /*
     * Disassemble the instructions following the current pc and return
     * the resulting instructions as a vector of their string representations.
     */
    std::vector<std::string> Disassemble() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace A64
}  // namespace Dynarmic
