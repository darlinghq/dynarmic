/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <bit>
#include <cstddef>
#include <span>
#include <utility>

#include <mcl/stdint.hpp>
#include <tsl/robin_map.h>
#include <xbyak/xbyak.h>

namespace Dynarmic::Backend::X64 {

class BlockOfCode;

/// ConstantPool allocates a block of memory from BlockOfCode.
/// It places constants into this block of memory, returning the address
/// of the memory location where the constant is placed. If the constant
/// already exists, its memory location is reused.
class ConstantPool final {
public:
    ConstantPool(BlockOfCode& code, size_t size);

    Xbyak::Address GetConstant(const Xbyak::AddressFrame& frame, u64 lower, u64 upper = 0);

    /// x86Sim: persistent cache needs the pool bytes — JIT blocks RIP-reference them from the
    /// prelude, and a warm process only fills slots used by GenRunCode (Emit slots stay zero).
    const u8* Data() const { return reinterpret_cast<const u8*>(pool.data()); }
    size_t TotalBytes() const { return pool.size_bytes(); }
    size_t UsedBytes() const { return insertion_point * align_size; }
    /// Overwrite pool[0..used) and bump insertion_point so later GetConstant won't clobber.
    void Restore(const u8* data, size_t used_bytes);
    /// x86Sim Speed 18: put the next new constant at this byte offset (never backwards).
    void SetInsertionOffset(size_t bytes) { if (bytes / align_size > insertion_point) insertion_point = bytes / align_size; }

    /// The constants the prelude put in the pool: the same in every process of a build.
    void MarkPrelude();
    /// Slices (image regions, Jit::BeginImageRegion): constants of code that is saved and loaded on its own go to a
    /// byte range of the pool of their own, so loading the code brings exactly its constants. Code emitted for the
    /// slice reuses only the prelude's constants and the slice's; other code never reuses a slice's constants. The
    /// code emitted outside slices uses the pool below `bytes` (SetSliceBase), slices the part above.
    void SetSliceBase(size_t bytes);
    size_t SliceBase() const { return slice_base * align_size; }
    void BeginSlice(size_t offset_bytes, size_t size_bytes);
    /// Bytes of the current slice in use.
    size_t SliceUsed() const { return (insertion_point - slice_start) * align_size; }
    void EndSlice();
    /// The current slice, still empty, starts with the constants of an earlier one at the same place. False when it is too
    /// small for them.
    bool ContinueSlice(const u8* data, size_t size_bytes);
    bool InSlice() const { return in_slice; }
    /// Copies a slice saved with its code back into the pool (the lookup of other code is not changed).
    void RestoreSlice(size_t offset_bytes, const u8* data, size_t size_bytes);

private:
    static constexpr size_t align_size = 16;  // bytes

    using ConstantT = std::pair<u64, u64>;
    static_assert(sizeof(ConstantT) == align_size);

    struct ConstantHash {
        std::size_t operator()(const ConstantT& constant) const noexcept {
            return constant.first ^ std::rotl<u64>(constant.second, 1);
        }
    };

    tsl::robin_map<ConstantT, void*, ConstantHash> constant_info;

    BlockOfCode& code;
    std::span<ConstantT> pool;
    std::size_t insertion_point;
    std::size_t prelude_point = 0;
    std::size_t slice_base;    // entries below it: code outside slices
    std::size_t limit;         // the current insertion point's end
    bool in_slice = false;
    std::size_t slice_start = 0;
    std::size_t saved_point = 0;
    tsl::robin_map<ConstantT, void*, ConstantHash> saved_info;
};

}  // namespace Dynarmic::Backend::X64
