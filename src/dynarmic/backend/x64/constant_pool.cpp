/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/x64/constant_pool.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include <mcl/assert.hpp>

#include "dynarmic/backend/x64/block_of_code.h"

namespace Dynarmic::Backend::X64 {

ConstantPool::ConstantPool(BlockOfCode& code, size_t size)
        : code(code), insertion_point(0) {
    code.EnsureMemoryCommitted(align_size + size);
    code.int3();
    code.align(align_size);
    pool = std::span<ConstantT>(
        // x86sim: the pool is carved from the freshly mapped code space in BlockOfCode's constructor, so it is already
        // zero; a memset touched all 2 MB in every process (only the used part, tens of KB, is ever written).
        reinterpret_cast<ConstantT*>(code.AllocateFromCodeSpace(size, false)), size / align_size);
    slice_base = limit = pool.size();
}

void ConstantPool::MarkPrelude() {
    prelude_point = insertion_point;
}

void ConstantPool::SetSliceBase(size_t bytes) {
    ASSERT(!in_slice && bytes % align_size == 0 && bytes <= pool.size_bytes());
    slice_base = limit = std::max(bytes / align_size, insertion_point);
}

void ConstantPool::BeginSlice(size_t offset_bytes, size_t size_bytes) {
    ASSERT(!in_slice && offset_bytes % align_size == 0 && size_bytes % align_size == 0);
    ASSERT(offset_bytes / align_size >= slice_base && (offset_bytes + size_bytes) / align_size <= pool.size());
    saved_info = std::move(constant_info);
    saved_point = insertion_point;
    constant_info.clear();
    for (size_t i = 0; i < prelude_point; i++) {
        constant_info.insert({pool[i], &pool[i]});
    }
    insertion_point = slice_start = offset_bytes / align_size;
    limit = (offset_bytes + size_bytes) / align_size;
    in_slice = true;
}

bool ConstantPool::ContinueSlice(const u8* data, size_t size_bytes) {
    ASSERT(in_slice && insertion_point == slice_start && size_bytes % align_size == 0);
    if (size_bytes / align_size > limit - slice_start) {
        return false;
    }
    std::memcpy(&pool[slice_start], data, size_bytes);
    for (insertion_point += size_bytes / align_size; auto& constant : pool.subspan(slice_start, size_bytes / align_size)) {
        constant_info.insert({constant, &constant});
    }
    return true;
}

void ConstantPool::EndSlice() {
    if (!in_slice) {
        return;
    }
    constant_info = std::move(saved_info);
    saved_info.clear();
    insertion_point = saved_point;
    limit = slice_base;
    in_slice = false;
}

void ConstantPool::RestoreSlice(size_t offset_bytes, const u8* data, size_t size_bytes) {
    ASSERT(offset_bytes / align_size >= slice_base && offset_bytes + size_bytes <= pool.size_bytes());
    std::memcpy(reinterpret_cast<u8*>(pool.data()) + offset_bytes, data, size_bytes);
}

Xbyak::Address ConstantPool::GetConstant(const Xbyak::AddressFrame& frame, u64 lower, u64 upper) {
    const auto constant = ConstantT(lower, upper);
    auto iter = constant_info.find(constant);
    if (iter == constant_info.end()) {
        if (in_slice && insertion_point >= limit) {
            throw std::length_error("dynarmic: constant pool slice full");
        }
        ASSERT(insertion_point < limit);
        ConstantT& target_constant = pool[insertion_point];
        target_constant = constant;
        iter = constant_info.insert({constant, &target_constant}).first;
        ++insertion_point;
    }
    return frame[code.rip + iter->second];
}

void ConstantPool::Restore(const u8* data, size_t used_bytes) {
    ASSERT(used_bytes <= pool.size_bytes());
    ASSERT(used_bytes % align_size == 0);
    if (used_bytes == 0) {
        return;
    }
    std::memcpy(pool.data(), data, used_bytes);
    const size_t new_point = used_bytes / align_size;
    // Never move insertion_point backwards — GenRunCode may already own low slots.
    if (new_point > insertion_point) {
        insertion_point = new_point;
    }
    // Rebuild the lookup map from restored slots so later GetConstant reuses them.
    constant_info.clear();
    // x86Sim Speed 18: all-zero slots may be gaps of a merged pool (another builder's region): not reused.
    for (size_t i = 0; i < insertion_point; i++) {
        if (pool[i].first == 0 && pool[i].second == 0) continue;
        constant_info.insert({pool[i], &pool[i]});
    }
}

}  // namespace Dynarmic::Backend::X64
