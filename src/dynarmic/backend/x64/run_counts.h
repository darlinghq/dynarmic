/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */
#pragma once

#include <cstddef>
#include <vector>

#include <mcl/stdint.hpp>

namespace Dynarmic::Backend::X64 {

/// How often a thread has interpreted each block that is not translated yet. A process has one per thread, with tens of
/// thousands of blocks that run once or twice, so an entry is 8 bytes: 56 bits that stand for the block and the count.
/// Two blocks with the same 56 bits would share a count, which does no harm.
class RunCounts {
public:
    static constexpr u32 kMaxCount = 254;

    /// The block's count, or -1 when it has none.
    int Get(u64 block) const {
        const size_t i = Find(Tag(block));
        return i != kNone ? static_cast<int>(slots[i] & 0xFF) - 1 : -1;
    }

    void Set(u64 block, u32 count) {
        const u64 tag = Tag(block);
        const u64 value = tag | ((count < kMaxCount ? count : kMaxCount) + 1);
        if (const size_t i = Find(tag); i != kNone) {
            slots[i] = value;
            return;
        }
        if ((used + 1) * 4 > slots.size() * 3) {
            Grow();
        }
        Place(value);
        used++;
    }

    void Erase(u64 block) {
        size_t hole = Find(Tag(block));
        if (hole == kNone) {
            return;
        }
        // Entries after the hole that a search from their home would no longer reach move into it.
        const size_t mask = slots.size() - 1;
        for (size_t i = (hole + 1) & mask; slots[i] != 0; i = (i + 1) & mask) {
            if (((i - Home(slots[i])) & mask) >= ((i - hole) & mask)) {
                slots[hole] = slots[i];
                hole = i;
            }
        }
        slots[hole] = 0;
        used--;
    }

    /// Forgets everything and frees the memory.
    void Clear() {
        std::vector<u64>{}.swap(slots);
        used = 0;
        shift = 64;
    }

    size_t size() const { return used; }
    size_t MemoryBytes() const { return slots.capacity() * sizeof(u64); }

private:
    static constexpr size_t kNone = ~size_t{0};

    // The product is different for each block, and its upper bits depend on all of the block's bits.
    static u64 Tag(u64 block) { return (block * 0x9E37'79B9'7F4A'7C15) & ~u64{0xFF}; }
    size_t Home(u64 value) const { return static_cast<size_t>(value >> shift); }

    size_t Find(u64 tag) const {
        if (slots.empty()) {
            return kNone;
        }
        const size_t mask = slots.size() - 1;
        for (size_t i = Home(tag); slots[i] != 0; i = (i + 1) & mask) {
            if ((slots[i] & ~u64{0xFF}) == tag) {
                return i;
            }
        }
        return kNone;
    }

    void Place(u64 value) {
        const size_t mask = slots.size() - 1;
        size_t i = Home(value);
        while (slots[i] != 0) {
            i = (i + 1) & mask;
        }
        slots[i] = value;
    }

    void Grow() {
        std::vector<u64> old(slots.empty() ? 1024 : slots.size() * 2);
        old.swap(slots);
        shift = 64 - static_cast<u32>(__builtin_ctzll(slots.size()));
        for (const u64 value : old) {
            if (value != 0) {
                Place(value);
            }
        }
    }

    std::vector<u64> slots;  // a power of two of them, at most 3/4 in use; 0: free
    size_t used = 0;
    u32 shift = 64;  // the number of upper bits of an entry that are its place
};

}  // namespace Dynarmic::Backend::X64
