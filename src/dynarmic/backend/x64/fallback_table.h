/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <iterator>
#include <tuple>
#include <utility>

namespace Dynarmic::Backend::X64 {

/// The fastmem fallback thunks by (ordered, bit size, address register, value register). Every process fills it with
/// about 2,000 entries when it starts, so an entry is found by its index and not by a search.
/// Iterates over the entries that are set, in the order of their keys.
class FallbackTable {
public:
    using Key = std::tuple<bool, size_t, int, int>;
    using Function = void (*)();

    class Iterator {
    public:
        using iterator_category = std::input_iterator_tag;
        using value_type = std::pair<Key, Function>;
        using difference_type = std::ptrdiff_t;
        using pointer = const value_type*;
        using reference = const value_type&;

        Iterator(const FallbackTable& table, size_t index)
                : table{&table}, index{index} { Settle(); }

        reference operator*() const { return value; }
        pointer operator->() const { return &value; }
        Iterator& operator++() {
            index++;
            Settle();
            return *this;
        }
        bool operator==(const Iterator& o) const { return index == o.index; }
        bool operator!=(const Iterator& o) const { return index != o.index; }

    private:
        void Settle() {
            while (index < kEntries && !table->entries[index]) {
                index++;
            }
            if (index < kEntries) {
                value = {KeyOf(index), table->entries[index]};
            }
        }

        const FallbackTable* table;
        size_t index;
        value_type value{};
    };

    /// The key has to be valid: a size of 8 to 128 bits, registers below 16.
    Function& operator[](const Key& key) {
        return entries[IndexOf(key)];
    }

    Iterator begin() const { return {*this, 0}; }
    Iterator end() const { return {*this, kEntries}; }

    /// Any key; end() if there is no such thunk.
    Iterator find(const Key& key) const {
        const auto [ordered, bitsize, vaddr, value] = key;
        if (bitsize < 8 || bitsize > 128 || !std::has_single_bit(bitsize) || vaddr < 0 || vaddr > 15 || value < 0 || value > 15 || !entries[IndexOf(key)]) {
            return end();
        }
        return {*this, IndexOf(key)};
    }

    size_t size() const {
        size_t n = 0;
        for (const auto entry : entries) {
            n += entry != nullptr;
        }
        return n;
    }

private:
    static constexpr size_t kSizes = 5;  // 8, 16, 32, 64 and 128 bits
    static constexpr size_t kEntries = 2 * kSizes * 16 * 16;

    static size_t IndexOf(const Key& key) {
        const auto [ordered, bitsize, vaddr, value] = key;
        const size_t size = static_cast<size_t>(std::countr_zero(bitsize)) - 3;
        return ((ordered ? kSizes : 0) + size) << 8 | static_cast<size_t>(vaddr) << 4 | static_cast<size_t>(value);
    }

    static Key KeyOf(size_t index) {
        const size_t size = index >> 8;
        return {size >= kSizes, size_t{8} << size % kSizes, static_cast<int>(index >> 4 & 15), static_cast<int>(index & 15)};
    }

    std::array<Function, kEntries> entries{};
};

}  // namespace Dynarmic::Backend::X64
