/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

#include <map>
#include <random>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include "dynarmic/backend/x64/recompile_marker_table.h"

using namespace Dynarmic::Backend::X64;

namespace {

using Reference = std::map<u64, std::pair<u64, u32>>;

constexpr u64 kCode = 0x7F12'3456'0000;

void Check(const RecompileMarkerTable& table, const Reference& expected) {
    size_t wrong = 0;
    for (const auto& [site, marker] : expected) {
        const auto found = table.Find(site);
        wrong += !found || found->block != marker.first || found->inst != marker.second;
        wrong += !expected.count(site + 1) && table.Find(site + 1);
        wrong += !expected.count(site - 1) && table.Find(site - 1);
    }
    REQUIRE(wrong == 0);
    REQUIRE(table.size() == expected.size());

    Reference all;
    table.ForEach([&](u64 site, RecompileMarkerTable::Marker m) { all.emplace(site, std::make_pair(m.block, m.inst)); });
    REQUIRE(all == expected);
}

// A block of n sites from `site` on; returns the address after it. Like the emitter, reports some of them late.
u64 AddBlock(RecompileMarkerTable& table, Reference& expected, std::mt19937& rng, u64 site, u64 block, u32 n) {
    std::vector<std::pair<u64, u32>> late;
    for (u32 i = 0; i < n; i++) {
        const u32 inst = i * 3 + 1;
        expected.emplace(site, std::make_pair(block, inst));
        if (rng() % 4 == 0) {
            late.emplace_back(site, inst);
        } else {
            table.Add(site, {block, inst});
        }
        site += 3 + rng() % 40;
    }
    for (const auto& [s, inst] : late) {
        table.Add(s, {block, inst});
    }
    table.Commit();
    return site + 16;
}

}  // namespace

TEST_CASE("RecompileMarkerTable: empty", "[x64][marker-table]") {
    RecompileMarkerTable table;
    REQUIRE(!table.Find(0));
    REQUIRE(!table.Find(kCode));
    table.Commit();
    REQUIRE(table.size() == 0);
    REQUIRE(!table.Find(kCode));
}

TEST_CASE("RecompileMarkerTable: blocks at ascending addresses", "[x64][marker-table]") {
    RecompileMarkerTable table;
    Reference expected;
    std::mt19937 rng{1};
    u64 site = kCode;
    for (u64 block = 1; block <= 20000; block++) {
        site = AddBlock(table, expected, rng, site, block << 2, rng() % 12);
    }
    Check(table, expected);
    // the point of it: a map of 24-byte entries takes 32 to 64 bytes a site
    REQUIRE(table.MemoryBytes() < expected.size() * 16);
}

TEST_CASE("RecompileMarkerTable: blocks in several places", "[x64][marker-table]") {
    // Code goes on elsewhere (another region of the cache), below and above, and comes back.
    RecompileMarkerTable table;
    Reference expected;
    std::mt19937 rng{2};
    u64 at[] = {kCode + 0x4000'0000, kCode, kCode + 0x1000'0000};
    size_t where = 0;
    for (u64 block = 1; block <= 3 * RecompileMarkerTable::kMaxTail; block++) {
        if (rng() % 50 == 0) {
            where = rng() % 3;
        }
        at[where] = AddBlock(table, expected, rng, at[where], block << 2, 1 + rng() % 8);
        if (block % 700 == 0) {
            Check(table, expected);  // with a tail of any length
        }
    }
    Check(table, expected);
}

TEST_CASE("RecompileMarkerTable: every block below the one before", "[x64][marker-table]") {
    RecompileMarkerTable table;
    Reference expected;
    std::mt19937 rng{3};
    for (u64 block = 1; block <= 2 * RecompileMarkerTable::kMaxTail + 10; block++) {
        AddBlock(table, expected, rng, kCode - block * 0x1000, block << 2, 1 + rng() % 8);
    }
    Check(table, expected);
}

TEST_CASE("RecompileMarkerTable: what does not fit the compact entries", "[x64][marker-table]") {
    RecompileMarkerTable table;
    Reference expected;
    const auto add = [&](u64 site, u64 block, u32 inst) {
        table.Add(site, {block, inst});
        expected.emplace(site, std::make_pair(block, inst));
    };
    // sites of one block more than 64 KB apart, and exactly 64 KB
    add(kCode, 4, 1);
    add(kCode + 0xFFFF, 4, 2);
    add(kCode + 0x10000, 4, 3);
    add(kCode + 0x50000, 4, 4);
    // instruction numbers of more than 16 bits, between others of the same block
    add(kCode + 0x50010, 4, 0xFFFF);
    add(kCode + 0x50020, 4, 0x10000);
    add(kCode + 0x50030, 4, 7);
    table.Commit();
    // out of reach of the first site
    add(kCode + 0x2'0000'0000, 8, 1);
    add(kCode - 0x2'0000'0000, 12, 2);
    // low addresses
    add(0x100, 16, 5);
    table.Commit();
    Check(table, expected);
}

TEST_CASE("RecompileMarkerTable: sites of two blocks in one commit", "[x64][marker-table]") {
    RecompileMarkerTable table;
    Reference expected;
    for (u32 i = 0; i < 64; i++) {
        const u64 block = i / 5 % 2 ? 4 : 8;
        table.Add(kCode + i * 7, {block, i});
        expected.emplace(kCode + i * 7, std::make_pair(block, i));
    }
    table.Commit();
    Check(table, expected);
}

TEST_CASE("RecompileMarkerTable: used again after Clear", "[x64][marker-table]") {
    RecompileMarkerTable table;
    std::mt19937 rng{4};
    {
        Reference expected;
        u64 site = kCode;
        for (u64 block = 1; block <= 3000; block++) {
            site = AddBlock(table, expected, rng, site, block << 2, 5);
        }
        Check(table, expected);
    }
    table.Clear();
    REQUIRE(table.size() == 0);
    REQUIRE(table.MemoryBytes() < 4096);
    REQUIRE(!table.Find(kCode));

    // the same addresses with other blocks, far from the first base too
    for (const u64 start : {kCode, u64{0x10000}}) {
        table.Clear();
        Reference expected;
        u64 site = start;
        for (u64 block = 1; block <= 100; block++) {
            site = AddBlock(table, expected, rng, site, block << 3, 3);
        }
        Check(table, expected);
    }
}
