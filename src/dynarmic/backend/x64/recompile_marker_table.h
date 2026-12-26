/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <optional>
#include <vector>

#include <mcl/stdint.hpp>

#include "dynarmic/common/vma_name.h"

namespace Dynarmic::Backend::X64 {

/// Which guest access each fastmem site is: host instruction -> (block, IR instruction), looked up when the site faults
/// and its block has to be translated again without it. Nearly every guest load and store has one and nearly none is ever
/// looked up, so they are kept small: 4 bytes a site, and 16 bytes for each run of sites of one block.
///
/// Add collects the sites of the block being emitted, in any order; Commit puts them into the table. Code is emitted at
/// ascending addresses, so both only append. Runs that come out of order wait in a tail, which is merged into the sorted
/// runs once it is long, not for each of them.
///
/// Not thread-safe: callers hold the emitter lock. Find changes nothing and allocates nothing, so it can run in the
/// handler of a fault in emitted code, which never interrupts a change to the table by the same thread.
class RecompileMarkerTable {
public:
    struct Marker {
        u64 block;
        u32 inst;
    };

    void Add(u64 site, Marker marker) {
        pending.push_back({site, marker});
    }

    void Commit() {
        const auto by_site = [](const Pending& a, const Pending& b) { return a.site < b.site; };
        if (!std::is_sorted(pending.begin(), pending.end(), by_site)) {
            std::sort(pending.begin(), pending.end(), by_site);
        }
        for (const Pending& p : pending) {
            Append(p.site, p.marker);
        }
        pending.clear();
    }

    /// Adds one site at once. Fast and compact when the sites come sorted.
    void Append(u64 site, Marker marker) {
        if (runs.empty() && overflow.empty()) {
            base = site > 0x80000000u ? site - 0x80000000u : 0;  // +-2 GB around the code cache
        }
        const u64 off = site - base;
        if (site < base || off > 0xFFFFFFFFu || marker.inst > 0xFFFFu) {
            overflow.insert_or_assign(site, marker);
            return;
        }
        const u32 site_off = static_cast<u32>(off);
        const u16 inst = static_cast<u16>(marker.inst);
        if (!runs.empty() && marker.block == last_run.block && site_off > last_site && site_off - last_run.site <= 0xFFFFu) {
            sites.push_back({static_cast<u16>(site_off - last_run.site), inst});
            last_site = site_off;
            return;
        }
        last_run = Run{marker.block, site_off, static_cast<u32>(sites.size())};
        last_site = site_off;
        sites.push_back({0, inst});
        const bool in_order = sorted == runs.size() && (runs.empty() || runs.back().site < site_off);
        runs.push_back(last_run);
        if (in_order) {
            sorted++;
        } else if (runs.size() - sorted > kMaxTail) {
            const auto tail = runs.begin() + static_cast<std::ptrdiff_t>(sorted);
            std::sort(tail, runs.end(), BySite);
            std::inplace_merge(runs.begin(), tail, runs.end(), BySite);
            sorted = runs.size();
        }
    }

    std::optional<Marker> Find(u64 site) const {
        if (const auto it = overflow.find(site); it != overflow.end()) {
            return it->second;
        }
        if (site < base || site - base > 0xFFFFFFFFu) {
            return std::nullopt;
        }
        const u32 off = static_cast<u32>(site - base);
        const auto tail = runs.begin() + static_cast<std::ptrdiff_t>(sorted);
        const auto after = std::upper_bound(runs.begin(), tail, off, [](u32 o, const Run& r) { return o < r.site; });
        if (after != runs.begin()) {
            if (const auto found = FindInRun(*(after - 1), off)) {
                return found;
            }
        }
        for (auto it = tail; it != runs.end(); ++it) {
            if (const auto found = FindInRun(*it, off)) {
                return found;
            }
        }
        return std::nullopt;
    }

    /// f(site, marker) for every site, in no particular order.
    template<typename F>
    void ForEach(F&& f) const {
        for (const Run& run : runs) {
            for (size_t i = run.first; i == run.first || (i < sites.size() && sites[i].off != 0); i++) {
                f(base + run.site + sites[i].off, Marker{run.block, sites[i].inst});
            }
        }
        for (const auto& [site, marker] : overflow) {
            f(site, marker);
        }
    }

    /// Forgets everything and frees the memory.
    void Clear() {
        *this = RecompileMarkerTable{};
    }

    size_t size() const { return sites.size() + overflow.size(); }

    size_t MemoryBytes() const {
        return runs.capacity() * sizeof(Run) + sites.capacity() * sizeof(Site) + pending.capacity() * sizeof(Pending);
    }

    static constexpr size_t kMaxTail = 1024;

private:
    struct Pending {
        u64 site;
        Marker marker;
    };
    // Sites of one block, at most 64 KB apart. A run's first site has the offset 0 and no other site has, so the next run's
    // first site, or the end of the array, ends it.
    struct Run {
        u64 block;
        u32 site;   // the first one, from base
        u32 first;  // its index in sites
    };
    struct Site {
        u16 off;  // from the run's first site
        u16 inst;
    };
    static_assert(sizeof(Run) == 16 && sizeof(Site) == 4);

    static bool BySite(const Run& a, const Run& b) { return a.site < b.site; }

    std::optional<Marker> FindInRun(const Run& run, u32 off) const {
        if (off < run.site || off - run.site > 0xFFFFu) {
            return std::nullopt;
        }
        const u16 rel = static_cast<u16>(off - run.site);
        if (rel == 0) {
            return Marker{run.block, sites[run.first].inst};
        }
        for (size_t i = run.first + size_t{1}; i < sites.size() && sites[i].off != 0 && sites[i].off <= rel; i++) {
            if (sites[i].off == rel) {
                return Marker{run.block, sites[i].inst};
            }
        }
        return std::nullopt;
    }

    u64 base = 0;
    size_t sorted = 0;  // runs[0, sorted) are sorted by site
    std::vector<Run, MetaAlloc<Run, kMetaMarkers>> runs;
    std::vector<Site, MetaAlloc<Site, kMetaMarkers>> sites;
    Run last_run{};     // the run that Append may go on with; sorting moves it in runs
    u32 last_site = 0;
    std::vector<Pending> pending;
    std::map<u64, Marker> overflow;  // sites that do not fit those: hardly ever any
};

}  // namespace Dynarmic::Backend::X64
