/* Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

// Image cache: translations of guest code that comes from files, written by one process and loaded by later ones.
//
// A file holds a copy of the translation cache's code from its first byte, with every block that is not saved filled
// with int3, so a loaded file goes back to the same offsets and every rel32 inside the code and into the prelude stays
// valid. What depends on this process's addresses is listed in the file and fixed up on load: 64-bit immediates
// (reloc_entries), fastmem fault sites with their fallbacks, and block link sites (saved unlinked, linked again when the
// blocks are activated). Loaded blocks are not reachable until the embedder activates their guest range, so code at an
// address is only used once the embedder has checked that the same file is mapped there again.
//
// Code that keeps its offsets keeps the holes between it too, in every later file, and code between holes takes more
// pages than it needs in every process that loads it. So what is not saved (generated code, a shared cache that has no
// translations of its own yet) goes to another part of the cache, if the embedder says what will be saved (ExpectToSave).

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <mcl/scope_exit.hpp>

#include "dynarmic/backend/x64/a64_emit_x64.h"
#include "dynarmic/backend/x64/block_of_code.h"

namespace Dynarmic::Backend::X64 {

namespace {

constexpr char kMagic[8] = {'A', '6', '4', 'I', 'M', 'G', '0', '7'};

struct Header {
    char magic[8];
    u8 key[16];
    u64 build_id;
    u64 host_features;
    u64 prelude_size;
    u64 layout_hash;
    u64 code_size;
    u64 const_pool_used;
    u64 old_bases[static_cast<size_t>(A64EmitX64::RelocKind::Count)];
    u64 n_blocks, n_relocs, n_fastmem, n_links, n_markers, n_restarts, n_extents;
    u64 payload_hash;  // of everything after the header
    u64 header_hash;   // of the header up to this field
};

struct FileBlock {
    u64 desc;
    u32 off, size, guest_bytes, writes_flags_first;  // see EmitX64::BlockDescriptor
};
static_assert(sizeof(FileBlock) == 24);
u64 RegionPC(const A64EmitX64::RegionBlock& b) {
    return A64::LocationDescriptor{IR::LocationDescriptor{b.desc}}.PC();
}
u64 FilePC(const FileBlock& b) {
    return A64::LocationDescriptor{IR::LocationDescriptor{b.desc}}.PC();
}

// Code the file holds, sorted by offset. The code cache also has the code of blocks that are not saved, often more than
// that of the others: those parts are left out of the file and stay untouched when it is loaded.
struct FileExtent {
    u32 off, size;
};
static_assert(sizeof(FileExtent) == 8);

struct FileReloc {
    u32 off;
    u8 kind, pad[3];
};
static_assert(sizeof(FileReloc) == 8);

// A fastmem fault site. kind 0-2: the fault calls the read, write or exclusive write fallback for (ordered, bitsize,
// vaddr_idx, value_idx) and resumes at resume_off; kind 3: an inline atomic that restarts, whose fault calls the
// block's own stub at resume_off.
enum : u8 { kFallbackRead = 0, kFallbackWrite = 1, kFallbackExclusiveWrite = 2, kRestartStub = 3 };
struct FileFastmem {
    u32 fault_off, resume_off;
    u8 kind, ordered;
    u16 bitsize;
    u8 vaddr_idx, value_idx, pad[2];
};
static_assert(sizeof(FileFastmem) == 16);

// The 4-byte displacement of a jump or call to the block for target. stub: where it goes unlinked, from the site.
struct FileLink {
    u64 target;
    u32 site_off;
    s32 stub;
};
static_assert(sizeof(FileLink) == 16);

// fastmem_recompile_markers entry: a fault at site_off retranslates block_desc without fastmem for instruction inst.
struct FileMarker {
    u32 site_off, inst;
    u64 block_desc;
};
static_assert(sizeof(FileMarker) == 16);

// atomic_restart_sites entry
struct FileRestart {
    u32 site_off, pad;
    u64 block_desc, instruction_desc;
};
static_assert(sizeof(FileRestart) == 24);

// Detects truncated and damaged files (not tampering: the files have the trust of the directory they are in).
u64 Hash(const u8* p, size_t n, u64 h = 0x6a09e667f3bcc908ull) {
    const auto mix = [&h](u64 w) {
        h = (h ^ w) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 31;
    };
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        u64 w;
        std::memcpy(&w, p + i, 8);
        mix(w);
    }
    u64 tail = 0;
    std::memcpy(&tail, p + i, n - i);
    mix(tail ^ (static_cast<u64>(n) << 56));
    return h;
}

void MixInto(u64& h, u64 v) {
    h = (h ^ v) * 0x100000001b3ull;
    h ^= h >> 29;
}

// Sends a link in a copy of the code to its stub.
template<typename L>
void UnlinkIn(u8* slab, const L& l) {
    const s32 to_stub = l.stub - 4;
    std::memcpy(slab + l.site_off, &to_stub, 4);
}

template<typename T>
bool Take(const u8*& p, const u8* end, std::vector<T>& out, u64 n) {
    if (n > static_cast<u64>(end - p) / sizeof(T)) {
        return false;
    }
    out.resize(static_cast<size_t>(n));
    std::memcpy(out.data(), p, static_cast<size_t>(n) * sizeof(T));
    p += n * sizeof(T);
    return true;
}

}  // namespace

// Offsets from the start of the code of every prelude routine that translated code calls or jumps to with a rel32.
// The prelude's size and layout can differ between processes (near and far calls to host functions); a file is only
// loaded where these offsets are the same.
u64 A64EmitX64::PreludeLayoutHash() const {
    const u64 begin = reinterpret_cast<u64>(code.GetCodeBegin());
    u64 h = 0xcbf29ce484222325ull;
    const auto add = [&](const void* p) { MixInto(h, reinterpret_cast<u64>(p) - begin); };
    for (const auto* map : {&read_fallbacks, &write_fallbacks, &exclusive_write_fallbacks}) {
        MixInto(h, map->size());
        for (const auto& [key, fn] : *map) {
            add(reinterpret_cast<const void*>(fn));
        }
    }
    add(reinterpret_cast<const void*>(memory_read_128));
    add(reinterpret_cast<const void*>(memory_write_128));
    add(reinterpret_cast<const void*>(memory_exclusive_write_128));
    add(terminal_handler_pop_rsb_hint);
    add(terminal_handler_fast_dispatch_hint);
    add(terminal_handler_store_pc_dispatch);
    add(terminal_handler_call_stack_miss);
    add(terminal_handler_br_check);
    add(terminal_handler_call_check);
    for (const void* handler : terminal_handler_store_flags) {
        add(handler);
    }
    add(code.GetReturnFromRunCodeAddress());
    add(code.GetForceReturnFromRunCodeAddress());
    add(code.GetConstantPoolData());
    if (image_slots) {
        add(image_slots);
    }
    MixInto(h, code.GetConstantPoolTotalBytes());
    MixInto(h, fast_dispatch_table_size);
    MixInto(h, conf.fold_addresses_with_halt_check);  // not a layout, but another kind of code
    MixInto(h, conf.flags_look_ahead + 2 * conf.check_unread_flags);
    return h;
}

void A64EmitX64::ClearImageCache() {
    cached_index.store(nullptr, std::memory_order_release);
    cached_indexes.clear();
    cached_blocks.clear();
    cached_blocks.shrink_to_fit();
    cached_links.clear();
    cached_links.shrink_to_fit();
    cached_max_guest_bytes = 0;
    cached_armed = 0;
    image_cache_growth = 0;
    image_cache_end = 0;
}

// What a thread needs to find out without the lock whether a loaded block is there for some code
// (CachedBlockWaiting). The tables do not move once they are loaded; the list of them is published again when one is
// added, and an old one is kept until ClearCache, when no thread runs on this cache.
void A64EmitX64::PublishCachedIndex() {
    auto index = std::make_unique<CachedIndex>();
    index->regions.reserve(regions_by_guest.size());
    for (const auto& [guest_lo, i] : regions_by_guest) {
        const LoadedRegion& r = loaded_regions[i];
        index->regions.push_back({r.guest_lo, r.guest_hi, r.blocks, r.n_blocks, r.dropped.w, r.armed.get()});
    }
    index->blocks = cached_blocks.data();
    index->n_blocks = cached_blocks.size();
    cached_index.store(index.get(), std::memory_order_release);
    cached_indexes.push_back(std::move(index));
}

bool A64EmitX64::CachedBlockWaiting(IR::LocationDescriptor location) const {
    const CachedIndex* const index = cached_index.load(std::memory_order_acquire);
    if (!index) {
        return false;
    }
    const u64 pc = A64::LocationDescriptor{location}.PC();
    const auto r = std::upper_bound(index->regions.begin(), index->regions.end(), pc, [](u64 v, const CachedIndex::Region& x) { return v < x.guest_lo; });
    if (r != index->regions.begin() && pc < std::prev(r)->guest_hi) {
        const auto& region = *std::prev(r);
        const RegionBlock* const end = region.blocks + region.n_blocks;
        const RegionBlock* b = std::lower_bound(region.blocks, end, pc, [](const RegionBlock& x, u64 v) { return RegionPC(x) < v; });
        for (; b != end && RegionPC(*b) == pc; ++b) {
            if (b->desc == location.Value()) {
                const size_t i = static_cast<size_t>(b - region.blocks);
                if (!((__atomic_load_n(&region.dropped[i >> 6], __ATOMIC_RELAXED) >> (i & 63)) & 1) && region.armed->Cover(pc, pc + b->guest_bytes)) {
                    return true;
                }
            }
        }
    }
    const CachedBlock* const end = index->blocks + index->n_blocks;
    const CachedBlock* b = std::lower_bound(index->blocks, end, pc, [](const CachedBlock& x, u64 v) { return CachedPC(x) < v; });
    for (; b != end && CachedPC(*b) == pc; ++b) {
        if (b->desc == location.Value()) {
            return __atomic_load_n(&b->state, __ATOMIC_RELAXED) == CachedBlock::Armed;
        }
    }
    return false;
}

bool A64EmitX64::DiscardCachedRange(u64 lo, u64 hi) {
    return DropCachedBlocks(lo, hi, false, nullptr);
}

// Loaded blocks whose code overlaps [lo, hi) are not registered on lookup any more. The registered ones, which are in
// these tables and not in block_ranges, are added to registered (when given) for the caller to unregister. Returns whether
// blocks that are not registered may have run too (LoadedRegion::links).
bool A64EmitX64::DropCachedBlocks(u64 lo, u64 hi, bool armed_only, tsl::robin_set<IR::LocationDescriptor>* registered) {
    if (lo >= hi) {
        return false;
    }
    bool may_have_run = false;
    for (auto& r : loaded_regions) {
        if (hi <= r.guest_lo || lo >= r.guest_hi) {
            continue;
        }
        const bool unused = r.armed->Empty();
        if (unused && armed_only) {
            continue;
        }
        if (unused && lo <= r.guest_lo && hi >= r.guest_hi) {
            std::memset(r.dropped.w, 0xFF, r.dropped.size() * sizeof(u64));
            r.n_dropped = r.n_blocks;  // no block is left that could jump to another
            continue;
        }
        const u64 from = lo > r.max_guest_bytes ? lo - r.max_guest_bytes : 0;
        const RegionBlock* b = std::lower_bound(r.blocks, r.blocks + r.n_blocks, from, [](const RegionBlock& x, u64 pc) { return RegionPC(x) < pc; });
        for (; b != r.blocks + r.n_blocks && RegionPC(*b) < hi; ++b) {
            if (RegionPC(*b) + b->guest_bytes <= lo) {
                continue;
            }
            const size_t i = static_cast<size_t>(b - r.blocks);
            if (r.dropped.Bit(i)) {
                continue;
            }
            const bool armed = r.armed->Cover(RegionPC(*b), RegionPC(*b) + b->guest_bytes);
            if (!armed && armed_only) {
                continue;
            }
            if (block_descriptors.count(IR::LocationDescriptor{b->desc})) {
                if (!registered) {
                    continue;
                }
                registered->insert(IR::LocationDescriptor{b->desc});
            }
            DropRegionBlock(r, i);
            may_have_run |= armed;
        }
    }
    if (cached_blocks.empty()) {
        return may_have_run;
    }
    // A block [pc, pc + guest_bytes) overlaps [lo, hi) when pc < hi and pc + guest_bytes > lo.
    const u64 from = lo > cached_max_guest_bytes ? lo - cached_max_guest_bytes : 0;
    auto it = std::lower_bound(cached_blocks.begin(), cached_blocks.end(), from, [](const CachedBlock& b, u64 pc) { return CachedPC(b) < pc; });
    for (; it != cached_blocks.end() && CachedPC(*it) < hi; ++it) {
        if (CachedPC(*it) + it->guest_bytes <= lo) {
            continue;
        }
        if (it->state == CachedBlock::Armed) {
            __atomic_store_n(&it->state, CachedBlock::Dropped, __ATOMIC_RELAXED);
            cached_armed--;
        } else if (it->state == CachedBlock::Pending && !armed_only) {
            it->state = CachedBlock::Dropped;
        } else if (it->state == CachedBlock::Active && registered) {
            it->state = CachedBlock::Dropped;
            registered->insert(IR::LocationDescriptor{it->desc});
        }
    }
    return may_have_run;
}

static bool InRanges(const std::vector<std::pair<u64, u64>>& ranges, u64 pc) {
    const auto it = std::upper_bound(ranges.begin(), ranges.end(), pc, [](u64 v, const std::pair<u64, u64>& r) { return v < r.first; });
    return it != ranges.begin() && pc < std::prev(it)->second;
}

void A64EmitX64::ExpectToSave(u64 lo, u64 hi) {
    if (lo >= hi) {
        return;
    }
    std::unique_lock lock{shared_mutex};
    code.SplitMainRegion();
    auto& v = expected_ranges;
    // One range for it and those it overlaps or touches
    const auto first = std::lower_bound(v.begin(), v.end(), lo, [](const std::pair<u64, u64>& r, u64 a) { return r.second < a; });
    auto last = first;
    for (; last != v.end() && last->first <= hi; ++last) {
        lo = std::min(lo, last->first);
        hi = std::max(hi, last->second);
    }
    v.insert(v.erase(first, last), {lo, hi});
}

void A64EmitX64::SelectPartFor(u64 pc) {
    if (!expected_ranges.empty()) {
        code.SelectPart(!InRanges(expected_ranges, pc));
    }
}

u64 A64EmitX64::ImageCacheGrowth(const std::vector<std::pair<u64, u64>>& ranges) const {
    const u64 begin = std::max(image_cache_end, reinterpret_cast<u64>(code.GetCodeBegin()));
    const u64 end = reinterpret_cast<u64>(code.MainCodeEnd());
    u64 n = 0;
    for (const auto& [loc, bd] : block_descriptors) {
        const u64 ep = reinterpret_cast<u64>(bd.entrypoint);
        n += bd.persistable && ep >= begin && ep + bd.size <= end && InRanges(ranges, A64::LocationDescriptor{loc}.PC());
    }
    return n;
}

size_t A64EmitX64::SaveImageCache(std::FILE* f, const u8 key[16], u64 build_id, const std::vector<std::pair<u64, u64>>& ranges) {
    if (!code.HostCallStack()) {
        return 0;  // links can only be written out unlinked when they are the shared kind
    }
    const auto in_ranges = [&ranges](u64 pc) { return InRanges(ranges, pc); };

    struct Candidate {
        u64 desc;
        u32 off, size, guest_bytes, writes_flags_first;
        bool keep;
    };
    std::vector<Candidate> cands;
    std::vector<FileFastmem> fms;
    std::vector<std::pair<u32, FileLink>> links;  // (candidate, link)
    std::vector<FileReloc> relocs;
    std::vector<FileMarker> markers;
    std::vector<FileRestart> restarts;
    std::vector<FileExtent> extents;
    std::vector<u8> payload, pool;
    Header hdr{};

    {
        std::unique_lock lock{shared_mutex};
        const u8* begin = static_cast<const u8*>(code.GetCodeBegin());
        const u8* end = code.MainCodeEnd();
        if (!begin || end <= begin) {
            return 0;
        }
        const u64 begin_u = reinterpret_cast<u64>(begin);
        const u64 code_size = static_cast<u64>(end - begin);
        if (code_size > 0xFFFFFFFFu) {
            return 0;
        }

        for (const auto& [loc, bd] : block_descriptors) {
            const u64 ep = reinterpret_cast<u64>(bd.entrypoint);
            const u64 pc = A64::LocationDescriptor{loc}.PC();
            if (!bd.persistable || ep < begin_u || ep + bd.size > begin_u + code_size || !in_ranges(pc)) {
                continue;
            }
            cands.push_back({loc.Value(), static_cast<u32>(ep - begin_u), bd.size, std::max<u32>(bd.guest_bytes, 4), bd.writes_flags_first, true});
        }
        for (const auto& b : cached_blocks) {
            if ((b.state == CachedBlock::Pending || b.state == CachedBlock::Armed) && in_ranges(CachedPC(b)) && !InImageRegion(b.desc) &&
                b.ep >= begin_u && b.ep + b.size <= begin_u + code_size &&
                !block_descriptors.count(IR::LocationDescriptor{b.desc})) {
                cands.push_back({b.desc, static_cast<u32>(b.ep - begin_u), b.size, b.guest_bytes, b.writes_flags_first, true});
            }
        }
        if (cands.empty()) {
            return 0;
        }
        std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) { return a.off < b.off; });
        // The candidate whose code holds [off, off + len), or -1.
        const auto find = [&cands](u64 off, u64 len) -> ptrdiff_t {
            const auto it = std::upper_bound(cands.begin(), cands.end(), off, [](u64 o, const Candidate& c) { return o < c.off; });
            if (it == cands.begin()) {
                return -1;
            }
            const auto& c = *std::prev(it);
            return off + len <= u64(c.off) + c.size ? std::prev(it) - cands.begin() : -1;
        };

        // Fastmem sites. A block with a site the file cannot describe is not saved: a fault there would find no
        // fallback in the loading process.
        struct Keyed {
            u8 kind;
            std::tuple<bool, size_t, int, int> key;
        };
        tsl::robin_map<u64, Keyed> by_callback;
        for (u8 kind = 0; kind < 3; kind++) {
            const auto& map = kind == 0 ? read_fallbacks : kind == 1 ? write_fallbacks : exclusive_write_fallbacks;
            for (const auto& [k, fn] : map) {
                by_callback.emplace(reinterpret_cast<u64>(fn), Keyed{kind, k});
            }
        }
        std::vector<std::pair<u32, FileFastmem>> fm_sites;
        const auto save_fm = [&](u64 rip, const FastmemPatchInfo& info) {
            if (rip < begin_u || rip >= begin_u + code_size) {
                return;
            }
            const ptrdiff_t c = find(rip - begin_u, 1);
            if (c < 0) {
                return;
            }
            FileFastmem e{};
            e.fault_off = static_cast<u32>(rip - begin_u);
            const auto& cand = cands[static_cast<size_t>(c)];
            if (info.resume_rip < begin_u + cand.off || info.resume_rip > begin_u + cand.off + cand.size) {
                cands[static_cast<size_t>(c)].keep = false;
                return;
            }
            e.resume_off = static_cast<u32>(info.resume_rip - begin_u);
            if (const auto it = by_callback.find(info.callback); it != by_callback.end()) {
                e.kind = it->second.kind;
                e.ordered = std::get<0>(it->second.key);
                e.bitsize = static_cast<u16>(std::get<1>(it->second.key));
                e.vaddr_idx = static_cast<u8>(std::get<2>(it->second.key));
                e.value_idx = static_cast<u8>(std::get<3>(it->second.key));
            } else if (info.callback == info.resume_rip && FindAtomicRestart(rip)) {
                e.kind = kRestartStub;
            } else {
                cands[static_cast<size_t>(c)].keep = false;
                return;
            }
            fm_sites.push_back({static_cast<u32>(c), e});
        };
        fastmem_patch_info.ForEach(save_fm);
        fastmem_patch_info.ForEachStatic(save_fm);
        fastmem_patch_info.ForEachLoaded(save_fm);

        std::vector<std::pair<u32, FileMarker>> marker_sites;
        const auto save_marker = [&](u64 rip, RecompileMarkerTable::Marker marker) {
            if (rip < begin_u || rip >= begin_u + code_size) {
                return;
            }
            if (const ptrdiff_t c = find(rip - begin_u, 1); c >= 0) {
                marker_sites.push_back({static_cast<u32>(c), FileMarker{static_cast<u32>(rip - begin_u), marker.inst, marker.block}});
            }
        };
        fastmem_recompile_markers.ForEach(save_marker);
        loaded_markers.ForEach([&](u64 rip, RecompileMarkerTable::Marker marker) {
            if (!fastmem_recompile_markers.Find(rip)) {
                save_marker(rip, marker);
            }
        });
        std::vector<std::pair<u32, FileRestart>> restart_sites;
        for (const auto& [rip, r] : atomic_restart_sites) {
            if (rip < begin_u || rip >= begin_u + code_size) {
                continue;
            }
            if (const ptrdiff_t c = find(rip - begin_u, 1); c >= 0) {
                restart_sites.push_back({static_cast<u32>(c), FileRestart{static_cast<u32>(rip - begin_u), 0, r.first.Value(), r.second.Value()}});
            }
        }
        for (const auto& r : loaded_restarts) {
            const u64 rip = loaded_sites_base + r.site_off;
            if (rip < begin_u || rip >= begin_u + code_size || atomic_restart_sites.count(rip)) {
                continue;
            }
            if (const ptrdiff_t c = find(rip - begin_u, 1); c >= 0) {
                restart_sites.push_back({static_cast<u32>(c), FileRestart{static_cast<u32>(rip - begin_u), 0, r.block_desc, r.instruction_desc}});
            }
        }

        // Link sites: of registered blocks in patch_information, of loaded blocks not registered yet in
        // cached_links.
        const auto save_link = [&](u64 target, u64 site, s32 stub) {
            if (site < begin_u || site + 4 > begin_u + code_size) {
                return ptrdiff_t{-1};
            }
            const ptrdiff_t c = find(site - begin_u, 4);
            if (c >= 0) {
                links.push_back({static_cast<u32>(c), FileLink{target, static_cast<u32>(site - begin_u), stub}});
            }
            return c;
        };
        patch_information.ForEach([&](u64 target, PatchInformation::Kind kind, CodePtr site, s32 stub) {
            if (kind == PatchInformation::REL32) {
                save_link(target, reinterpret_cast<u64>(site), stub);
            }
        });
        for (const auto& l : cached_links) {
            // a registered block's sites are in patch_information already (an activated block's too)
            if (const ptrdiff_t c = save_link(l.target, l.site, l.stub); c >= 0 && block_descriptors.count(IR::LocationDescriptor{cands[static_cast<size_t>(c)].desc})) {
                links.pop_back();
            }
        }

        const auto kept = [&cands](u32 c) { return cands[c].keep; };
        // Uninitialised: only the parts that are written take memory.
        const std::unique_ptr<u8[]> slab{new u8[static_cast<size_t>(code_size)]};
        const auto keep_code = [&](const u8* from, size_t size) {
            std::memcpy(slab.get() + (from - begin), from, size);
            extents.push_back({static_cast<u32>(from - begin), static_cast<u32>(size)});
        };
        size_t n_blocks = 0;
        for (const auto& c : cands) {
            if (c.keep) {
                keep_code(begin + c.off, c.size);
                n_blocks++;
            }
        }
        if (!n_blocks) {
            return 0;
        }
        // and what the blocks have in the pages for rarely run code
        for (const auto& [c, l] : links) {
            if (kept(c)) {
                const auto [from, to] = ColdCode(begin + l.site_off + l.stub);
                keep_code(from, static_cast<size_t>(to - from));
            }
        }

        // Relocations of the saved code (by the offset of their immediate).
        tsl::robin_map<u32, size_t> reloc_at;
        for (const auto& r : reloc_entries) {
            if (u64(r.offset) + 8 > code_size) {
                continue;
            }
            const ptrdiff_t c = find(r.offset, 8);
            if (c >= 0 && kept(static_cast<u32>(c)) && !reloc_at.count(r.offset)) {
                reloc_at.emplace(r.offset, relocs.size());
                relocs.push_back(FileReloc{r.offset, static_cast<u8>(r.kind), {}});
            }
        }
        // Every link goes out unlinked: to its stub, which sends it to the dispatcher.
        std::vector<FileLink> out_links;
        for (const auto& [c, l] : links) {
            if (kept(c)) {
                UnlinkIn(slab.get(), l);
                out_links.push_back(l);
            }
        }

        std::vector<FileBlock> blocks;
        for (const auto& c : cands) {
            if (c.keep) {
                blocks.push_back(FileBlock{c.desc, c.off, c.size, c.guest_bytes, c.writes_flags_first});
            }
        }
        // In the order the loader keeps them, so that it need not sort them.
        std::sort(blocks.begin(), blocks.end(), [](const FileBlock& a, const FileBlock& b) { return FilePC(a) < FilePC(b); });
        std::sort(out_links.begin(), out_links.end(), [](const FileLink& a, const FileLink& b) { return a.site_off < b.site_off; });
        for (const auto& [c, e] : fm_sites) {
            if (kept(c)) {
                fms.push_back(e);
            }
        }
        std::sort(fms.begin(), fms.end(), [](const FileFastmem& a, const FileFastmem& b) { return a.fault_off < b.fault_off; });
        for (const auto& [c, m] : marker_sites) {
            if (kept(c)) {
                markers.push_back(m);
            }
        }
        std::sort(markers.begin(), markers.end(), [](const FileMarker& a, const FileMarker& b) { return a.site_off < b.site_off; });
        for (const auto& [c, r] : restart_sites) {
            if (kept(c)) {
                restarts.push_back(r);
            }
        }

        pool.resize(code.GetConstantPoolUsedBytes());
        std::memcpy(pool.data(), code.GetConstantPoolData(), pool.size());

        std::memcpy(hdr.magic, kMagic, 8);
        std::memcpy(hdr.key, key, 16);
        hdr.build_id = build_id;
        hdr.host_features = static_cast<u64>(GetHostFeatures());
        hdr.prelude_size = begin_u - reinterpret_cast<u64>(code.getCode());
        hdr.layout_hash = PreludeLayoutHash();
        hdr.code_size = code_size;
        hdr.const_pool_used = pool.size();
        hdr.old_bases[static_cast<size_t>(RelocKind::CodeBegin)] = begin_u;
        hdr.old_bases[static_cast<size_t>(RelocKind::ReturnFromRun)] = reinterpret_cast<u64>(code.GetReturnFromRunCodeAddress());
        hdr.old_bases[static_cast<size_t>(RelocKind::ForceReturn)] = reinterpret_cast<u64>(code.GetForceReturnFromRunCodeAddress());
        hdr.old_bases[static_cast<size_t>(RelocKind::TermFastDispatch)] = reinterpret_cast<u64>(terminal_handler_fast_dispatch_hint);
        hdr.old_bases[static_cast<size_t>(RelocKind::TermPopRSB)] = reinterpret_cast<u64>(terminal_handler_pop_rsb_hint);
        hdr.old_bases[static_cast<size_t>(RelocKind::FastDispatchTable)] = reinterpret_cast<u64>(fast_dispatch_table.near);
        hdr.old_bases[static_cast<size_t>(RelocKind::ObjcHitCounter)] = reinterpret_cast<u64>(conf.inline_objc_hit_counter);
        hdr.old_bases[static_cast<size_t>(RelocKind::ObjcMissCounter)] = reinterpret_cast<u64>(conf.inline_objc_miss_counter);
        hdr.old_bases[static_cast<size_t>(RelocKind::CallbackThis)] = reinterpret_cast<u64>(conf.callbacks);
        hdr.n_blocks = blocks.size();
        hdr.n_relocs = relocs.size();
        hdr.n_fastmem = fms.size();
        hdr.n_links = out_links.size();
        hdr.n_markers = markers.size();
        hdr.n_restarts = restarts.size();

        // One extent for parts next to each other, or nearly
        std::sort(extents.begin(), extents.end(), [](const FileExtent& a, const FileExtent& b) { return a.off < b.off; });
        size_t n_extents = 0;
        u64 stored = 0;
        for (const auto& e : extents) {
            if (e.size == 0) {
                continue;
            }
            if (n_extents) {
                auto& last = extents[n_extents - 1];
                const u64 last_end = u64{last.off} + last.size, e_end = u64{e.off} + e.size;
                if (e.off <= last_end + 64) {
                    if (e.off > last_end) {
                        std::memset(slab.get() + last_end, 0xCC, static_cast<size_t>(e.off - last_end));
                    }
                    if (e_end > last_end) {
                        last.size = static_cast<u32>(e_end - last.off);
                        stored += e_end - last_end;
                    }
                    continue;
                }
            }
            stored += e.size;
            extents[n_extents++] = e;
        }
        extents.resize(n_extents);
        hdr.n_extents = n_extents;

        // The payload, in file order (the lock is no longer needed for it, but it is cheap compared to the write).
        const auto put = [&payload](const void* p, size_t n) {
            payload.insert(payload.end(), static_cast<const u8*>(p), static_cast<const u8*>(p) + n);
        };
        payload.reserve(blocks.size() * sizeof(FileBlock) + static_cast<size_t>(stored) + pool.size() + (1 << 20));
        put(blocks.data(), blocks.size() * sizeof(FileBlock));
        put(relocs.data(), relocs.size() * sizeof(FileReloc));
        put(fms.data(), fms.size() * sizeof(FileFastmem));
        put(out_links.data(), out_links.size() * sizeof(FileLink));
        put(markers.data(), markers.size() * sizeof(FileMarker));
        put(restarts.data(), restarts.size() * sizeof(FileRestart));
        put(extents.data(), extents.size() * sizeof(FileExtent));
        for (const auto& e : extents) {
            put(slab.get() + e.off, e.size);
        }
        put(pool.data(), pool.size());
        image_cache_end = begin_u + code_size;
    }

    hdr.payload_hash = Hash(payload.data(), payload.size());
    hdr.header_hash = Hash(reinterpret_cast<const u8*>(&hdr), offsetof(Header, header_hash));
    if (std::fwrite(&hdr, sizeof hdr, 1, f) != 1 || std::fwrite(payload.data(), 1, payload.size(), f) != payload.size()) {
        return 0;
    }
    return sizeof hdr + payload.size();
}

size_t A64EmitX64::LoadImageCache(const u8* data, size_t size, const u8 key[16], u64 build_id) {
    // One file per emitter: the loaded side tables are a single sorted array each.
    if (!code.HostCallStack() || size < sizeof(Header) || fastmem_patch_info.loaded_size() || loaded_markers.size() ||
        !loaded_restarts.empty()) {
        return 0;
    }
    Header hdr;
    std::memcpy(&hdr, data, sizeof hdr);
    if (std::memcmp(hdr.magic, kMagic, 8) != 0 || std::memcmp(hdr.key, key, 16) != 0 || hdr.build_id != build_id ||
        hdr.host_features != static_cast<u64>(GetHostFeatures()) ||
        hdr.header_hash != Hash(reinterpret_cast<const u8*>(&hdr), offsetof(Header, header_hash))) {
        return 0;
    }
    const u8* p = data + sizeof hdr;
    const u8* const end = data + size;
    if (hdr.payload_hash != Hash(p, static_cast<size_t>(end - p))) {
        return 0;
    }
    std::vector<FileBlock> blocks;
    std::vector<FileReloc> relocs;
    std::vector<FileFastmem> fms;
    std::vector<FileLink> links;
    std::vector<FileMarker> markers;
    std::vector<FileRestart> restarts;
    std::vector<FileExtent> extents;
    if (!Take(p, end, blocks, hdr.n_blocks) || !Take(p, end, relocs, hdr.n_relocs) || !Take(p, end, fms, hdr.n_fastmem) ||
        !Take(p, end, links, hdr.n_links) || !Take(p, end, markers, hdr.n_markers) || !Take(p, end, restarts, hdr.n_restarts) || !Take(p, end, extents, hdr.n_extents)) {
        return 0;
    }
    u64 stored = 0, extent_end = 0;
    for (const auto& e : extents) {
        if (e.off < extent_end || e.size == 0) {
            return 0;
        }
        extent_end = u64{e.off} + e.size;
        stored += e.size;
    }
    if (extent_end > hdr.code_size || stored > static_cast<u64>(end - p) || hdr.const_pool_used != static_cast<u64>(end - p) - stored) {
        return 0;
    }
    const u8* const file_code = p;
    const u8* const file_pool = p + stored;

    std::unique_lock lock{shared_mutex};
    u8* const begin = const_cast<u8*>(static_cast<const u8*>(code.GetCodeBegin()));
    // Only into an empty cache: the code goes back to the offsets it had.
    if (code.getCurr<const u8*>() != begin || !block_descriptors.empty() || !cached_blocks.empty() ||
        hdr.prelude_size != reinterpret_cast<u64>(begin) - reinterpret_cast<u64>(code.getCode()) ||
        hdr.layout_hash != PreludeLayoutHash() || hdr.code_size > code.SpaceRemaining() / 2 ||
        hdr.const_pool_used > code.GetConstantPoolTotalBytes() || hdr.const_pool_used < code.GetConstantPoolUsedBytes() ||
        hdr.const_pool_used % 16 != 0) {
        return 0;
    }

    u64 new_bases[static_cast<size_t>(RelocKind::Count)]{};
    new_bases[static_cast<size_t>(RelocKind::CodeBegin)] = reinterpret_cast<u64>(begin);
    new_bases[static_cast<size_t>(RelocKind::ReturnFromRun)] = reinterpret_cast<u64>(code.GetReturnFromRunCodeAddress());
    new_bases[static_cast<size_t>(RelocKind::ForceReturn)] = reinterpret_cast<u64>(code.GetForceReturnFromRunCodeAddress());
    new_bases[static_cast<size_t>(RelocKind::TermFastDispatch)] = reinterpret_cast<u64>(terminal_handler_fast_dispatch_hint);
    new_bases[static_cast<size_t>(RelocKind::TermPopRSB)] = reinterpret_cast<u64>(terminal_handler_pop_rsb_hint);
    new_bases[static_cast<size_t>(RelocKind::FastDispatchTable)] = reinterpret_cast<u64>(fast_dispatch_table.near);
    new_bases[static_cast<size_t>(RelocKind::ObjcHitCounter)] = reinterpret_cast<u64>(conf.inline_objc_hit_counter);
    new_bases[static_cast<size_t>(RelocKind::ObjcMissCounter)] = reinterpret_cast<u64>(conf.inline_objc_miss_counter);
    new_bases[static_cast<size_t>(RelocKind::CallbackThis)] = reinterpret_cast<u64>(conf.callbacks);
    for (size_t k = 0; k < static_cast<size_t>(RelocKind::Count); k++) {
        if ((hdr.old_bases[k] != 0) != (new_bases[k] != 0)) {
            return 0;
        }
    }

    // Check every record before anything is changed.
    const auto fits = [&hdr](u64 off, u64 len) { return off <= hdr.code_size && len <= hdr.code_size - off; };
    u32 max_guest = 0;
    for (const auto& b : blocks) {
        if (!fits(b.off, b.size) || b.size == 0 || b.guest_bytes == 0) {
            return 0;
        }
        max_guest = std::max(max_guest, b.guest_bytes);
    }
    for (const auto& r : relocs) {
        if (!fits(r.off, 8) || r.kind >= static_cast<u8>(RelocKind::Count)) {
            return 0;
        }
    }
    // Each site's fallback as an index into fm_callbacks (FastmemTable::kLoadedResume for a restart stub)
    std::vector<u16> fm_cb(fms.size(), FastmemTable::kLoadedResume);
    std::vector<u64> fm_callbacks;
    // Few distinct fallbacks: each is looked up once. (The ids differ in their high bits: spread them.)
    struct SpreadHash {
        size_t operator()(u64 v) const { return static_cast<size_t>((v * 0x9E3779B97F4A7C15ull) >> 32); }
    };
    tsl::robin_map<u64, u16, SpreadHash> fallback_of;
    for (size_t i = 0; i < fms.size(); i++) {
        const auto& e = fms[i];
        if (!fits(e.fault_off, 1) || !fits(e.resume_off, 0) || e.kind > kRestartStub) {
            return 0;
        }
        if (e.kind != kRestartStub) {
            const u64 id = u64{e.kind} | u64{e.ordered != 0} << 8 | u64{e.bitsize} << 16 | u64{static_cast<u8>(e.vaddr_idx)} << 32 | u64{static_cast<u8>(e.value_idx)} << 40;
            if (const auto f = fallback_of.find(id); f != fallback_of.end()) {
                fm_cb[i] = f->second;
                continue;
            }
            const auto& map = e.kind == kFallbackRead ? read_fallbacks : e.kind == kFallbackWrite ? write_fallbacks : exclusive_write_fallbacks;
            const auto it = map.find(std::make_tuple(e.ordered != 0, static_cast<size_t>(e.bitsize), static_cast<int>(e.vaddr_idx), static_cast<int>(e.value_idx)));
            if (it == map.end() || fm_callbacks.size() >= FastmemTable::kLoadedResume) {
                return 0;
            }
            fm_cb[i] = static_cast<u16>(fm_callbacks.size());
            fm_callbacks.push_back(reinterpret_cast<u64>(it->second));
            fallback_of.emplace(id, fm_cb[i]);
        }
    }
    for (const auto& l : links) {
        if (!fits(l.site_off, 4) || (l.site_off & 7) > 4 || !fits(static_cast<u64>(s64{l.site_off} + l.stub), 1)) {
            return 0;
        }
    }
    for (const auto& m : markers) {
        if (!fits(m.site_off, 1)) {
            return 0;
        }
    }
    for (const auto& r : restarts) {
        if (!fits(r.site_off, 1)) {
            return 0;
        }
    }

    code.EnableWriting();
    const u8* from = file_code;
    for (const auto& e : extents) {
        std::memcpy(begin + e.off, from, e.size);
        from += e.size;
    }
    for (const auto& r : relocs) {
        const u64 old_base = hdr.old_bases[r.kind], new_base = new_bases[r.kind];
        u64 v;
        std::memcpy(&v, begin + r.off, 8);
        v = v - old_base + new_base;
        std::memcpy(begin + r.off, &v, 8);
    }
    code.RestoreConstantPool(file_pool, static_cast<size_t>(hdr.const_pool_used));
    code.SetCodePtr(begin + hdr.code_size);
    code.DisableWriting();

    const u64 begin_u = reinterpret_cast<u64>(begin);
    reloc_entries.reserve(reloc_entries.size() + relocs.size());
    // The side tables stay sorted arrays, searched when a site faults: hundreds of thousands of hash map inserts made
    // up a large part of loading a big file. A site whose resume address is not shortly after it goes to the table's
    // general part.
    std::vector<FastmemTable::StaticEntry> fm_loaded;
    fm_loaded.reserve(fms.size());
    for (size_t i = 0; i < fms.size(); i++) {
        const auto& e = fms[i];
        if (e.resume_off >= e.fault_off && e.resume_off - e.fault_off <= 0xFFFFu) {
            fm_loaded.push_back(FastmemTable::StaticEntry{e.fault_off, static_cast<u16>(e.resume_off - e.fault_off), fm_cb[i]});
        } else {
            const u64 resume = begin_u + e.resume_off;
            fastmem_patch_info.emplace(begin_u + e.fault_off, FastmemPatchInfo{resume, fm_cb[i] == FastmemTable::kLoadedResume ? resume : fm_callbacks[fm_cb[i]]});
        }
    }
    const auto by_off = [](const FastmemTable::StaticEntry& a, const FastmemTable::StaticEntry& b) { return a.off < b.off; };
    if (!std::is_sorted(fm_loaded.begin(), fm_loaded.end(), by_off)) {
        std::sort(fm_loaded.begin(), fm_loaded.end(), by_off);
    }
    fastmem_patch_info.SetLoaded(begin_u, std::move(fm_loaded), std::move(fm_callbacks));
    loaded_sites_base = begin_u;
    for (const auto& m : markers) {
        loaded_markers.Append(begin_u + m.site_off, {m.block_desc, m.inst});
    }
    loaded_restarts.reserve(restarts.size());
    for (const auto& r : restarts) {
        loaded_restarts.push_back(LoadedRestart{r.site_off, 0, r.block_desc, r.instruction_desc});
    }
    const auto restart_order = [](const LoadedRestart& a, const LoadedRestart& b) { return a.site_off < b.site_off; };
    if (!std::is_sorted(loaded_restarts.begin(), loaded_restarts.end(), restart_order)) {
        std::sort(loaded_restarts.begin(), loaded_restarts.end(), restart_order);
    }
    for (const auto& r : relocs) {
        reloc_entries.push_back(RelocEntry{r.off, static_cast<RelocKind>(r.kind)});
    }

    cached_blocks.reserve(blocks.size());
    for (const auto& b : blocks) {
        cached_blocks.push_back(CachedBlock{b.desc, begin_u + b.off, b.size, b.guest_bytes, b.writes_flags_first != 0, CachedBlock::Pending});
    }
    const auto by_pc = [](const CachedBlock& a, const CachedBlock& b) { return CachedPC(a) < CachedPC(b); };
    if (!std::is_sorted(cached_blocks.begin(), cached_blocks.end(), by_pc)) {
        std::sort(cached_blocks.begin(), cached_blocks.end(), by_pc);
    }
    cached_links.reserve(links.size());
    for (const auto& l : links) {
        cached_links.push_back(CachedLink{l.target, begin_u + l.site_off, l.stub});
    }
    const auto by_site = [](const CachedLink& a, const CachedLink& b) { return a.site < b.site; };
    if (!std::is_sorted(cached_links.begin(), cached_links.end(), by_site)) {
        std::sort(cached_links.begin(), cached_links.end(), by_site);
    }
    cached_max_guest_bytes = max_guest;
    image_cache_growth = 0;
    image_cache_end = begin_u + hdr.code_size;
    PublishCachedIndex();
    return cached_blocks.size();
}

size_t A64EmitX64::ActivateCachedRange(u64 lo, u64 hi) {
    std::unique_lock lock{shared_mutex};
    if (lo >= hi) {
        return 0;
    }
    // The blocks are only armed here: each one is registered when it is first looked up (ActivateCachedBlock), so a
    // process pays only for the blocks it runs.
    size_t armed = 0;
    for (auto& r : loaded_regions) {
        if (hi <= r.guest_lo || lo >= r.guest_hi) {
            continue;
        }
        const size_t before = ArmedBlocks(r);
        r.armed->Add(lo, hi);
        const size_t now = ArmedBlocks(r);
        armed += now - before;
        if (now == r.n_blocks - r.n_dropped && r.n_closed == 0) {
            continue;
        }
        for (size_t i = 0; i < r.n_blocks; i++) {
            const RegionBlock& b = r.blocks[i];
            const bool close = !r.armed->Cover(RegionPC(b), RegionPC(b) + b.guest_bytes);
            if (r.dropped.Bit(i) || r.closed.Bit(i) == close) {
                continue;
            }
            r.closed.Flip(i);
            r.n_closed += close ? 1 : size_t(-1);
            LinkRegionBlock(r, i, !close);
        }
    }
    region_blocks_armed |= armed != 0;
    const size_t in_regions = armed;
    auto it = std::lower_bound(cached_blocks.begin(), cached_blocks.end(), lo, [](const CachedBlock& b, u64 pc) { return CachedPC(b) < pc; });
    for (; it != cached_blocks.end() && CachedPC(*it) < hi; ++it) {
        if (it->state == CachedBlock::Pending && CachedPC(*it) + it->guest_bytes <= hi) {
            __atomic_store_n(&it->state, CachedBlock::Armed, __ATOMIC_RELAXED);
            armed++;
        }
    }
    cached_armed += armed - in_regions;
    return armed;
}

CodePtr A64EmitX64::ActivateCachedBlock(IR::LocationDescriptor location) {
    if (cached_armed == 0 && !region_blocks_armed) {
        return nullptr;
    }
    const u64 pc = A64::LocationDescriptor{location}.PC();
    // An image region's block first: an image cache file written by a process that had no regions holds the same code.
    if (const CodePtr ep = ActivateRegionBlock(location, pc)) {
        return ep;
    }
    auto it = std::lower_bound(cached_blocks.begin(), cached_blocks.end(), pc, [](const CachedBlock& b, u64 v) { return CachedPC(b) < v; });
    for (; it != cached_blocks.end() && CachedPC(*it) == pc && it->desc != location.Value(); ++it) {
    }
    if (it == cached_blocks.end() || it->desc != location.Value() || it->state != CachedBlock::Armed ||
        block_descriptors.count(location)) {
        return nullptr;
    }
    __atomic_store_n(&it->state, CachedBlock::Active, __ATOMIC_RELAXED);
    cached_armed--;

    const CodePtr ep = reinterpret_cast<CodePtr>(it->ep);
    const CodePtr save_code_ptr = code.getCurr();
    code.EnableWriting();
    // The block's own exits: linked where the target is registered already, recorded for later otherwise.
    auto l = std::lower_bound(cached_links.begin(), cached_links.end(), it->ep, [](const CachedLink& x, u64 site) { return x.site < site; });
    for (; l != cached_links.end() && l->site < it->ep + it->size; ++l) {
        const IR::LocationDescriptor target{l->target};
        CodePtr site = reinterpret_cast<CodePtr>(l->site);
        patch_information.Add(target, PatchInformation::REL32, site, l->stub);
        if (const CodePtr to = LinkedTo(target)) {
            WriteRel32(site, to, l->stub);
        }
    }
    // Then the block itself, which links every exit to it.
    Patch(location, ep);
    if (it->writes_flags_first) {
        Patch(WithoutFlags(location), ep);
    }
    code.DisableWriting();
    code.SetCodePtr(save_code_ptr);
    block_descriptors.insert({location, BlockDescriptor{ep, it->size, 1, it->guest_bytes, it->writes_flags_first}});
    lf_map.Set(location.Value(), ep);
    return ep;
}

bool A64EmitX64::ArmedRanges::Cover(u64 lo, u64 hi) const {
    return std::any_of(ranges.begin(), ranges.end(), [&](const Range& r) {
        return r.lo.load(std::memory_order_relaxed) <= lo && hi <= r.hi.load(std::memory_order_relaxed);
    });
}

bool A64EmitX64::ArmedRanges::Empty() const {
    return std::all_of(ranges.begin(), ranges.end(), [](const Range& r) { return r.hi.load(std::memory_order_relaxed) == 0; });
}

// When there is no room for another range, it is left out: the blocks there are translated as if there were no file.
void A64EmitX64::ArmedRanges::Add(u64 lo, u64 hi) {
    constexpr auto relaxed = std::memory_order_relaxed;
    Range* into = nullptr;
    for (auto& r : ranges) {
        const u64 r_lo = r.lo.load(relaxed), r_hi = r.hi.load(relaxed);
        if (r_hi != 0 && r_lo <= hi && lo <= r_hi) {
            lo = std::min(lo, r_lo);
            hi = std::max(hi, r_hi);
            into = into ? into : &r;
        }
    }
    if (!into) {
        const auto free = std::find_if(ranges.begin(), ranges.end(), [](const Range& r) { return r.hi.load(relaxed) == 0; });
        if (free == ranges.end()) {
            return;
        }
        free->lo.store(lo, relaxed);
        free->hi.store(hi, std::memory_order_release);
        return;
    }
    into->lo.store(lo, relaxed);
    into->hi.store(hi, std::memory_order_release);
    for (auto& r : ranges) {
        if (&r != into && r.hi.load(relaxed) != 0 && lo <= r.lo.load(relaxed) && r.hi.load(relaxed) <= hi) {
            r.hi.store(0, relaxed);
        }
    }
}

size_t A64EmitX64::RegionBlockIndex(const LoadedRegion& r, u64 desc) {
    const u64 pc = A64::LocationDescriptor{IR::LocationDescriptor{desc}}.PC();
    const RegionBlock* const end = r.blocks + r.n_blocks;
    const RegionBlock* b = std::lower_bound(r.blocks, end, pc, [](const RegionBlock& x, u64 v) { return RegionPC(x) < v; });
    for (; b != end && RegionPC(*b) == pc; ++b) {
        if (b->desc == desc) {
            return static_cast<size_t>(b - r.blocks);
        }
    }
    return r.n_blocks;
}

// The block whose code is at the offset
std::optional<u64> A64EmitX64::RegionBlockAt(const LoadedRegion& r, u64 off) {
    const auto offset = [&](u32 i) { return i < r.n_blocks ? u64{r.blocks[i].off} : 0; };  // the bound: a damaged file
    const u32* const it = std::upper_bound(r.by_offset, r.by_offset + r.n_blocks, off, [&](u64 v, u32 i) { return v < offset(i); });
    if (it == r.by_offset || it[-1] >= r.n_blocks) {
        return std::nullopt;
    }
    const RegionBlock& b = r.blocks[it[-1]];
    return off >= b.off && off - b.off < b.size ? std::optional<u64>{b.desc} : std::nullopt;
}

// The blocks that can be used now
size_t A64EmitX64::ArmedBlocks(const LoadedRegion& r) {
    size_t n = 0;
    for (const auto& range : r.armed->ranges) {
        const u64 lo = range.lo.load(std::memory_order_relaxed), hi = range.hi.load(std::memory_order_relaxed);
        if (hi == 0) {
            continue;
        }
        const auto at = [&](u64 pc) {
            return std::lower_bound(r.blocks, r.blocks + r.n_blocks, pc, [](const RegionBlock& x, u64 v) { return RegionPC(x) < v; });
        };
        const RegionBlock *const first = at(lo), *last = at(hi);
        // the ones that reach over the end
        size_t over = 0;
        for (const RegionBlock* b = last; b != first && hi - RegionPC(b[-1]) < r.max_guest_bytes; --b) {
            over += RegionPC(b[-1]) + b[-1].guest_bytes > hi && !r.dropped.Bit(static_cast<size_t>(b - 1 - r.blocks));
        }
        for (const RegionBlock* b = first; r.n_dropped != 0 && b != last; ++b) {
            over += r.dropped.Bit(static_cast<size_t>(b - r.blocks));
        }
        n += static_cast<size_t>(last - first) - over;
    }
    return n;
}

// The jumps of the file that lead to the block: finished, or to their stubs, which look the target up.
void A64EmitX64::LinkRegionBlock(const LoadedRegion& r, size_t i, bool link) {
    const IR::LocationDescriptor location{r.blocks[i].desc};
    const CodePtr to = link ? reinterpret_cast<CodePtr>(r.base + r.blocks[i].off) : nullptr;
    for (const u64 target : {location.Value(), WithoutFlags(location).Value()}) {
        const RegionLink* l = std::lower_bound(r.links, r.links + r.n_links, target, [](const RegionLink& x, u64 t) { return x.target < t; });
        for (; l != r.links + r.n_links && l->target == target; ++l) {
            const s64 stub = s64{l->site_off} + l->stub;
            if (l->site_off + u64{4} > r.size || (l->site_off & 7) > 4 || stub < 0 || stub + 5 > static_cast<s64>(r.size)) {
                continue;  // a damaged file
            }
            WriteRel32(reinterpret_cast<CodePtr>(r.base + l->site_off), to, l->stub);
        }
    }
}

void A64EmitX64::DropRegionBlock(LoadedRegion& r, size_t i) {
    r.dropped.Flip(i);
    r.n_dropped++;
    if (r.closed.Bit(i)) {
        r.closed.Flip(i);
        r.n_closed--;
        return;
    }
    LinkRegionBlock(r, i, false);
}

bool A64EmitX64::DropLoadedBlock(IR::LocationDescriptor location) {
    LoadedRegion* const r = RegionForGuest(A64::LocationDescriptor{location}.PC());
    if (!r) {
        return false;
    }
    const size_t i = RegionBlockIndex(*r, location.Value());
    if (i == r->n_blocks || r->dropped.Bit(i)) {
        return false;
    }
    DropRegionBlock(*r, i);
    return true;
}

// A block of a loaded image region, the first time it is looked up: like ActivateCachedBlock, but the file's own jumps
// are finished, and those that lead out of it always go through the dispatcher, so that no page of it is written.
CodePtr A64EmitX64::ActivateRegionBlock(IR::LocationDescriptor location, u64 pc) {
    LoadedRegion* const r = RegionForGuest(pc);
    if (!r || block_descriptors.count(location)) {
        return nullptr;
    }
    const size_t i = RegionBlockIndex(*r, location.Value());
    if (i == r->n_blocks || r->dropped.Bit(i)) {
        return nullptr;
    }
    const RegionBlock* const b = &r->blocks[i];
    if (!r->armed->Cover(pc, pc + b->guest_bytes) || b->size == 0 || b->guest_bytes == 0 || b->off > r->size || b->size > r->size - b->off) {
        return nullptr;
    }

    const u64 ep_u = r->base + b->off;
    const CodePtr ep = reinterpret_cast<CodePtr>(ep_u);
    const CodePtr save_code_ptr = code.getCurr();
    code.EnableWriting();
    Patch(location, ep);
    if (b->writes_flags_first) {
        Patch(WithoutFlags(location), ep);
    }
    code.DisableWriting();
    code.SetCodePtr(save_code_ptr);
    block_descriptors.insert({location, BlockDescriptor{ep, b->size, 1, b->guest_bytes, b->writes_flags_first}});
    lf_map.Set(location.Value(), ep);
    return ep;
}

// Whether a loaded image region has the block, for code that is mapped.
bool A64EmitX64::InImageRegion(u64 desc) {
    const u64 pc = A64::LocationDescriptor{IR::LocationDescriptor{desc}}.PC();
    const LoadedRegion* const r = RegionForGuest(pc);
    if (!r) {
        return false;
    }
    const size_t i = RegionBlockIndex(*r, desc);
    return i != r->n_blocks && !r->dropped.Bit(i) && r->armed->Cover(pc, pc + r->blocks[i].guest_bytes);
}

void A64EmitX64::CurrentRelocBases(u64* b) const {
    b[static_cast<size_t>(RelocKind::CodeBegin)] = reinterpret_cast<u64>(code.GetCodeBegin());
    b[static_cast<size_t>(RelocKind::ReturnFromRun)] = reinterpret_cast<u64>(code.GetReturnFromRunCodeAddress());
    b[static_cast<size_t>(RelocKind::ForceReturn)] = reinterpret_cast<u64>(code.GetForceReturnFromRunCodeAddress());
    b[static_cast<size_t>(RelocKind::TermFastDispatch)] = reinterpret_cast<u64>(terminal_handler_fast_dispatch_hint);
    b[static_cast<size_t>(RelocKind::TermPopRSB)] = reinterpret_cast<u64>(terminal_handler_pop_rsb_hint);
    b[static_cast<size_t>(RelocKind::FastDispatchTable)] = reinterpret_cast<u64>(fast_dispatch_table.near);
    b[static_cast<size_t>(RelocKind::ObjcHitCounter)] = reinterpret_cast<u64>(conf.inline_objc_hit_counter);
    b[static_cast<size_t>(RelocKind::ObjcMissCounter)] = reinterpret_cast<u64>(conf.inline_objc_miss_counter);
    b[static_cast<size_t>(RelocKind::CallbackThis)] = reinterpret_cast<u64>(conf.callbacks);
}

// Image regions.
//
// A region is code emitted at a fixed offset of the image area, which lies at the same distance below the prelude in
// every process, with the constants it uses in a slice of the constant pool of its own. Its rel32 references into the
// prelude and the pool are therefore the same wherever a process with the same prelude layout loads it, it holds no
// absolute host address (GenImageSlots), and several regions (one per guest library) can be loaded into one cache, at
// any time, side by side. A region file holds a header, the region's tables (sorted, used where they are mapped), its
// pool slice and, from a page boundary, its code, which is mapped into the image area: a process reads only the pages
// it runs, and they stay shared with other processes: jumps between the region's blocks are finished in the file.

namespace {

constexpr char kRegionMagic[8] = {'A', '6', '4', 'R', 'E', 'G', '1', '1'};
constexpr u64 kPage = 4096;

struct RegionHeader {
    char magic[8];
    u8 key[16];
    u64 build_id;
    u64 host_features;
    u64 prelude_size;
    u64 layout_hash;
    u64 image_distance;  // code begin - image area base
    u64 region_off;      // from the image area base
    u64 code_size;
    u64 code_file_off;   // page aligned, after the tables and the pool slice
    u64 pool_off;        // byte offset of the slice in the constant pool
    u64 pool_used;
    u64 guest_lo, guest_hi;
    u64 max_guest_bytes;
    // Table counts, in file order: blocks, links, fastmem callback classes, fastmem sites, markers, restarts. Then
    // the blocks' indices, sorted by offset. After the pool slice, only for ExtendImageRegion: the links whose targets
    // the file does not have.
    u64 n_blocks, n_links, n_fm_classes, n_fastmem, n_markers, n_restarts, n_open_links;
    u64 header_hash;
};

// A fastmem fallback a region's sites call (resolved to this process's prelude routine on load).
struct FmClass {
    u8 kind, ordered;
    u16 bitsize;
    u8 vaddr_idx, value_idx, pad[2];
};
static_assert(sizeof(FmClass) == 8);

// The size of the tables that a process uses, 0 when the counts cannot be right. Each is bounded first so that the sum
// cannot wrap.
u64 TablesSize(const RegionHeader& hdr, u64 file_size) {
    constexpr u64 kMaxCount = u64{1} << 32;
    if (hdr.n_blocks == 0 || hdr.n_blocks > kMaxCount || hdr.n_links > kMaxCount || hdr.n_fm_classes > FastmemTable::kLoadedResume ||
        hdr.n_fastmem > kMaxCount || hdr.n_markers > kMaxCount || hdr.n_restarts > kMaxCount || hdr.pool_used > kMaxCount || hdr.n_open_links > kMaxCount) {
        return 0;
    }
    const u64 size = hdr.n_blocks * sizeof(A64EmitX64::RegionBlock) + hdr.n_links * sizeof(A64EmitX64::RegionLink) + hdr.n_fm_classes * sizeof(FmClass) +
                     hdr.n_fastmem * sizeof(FastmemTable::StaticEntry) + hdr.n_markers * sizeof(A64EmitX64::LoadedMarker) +
                     hdr.n_restarts * sizeof(A64EmitX64::LoadedRestart) + hdr.n_blocks * sizeof(u32);
    if (hdr.code_file_off % kPage != 0 || hdr.code_file_off < sizeof hdr + size + hdr.pool_used + hdr.n_open_links * sizeof(A64EmitX64::RegionLink) ||
        hdr.code_size == 0 || hdr.code_size > 0xFFFFFFFFu || hdr.code_file_off > file_size || hdr.code_size != file_size - hdr.code_file_off ||
        hdr.guest_lo >= hdr.guest_hi || hdr.max_guest_bytes == 0 || hdr.max_guest_bytes > 0xFFFFFFFFu) {
        return 0;
    }
    return size;
}

// Reads the header of the region file at offset of fd. Returns the size of its tables, 0 when it is not one for this key,
// build and host.
u64 ReadRegionHeader(int fd, u64 offset, const u8 key[16], u64 build_id, RegionHeader& hdr) {
    struct stat st;
    if (offset % kPage != 0 || fstat(fd, &st) != 0 || static_cast<u64>(st.st_size) < offset || static_cast<u64>(st.st_size) - offset < sizeof hdr ||
        pread(fd, &hdr, sizeof hdr, static_cast<off_t>(offset)) != static_cast<ssize_t>(sizeof hdr) ||
        std::memcmp(hdr.magic, kRegionMagic, 8) != 0 || std::memcmp(hdr.key, key, 16) != 0 || hdr.build_id != build_id ||
        hdr.host_features != static_cast<u64>(GetHostFeatures()) ||
        hdr.header_hash != Hash(reinterpret_cast<const u8*>(&hdr), offsetof(RegionHeader, header_hash))) {
        return 0;
    }
    return TablesSize(hdr, static_cast<u64>(st.st_size) - offset);
}

// Anonymous reserved memory again in place of a file's pages
void ReserveAgain(u64 base, u64 size) {
    mmap(reinterpret_cast<void*>(base), size, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
}

static_assert(sizeof(A64EmitX64::RegionBlock) == 24 && sizeof(A64EmitX64::RegionLink) == 16);
static_assert(sizeof(FastmemTable::StaticEntry) == 8);

}  // namespace

const A64EmitX64::LoadedRegion* A64EmitX64::RegionAt(u64 rip) const {
    if (loaded_regions.empty()) {
        return nullptr;
    }
    auto it = std::upper_bound(loaded_regions.begin(), loaded_regions.end(), rip, [](u64 r, const LoadedRegion& x) { return r < x.base; });
    if (it == loaded_regions.begin()) {
        return nullptr;
    }
    --it;
    return rip - it->base < it->size ? &*it : nullptr;
}

A64EmitX64::LoadedRegion* A64EmitX64::RegionForGuest(u64 pc) {
    auto it = std::upper_bound(regions_by_guest.begin(), regions_by_guest.end(), pc, [](u64 v, const std::pair<u64, size_t>& x) { return v < x.first; });
    if (it == regions_by_guest.begin()) {
        return nullptr;
    }
    LoadedRegion& r = loaded_regions[std::prev(it)->second];
    return pc < r.guest_hi ? &r : nullptr;
}

void A64EmitX64::UnloadImageRegions() {
    for (auto& r : loaded_regions) {
        ReserveAgain(r.base, r.mapped);
        munmap(r.tables, r.tables_size);
    }
    loaded_regions.clear();
    regions_by_guest.clear();
    region_blocks_armed = false;
}

bool A64EmitX64::BeginImageRegion(u64 region_off, u64 region_size, u64 pool_off, u64 pool_size) {
    std::unique_lock lock{shared_mutex};
    u8* const area = code.ImageAreaBase();
    auto& pool = code.GetConstantPool();
    const u64 pool_total = code.GetConstantPoolTotalBytes();
    if (!area || !image_slots || image_region_begin || region_off % kPage != 0 || region_size < (u64{4} << 20) ||
        region_off > code.ImageAreaSize() || region_size > code.ImageAreaSize() - region_off || pool_off % 16 != 0 ||
        pool_size % 16 != 0 || pool_size == 0 || pool_off < pool.SliceBase() || pool_off > pool_total || pool_size > pool_total - pool_off) {
        return false;
    }
    ClearCache();
    image_region_begin = area + region_off;
    image_region_pool_off = pool_off;
    code.SetImageLimit(image_region_begin + region_size);
    code.SetCodePtr(image_region_begin);
    code.ResetCold();
    pool.BeginSlice(pool_off, pool_size);
    return true;
}

u64 A64EmitX64::ImageRegionUsed() const {
    return image_region_begin ? static_cast<u64>(code.getCurr<const u8*>() - image_region_begin) : 0;
}

void A64EmitX64::EndImageRegion() {
    std::unique_lock lock{shared_mutex};
    if (!image_region_begin) {
        return;
    }
    code.GetConstantPool().EndSlice();
    ClearCache();
    code.SetImageLimit(code.ImageAreaBase() + code.ImageAreaSize());
    code.ClearCache();
    if (image_region_mapped) {
        ReserveAgain(reinterpret_cast<u64>(image_region_begin), image_region_mapped);
        image_region_mapped = 0;
    }
    image_region_begin = nullptr;
}

std::optional<std::vector<u64>> A64EmitX64::RegionCallbacks(int fd, u64 offset, size_t n) const {
    std::vector<FmClass> classes(n);
    if (n && pread(fd, classes.data(), n * sizeof(FmClass), static_cast<off_t>(offset)) != static_cast<ssize_t>(n * sizeof(FmClass))) {
        return std::nullopt;
    }
    std::vector<u64> callbacks;
    callbacks.reserve(n);
    for (const auto& k : classes) {
        if (k.kind > kFallbackExclusiveWrite) {
            return std::nullopt;
        }
        const auto& map = k.kind == kFallbackRead ? read_fallbacks : k.kind == kFallbackWrite ? write_fallbacks : exclusive_write_fallbacks;
        const auto it = map.find(std::make_tuple(k.ordered != 0, static_cast<size_t>(k.bitsize), static_cast<int>(k.vaddr_idx), static_cast<int>(k.value_idx)));
        if (it == map.end()) {
            return std::nullopt;
        }
        callbacks.push_back(reinterpret_cast<u64>(it->second));
    }
    return callbacks;
}

size_t A64EmitX64::ExtendImageRegion(int fd, u64 offset, const u8 key[16], u64 build_id) {
    RegionHeader hdr;
    const u64 tables_size = code.HostCallStack() && image_slots ? ReadRegionHeader(fd, offset, key, build_id, hdr) : 0;
    if (!tables_size) {
        return 0;
    }
    std::unique_lock lock{shared_mutex};
    const u8* const area = code.ImageAreaBase();
    const u64 begin_u = reinterpret_cast<u64>(code.GetCodeBegin());
    const u64 mapped = (hdr.code_size + kPage - 1) & ~(kPage - 1);
    if (!image_region_begin || code.getCurr<const u8*>() != image_region_begin || !block_descriptors.empty() ||
        hdr.prelude_size != begin_u - reinterpret_cast<u64>(code.getCode()) || hdr.layout_hash != PreludeLayoutHash() ||
        hdr.image_distance != begin_u - reinterpret_cast<u64>(area) || hdr.region_off != static_cast<u64>(image_region_begin - area) ||
        hdr.pool_off != image_region_pool_off || mapped > code.SpaceRemaining()) {
        return 0;
    }
    const auto callbacks = RegionCallbacks(fd, offset + sizeof hdr + hdr.n_blocks * sizeof(RegionBlock) + hdr.n_links * sizeof(RegionLink), static_cast<size_t>(hdr.n_fm_classes));
    if (!callbacks) {
        return 0;
    }
    const size_t map_size = static_cast<size_t>(hdr.code_file_off);
    void* const tables = mmap(nullptr, map_size, PROT_READ, MAP_PRIVATE, fd, static_cast<off_t>(offset));
    if (tables == MAP_FAILED) {
        return 0;
    }
    SCOPE_EXIT {
        munmap(tables, map_size);
    };
    const u8* p = static_cast<const u8*>(tables) + sizeof hdr;
    const auto take = [&p]<typename T>(const T*& first, u64 n) {
        first = reinterpret_cast<const T*>(p);
        p += n * sizeof(T);
    };
    const RegionBlock* blocks;
    const RegionLink *links, *open_links;
    const FmClass* classes;
    const FastmemTable::StaticEntry* fastmem;
    const LoadedMarker* markers;
    const LoadedRestart* restarts;
    const u32* by_offset;
    const u8* constants;
    take(blocks, hdr.n_blocks);
    take(links, hdr.n_links);
    take(classes, hdr.n_fm_classes);
    take(fastmem, hdr.n_fastmem);
    take(markers, hdr.n_markers);
    take(restarts, hdr.n_restarts);
    take(by_offset, hdr.n_blocks);
    take(constants, hdr.pool_used);
    take(open_links, hdr.n_open_links);
    // What a table names has to be in the code: links are written to, and the next file has copies of the blocks.
    const auto outside = [&](u64 off, u64 size) { return off > hdr.code_size || size > hdr.code_size - off; };
    const auto bad_link = [&](const RegionLink& l) { return outside(l.site_off, 4) || outside(static_cast<u64>(s64{l.site_off} + l.stub), 1); };
    if (std::any_of(blocks, blocks + hdr.n_blocks, [&](const auto& b) { return outside(b.off, b.size); }) ||
        std::any_of(links, links + hdr.n_links, bad_link) || std::any_of(open_links, open_links + hdr.n_open_links, bad_link) ||
        std::any_of(fastmem, fastmem + hdr.n_fastmem, [&](const auto& e) { return outside(e.off, e.delta) || (e.cb != FastmemTable::kLoadedResume && e.cb >= callbacks->size()); }) ||
        std::any_of(markers, markers + hdr.n_markers, [&](const auto& m) { return outside(m.site_off, 1); }) ||
        std::any_of(restarts, restarts + hdr.n_restarts, [&](const auto& r) { return outside(r.site_off, 1); })) {
        return 0;
    }
    code.EnableWriting();
    SCOPE_EXIT {
        code.DisableWriting();
    };
    if (!code.GetConstantPool().ContinueSlice(constants, static_cast<size_t>(hdr.pool_used))) {
        return 0;
    }
    const u64 base = reinterpret_cast<u64>(image_region_begin);
    image_region_mapped = mapped;
    if (mmap(reinterpret_cast<void*>(base), static_cast<size_t>(mapped), PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_FIXED, fd,
             static_cast<off_t>(offset + hdr.code_file_off)) == MAP_FAILED) {
        ReserveAgain(base, mapped);
        image_region_mapped = 0;
        return 0;
    }
    for (const RegionBlock* b = blocks; b != blocks + hdr.n_blocks; ++b) {
        block_descriptors.insert({IR::LocationDescriptor{b->desc}, BlockDescriptor{reinterpret_cast<CodePtr>(base + b->off), b->size, 1, b->guest_bytes, b->writes_flags_first}});
    }
    for (const RegionLink* l = links; l != links + hdr.n_links; ++l) {
        patch_information.Add(IR::LocationDescriptor{l->target}, PatchInformation::REL32, reinterpret_cast<CodePtr>(base + l->site_off), l->stub);
    }
    for (const RegionLink* l = open_links; l != open_links + hdr.n_open_links; ++l) {
        patch_information.Add(IR::LocationDescriptor{l->target}, PatchInformation::REL32, reinterpret_cast<CodePtr>(base + l->site_off), l->stub);
    }
    for (const auto* e = fastmem; e != fastmem + hdr.n_fastmem; ++e) {
        const u64 fault = base + e->off, resume = fault + e->delta;
        fastmem_patch_info.emplace(fault, FastmemPatchInfo{resume, e->cb == FastmemTable::kLoadedResume ? resume : (*callbacks)[e->cb]});
    }
    for (const LoadedMarker* m = markers; m != markers + hdr.n_markers; ++m) {
        fastmem_recompile_markers.Append(base + m->site_off, {m->block_desc, m->inst});
    }
    for (const LoadedRestart* r = restarts; r != restarts + hdr.n_restarts; ++r) {
        atomic_restart_sites.emplace(base + r->site_off, std::make_pair(IR::LocationDescriptor{r->block_desc}, IR::LocationDescriptor{r->instruction_desc}));
    }
    code.SetCodePtr(reinterpret_cast<CodePtr>(base + hdr.code_size));
    code.ResetCold();
    return static_cast<size_t>(hdr.n_blocks);
}

size_t A64EmitX64::SaveImageRegion(std::FILE* f, const u8 key[16], u64 build_id) {
    if (!code.HostCallStack() || !image_slots) {
        return 0;
    }
    RegionHeader hdr{};
    std::vector<std::pair<u32, u32>> parts;  // of the code, as [from, to): what is between them is not saved
    std::unique_lock lock{shared_mutex};
    const u8* const lo = image_region_begin;
    {
        const u8* const hi = code.getCurr<const u8*>();
        if (!lo || hi <= lo || !code.InImageArea(hi - 1)) {
            return 0;
        }
        const u64 lo_u = reinterpret_cast<u64>(lo);
        const u64 size = static_cast<u64>(hi - lo);

        struct Candidate {
            u64 desc;
            u32 off, size, guest_bytes, writes_flags_first;
            bool keep;
        };
        std::vector<Candidate> cands;
        for (const auto& [loc, bd] : block_descriptors) {
            const u64 ep = reinterpret_cast<u64>(bd.entrypoint);
            if (!bd.persistable || ep < lo_u || ep + bd.size > lo_u + size) {
                continue;
            }
            cands.push_back({loc.Value(), static_cast<u32>(ep - lo_u), bd.size, std::max<u32>(bd.guest_bytes, 4), bd.writes_flags_first, true});
        }
        if (cands.empty()) {
            return 0;
        }
        std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) { return a.off < b.off; });
        const auto find = [&cands](u64 off, u64 len) -> ptrdiff_t {
            const auto it = std::upper_bound(cands.begin(), cands.end(), off, [](u64 o, const Candidate& c) { return o < c.off; });
            if (it == cands.begin()) {
                return -1;
            }
            const auto& c = *std::prev(it);
            return off + len <= u64(c.off) + c.size ? std::prev(it) - cands.begin() : -1;
        };
        const auto in_region = [&](u64 a, u64 len) { return a >= lo_u && a + len <= lo_u + size; };

        // A block that still holds an absolute host address cannot be mapped into another process as it is.
        for (const auto& [at, kind] : image_relocs) {
            if (in_region(at, 8)) {
                if (const ptrdiff_t c = find(at - lo_u, 8); c >= 0) {
                    cands[static_cast<size_t>(c)].keep = false;
                }
            }
        }

        tsl::robin_map<u64, std::pair<u8, std::tuple<bool, size_t, int, int>>> by_callback;
        for (u8 kind = 0; kind < 3; kind++) {
            const auto& map = kind == 0 ? read_fallbacks : kind == 1 ? write_fallbacks : exclusive_write_fallbacks;
            for (const auto& [k, fn] : map) {
                by_callback.emplace(reinterpret_cast<u64>(fn), std::make_pair(kind, k));
            }
        }
        std::vector<FmClass> classes;
        tsl::robin_map<u64, u16> class_of;  // callback -> index into classes
        std::vector<std::pair<u32, FastmemTable::StaticEntry>> fm_sites;
        fastmem_patch_info.ForEach([&](u64 rip, const FastmemPatchInfo& info) {
            if (!in_region(rip, 1)) {
                return;
            }
            const ptrdiff_t c = find(rip - lo_u, 1);
            if (c < 0) {
                return;
            }
            auto& cand = cands[static_cast<size_t>(c)];
            if (info.resume_rip < rip || info.resume_rip - rip > 0xFFFFu || info.resume_rip > lo_u + cand.off + cand.size) {
                cand.keep = false;
                return;
            }
            FastmemTable::StaticEntry e{static_cast<u32>(rip - lo_u), static_cast<u16>(info.resume_rip - rip), FastmemTable::kLoadedResume};
            if (const auto known = class_of.find(info.callback); known != class_of.end()) {
                e.cb = known->second;
            } else if (const auto it = by_callback.find(info.callback); it != by_callback.end() && classes.size() < FastmemTable::kLoadedResume) {
                FmClass k{};
                k.kind = it->second.first;
                k.ordered = std::get<0>(it->second.second);
                k.bitsize = static_cast<u16>(std::get<1>(it->second.second));
                k.vaddr_idx = static_cast<u8>(std::get<2>(it->second.second));
                k.value_idx = static_cast<u8>(std::get<3>(it->second.second));
                e.cb = static_cast<u16>(classes.size());
                class_of.emplace(info.callback, e.cb);
                classes.push_back(k);
            } else if (!(info.callback == info.resume_rip && FindAtomicRestart(rip))) {
                cand.keep = false;
                return;
            }
            fm_sites.push_back({static_cast<u32>(c), e});
        });
        std::vector<std::pair<u32, LoadedMarker>> marker_sites;
        fastmem_recompile_markers.ForEach([&](u64 rip, RecompileMarkerTable::Marker marker) {
            if (in_region(rip, 1)) {
                if (const ptrdiff_t c = find(rip - lo_u, 1); c >= 0) {
                    marker_sites.push_back({static_cast<u32>(c), LoadedMarker{static_cast<u32>(rip - lo_u), marker.inst, marker.block}});
                }
            }
        });
        std::vector<std::pair<u32, LoadedRestart>> restart_sites;
        for (const auto& [rip, r] : atomic_restart_sites) {
            if (in_region(rip, 1)) {
                if (const ptrdiff_t c = find(rip - lo_u, 1); c >= 0) {
                    restart_sites.push_back({static_cast<u32>(c), LoadedRestart{static_cast<u32>(rip - lo_u), 0, r.first.Value(), r.second.Value()}});
                }
            }
        }
        std::vector<std::pair<u32, RegionLink>> links;
        patch_information.ForEach([&](u64 target, PatchInformation::Kind kind, CodePtr site, s32 stub) {
            const u64 sa = reinterpret_cast<u64>(site);
            if (kind != PatchInformation::REL32 || !in_region(sa, 4)) {
                return;
            }
            if (const ptrdiff_t c = find(sa - lo_u, 4); c >= 0) {
                links.push_back({static_cast<u32>(c), RegionLink{target, static_cast<u32>(sa - lo_u), stub}});
            }
        });

        const auto kept = [&cands](u32 c) { return cands[c].keep; };
        std::vector<RegionBlock> blocks;
        u64 guest_lo = ~u64{0}, guest_hi = 0, max_guest = 0;
        for (const auto& c : cands) {
            if (c.keep) {
                parts.emplace_back(c.off, c.off + c.size);
                blocks.push_back(RegionBlock{c.desc, c.off, c.size, c.guest_bytes, c.writes_flags_first});
                const u64 pc = A64::LocationDescriptor{IR::LocationDescriptor{c.desc}}.PC();
                guest_lo = std::min(guest_lo, pc);
                guest_hi = std::max(guest_hi, pc + c.guest_bytes);
                max_guest = std::max<u64>(max_guest, c.guest_bytes);
            }
        }
        if (blocks.empty()) {
            return 0;
        }
        // and what the blocks have in the pages for rarely run code
        for (const auto& [c, l] : links) {
            if (kept(c)) {
                const auto [from, to] = ColdCode(lo + l.site_off + l.stub);
                parts.emplace_back(static_cast<u32>(from - lo), static_cast<u32>(to - lo));
            }
        }
        // Jumps between the blocks are finished here. The others go to their stubs, in every process.
        tsl::robin_map<u64, const Candidate*> targets;
        for (const auto& c : cands) {
            if (c.keep) {
                targets.emplace(c.desc, &c);
            }
        }
        std::vector<RegionLink> out_links, open_links;
        code.EnableWriting();
        for (const auto& [c, l] : links) {
            if (!kept(c)) {
                continue;
            }
            const CodePtr link = lo + l.site_off;
            const auto to = targets.find(l.target & ~kWithoutFlags);
            if (to == targets.end() || ((l.target & kWithoutFlags) != 0 && !to->second->writes_flags_first)) {
                WriteRel32(link, nullptr, l.stub);
                open_links.push_back(l);
                continue;
            }
            WriteRel32(link, lo + to->second->off, l.stub);
            out_links.push_back(l);
        }
        code.DisableWriting();
        // Large, and done with: what follows needs room for the tables.
        const auto release = [](auto& v) { std::decay_t<decltype(v)>{}.swap(v); };
        release(links);
        release(targets);
        const auto by_pc = [](const RegionBlock& a, const RegionBlock& b) {
            const u64 pa = A64::LocationDescriptor{IR::LocationDescriptor{a.desc}}.PC();
            const u64 pb = A64::LocationDescriptor{IR::LocationDescriptor{b.desc}}.PC();
            return pa != pb ? pa < pb : a.desc < b.desc;
        };
        std::sort(blocks.begin(), blocks.end(), by_pc);
        std::vector<u32> by_offset(blocks.size());
        std::iota(by_offset.begin(), by_offset.end(), 0);
        std::sort(by_offset.begin(), by_offset.end(), [&](u32 a, u32 b) { return blocks[a].off < blocks[b].off; });
        for (auto* const l : {&out_links, &open_links}) {
            std::sort(l->begin(), l->end(), [](const RegionLink& a, const RegionLink& b) { return a.target != b.target ? a.target < b.target : a.site_off < b.site_off; });
        }
        std::vector<FastmemTable::StaticEntry> fms;
        for (const auto& [c, e] : fm_sites) {
            if (kept(c)) {
                fms.push_back(e);
            }
        }
        release(fm_sites);
        std::sort(fms.begin(), fms.end(), [](const FastmemTable::StaticEntry& a, const FastmemTable::StaticEntry& b) { return a.off < b.off; });
        std::vector<LoadedMarker> markers;
        for (const auto& [c, m] : marker_sites) {
            if (kept(c)) {
                markers.push_back(m);
            }
        }
        release(marker_sites);
        std::sort(markers.begin(), markers.end(), [](const LoadedMarker& a, const LoadedMarker& b) { return a.site_off < b.site_off; });
        std::vector<LoadedRestart> restarts;
        for (const auto& [c, r] : restart_sites) {
            if (kept(c)) {
                restarts.push_back(r);
            }
        }
        std::sort(restarts.begin(), restarts.end(), [](const LoadedRestart& a, const LoadedRestart& b) { return a.site_off < b.site_off; });

        const size_t pool_used = code.GetConstantPool().SliceUsed();
        const std::pair<const void*, size_t> tables[] = {
            {blocks.data(), blocks.size() * sizeof(RegionBlock)},
            {out_links.data(), out_links.size() * sizeof(RegionLink)},
            {classes.data(), classes.size() * sizeof(FmClass)},
            {fms.data(), fms.size() * sizeof(FastmemTable::StaticEntry)},
            {markers.data(), markers.size() * sizeof(LoadedMarker)},
            {restarts.data(), restarts.size() * sizeof(LoadedRestart)},
            {by_offset.data(), by_offset.size() * sizeof(u32)},
            {code.GetConstantPoolData() + image_region_pool_off, pool_used},
            {open_links.data(), open_links.size() * sizeof(RegionLink)},
        };
        const u64 tables_size = std::accumulate(std::begin(tables), std::end(tables), u64{0}, [](u64 sum, const auto& table) { return sum + table.second; });

        std::memcpy(hdr.magic, kRegionMagic, 8);
        std::memcpy(hdr.key, key, 16);
        hdr.build_id = build_id;
        hdr.host_features = static_cast<u64>(GetHostFeatures());
        hdr.prelude_size = reinterpret_cast<u64>(code.GetCodeBegin()) - reinterpret_cast<u64>(code.getCode());
        hdr.layout_hash = PreludeLayoutHash();
        hdr.image_distance = reinterpret_cast<u64>(code.GetCodeBegin()) - reinterpret_cast<u64>(code.ImageAreaBase());
        hdr.region_off = lo_u - reinterpret_cast<u64>(code.ImageAreaBase());
        hdr.code_size = size;
        hdr.code_file_off = (sizeof hdr + tables_size + kPage - 1) & ~(kPage - 1);
        hdr.pool_off = image_region_pool_off;
        hdr.pool_used = pool_used;
        hdr.guest_lo = guest_lo;
        hdr.guest_hi = guest_hi;
        hdr.max_guest_bytes = max_guest;
        hdr.n_blocks = blocks.size();
        hdr.n_links = out_links.size();
        hdr.n_fm_classes = classes.size();
        hdr.n_fastmem = fms.size();
        hdr.n_markers = markers.size();
        hdr.n_restarts = restarts.size();
        hdr.n_open_links = open_links.size();
        hdr.header_hash = Hash(reinterpret_cast<const u8*>(&hdr), offsetof(RegionHeader, header_hash));
        const std::vector<u8> padding(static_cast<size_t>(hdr.code_file_off - sizeof hdr - tables_size));
        const auto write = [f](const void* data, size_t size) { return size == 0 || std::fwrite(data, 1, size, f) == size; };
        if (!write(&hdr, sizeof hdr) || !std::all_of(std::begin(tables), std::end(tables), [&](const auto& table) { return write(table.first, table.second); }) ||
            !write(padding.data(), padding.size())) {
            return 0;
        }
    }
    std::sort(parts.begin(), parts.end());
    std::vector<u8> piece;
    for (u64 at = 0, next = 0; at < hdr.code_size; at += piece.size()) {
        piece.assign(static_cast<size_t>(std::min<u64>(u64{1} << 20, hdr.code_size - at)), 0xCC);
        const u64 end = at + piece.size();
        for (u64 i = next; i < parts.size() && parts[i].first < end; i++) {
            const u64 from = std::max<u64>(parts[i].first, at), to = std::min<u64>(parts[i].second, end);
            if (from < to) {
                std::memcpy(piece.data() + (from - at), lo + from, static_cast<size_t>(to - from));
            }
            next += i == next && parts[i].second <= end;
        }
        if (std::fwrite(piece.data(), 1, piece.size(), f) != piece.size()) {
            return 0;
        }
    }
    return static_cast<size_t>(hdr.code_file_off + hdr.code_size);
}

size_t A64EmitX64::CountInImageRegion(int fd, u64 offset, const u8 key[16], u64 build_id, const std::vector<u64>& descriptors) {
    RegionHeader hdr;
    const u64 tables_size = ReadRegionHeader(fd, offset, key, build_id, hdr);
    if (!tables_size) {
        return 0;
    }
    const size_t map_size = static_cast<size_t>(sizeof hdr + tables_size);
    void* const tables = mmap(nullptr, map_size, PROT_READ, MAP_PRIVATE, fd, static_cast<off_t>(offset));
    if (tables == MAP_FAILED) {
        return 0;
    }
    const RegionBlock* b = reinterpret_cast<const RegionBlock*>(static_cast<const u8*>(tables) + sizeof hdr);
    const RegionBlock* const end = b + hdr.n_blocks;
    size_t n = 0;
    for (const u64 desc : descriptors) {
        const u64 pc = RegionPC({desc});
        b = std::lower_bound(b, end, pc, [](const RegionBlock& x, u64 v) { return RegionPC(x) < v; });
        for (const RegionBlock* same = b; same != end && RegionPC(*same) == pc; ++same) {
            if (same->desc == desc) {
                ++n;
                break;
            }
        }
    }
    munmap(tables, map_size);
    return n;
}

size_t A64EmitX64::LoadImageRegion(int fd, u64 offset, const u8 key[16], u64 build_id) {
    RegionHeader hdr;
    const u64 tables_size = code.HostCallStack() && image_slots ? ReadRegionHeader(fd, offset, key, build_id, hdr) : 0;
    if (!tables_size) {
        return 0;
    }

    std::unique_lock lock{shared_mutex};
    u8* const area = code.ImageAreaBase();
    const u64 begin_u = reinterpret_cast<u64>(code.GetCodeBegin());
    auto& pool = code.GetConstantPool();
    const u64 pool_total = code.GetConstantPoolTotalBytes();
    const u64 mapped = (hdr.code_size + kPage - 1) & ~(kPage - 1);
    if (!area || image_region_begin || hdr.prelude_size != begin_u - reinterpret_cast<u64>(code.getCode()) ||
        hdr.layout_hash != PreludeLayoutHash() || hdr.image_distance != begin_u - reinterpret_cast<u64>(area) ||
        hdr.region_off % kPage != 0 || hdr.region_off > code.ImageAreaSize() || mapped > code.ImageAreaSize() - hdr.region_off ||
        hdr.pool_off % 16 != 0 || hdr.pool_off < pool.SliceBase() || hdr.pool_off > pool_total || hdr.pool_used > pool_total - hdr.pool_off) {
        return 0;
    }
    const u64 base = reinterpret_cast<u64>(area) + hdr.region_off;
    for (const auto& r : loaded_regions) {
        if ((base < r.base + r.mapped && r.base < base + mapped) ||
            (hdr.pool_used && hdr.pool_off < r.pool_off + r.pool_size && r.pool_off < hdr.pool_off + hdr.pool_used) ||
            (hdr.guest_lo < r.guest_hi && r.guest_lo < hdr.guest_hi)) {
            return 0;  // another region holds this place or this code (or this region again)
        }
    }
    // The fastmem fallbacks the sites call, in this process.
    auto callbacks = RegionCallbacks(fd, offset + sizeof hdr + hdr.n_blocks * sizeof(RegionBlock) + hdr.n_links * sizeof(RegionLink), static_cast<size_t>(hdr.n_fm_classes));
    if (!callbacks) {
        return 0;
    }
    std::vector<u8> pool_bytes(static_cast<size_t>(hdr.pool_used));
    if (!pool_bytes.empty() && pread(fd, pool_bytes.data(), pool_bytes.size(), static_cast<off_t>(offset + sizeof hdr + tables_size)) != static_cast<ssize_t>(pool_bytes.size())) {
        return 0;
    }
    const size_t map_size = static_cast<size_t>(hdr.code_file_off);
    void* const tables = mmap(nullptr, map_size, PROT_READ, MAP_PRIVATE, fd, static_cast<off_t>(offset));
    if (tables == MAP_FAILED) {
        return 0;
    }
    // The code replaces the reserved memory at its place in the image area (writable: a jump to a block that is dropped is written).
    void* const at = mmap(reinterpret_cast<void*>(base), static_cast<size_t>(mapped), PROT_READ | PROT_WRITE | PROT_EXEC,
                          MAP_PRIVATE | MAP_FIXED, fd, static_cast<off_t>(offset + hdr.code_file_off));
    if (at == MAP_FAILED) {
        munmap(tables, map_size);
        mmap(reinterpret_cast<void*>(base), static_cast<size_t>(mapped), PROT_READ | PROT_WRITE | PROT_EXEC,
             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
        return 0;
    }
    if (!pool_bytes.empty()) {
        code.EnableWriting();
        pool.RestoreSlice(static_cast<size_t>(hdr.pool_off), pool_bytes.data(), pool_bytes.size());
        code.DisableWriting();
    }

    const u8* t = static_cast<const u8*>(tables) + sizeof hdr;
    LoadedRegion region{};
    region.base = base;
    region.size = hdr.code_size;
    region.mapped = mapped;
    region.pool_off = hdr.pool_off;
    region.pool_size = hdr.pool_used;
    region.guest_lo = hdr.guest_lo;
    region.guest_hi = hdr.guest_hi;
    region.max_guest_bytes = static_cast<u32>(hdr.max_guest_bytes);
    region.blocks = reinterpret_cast<const RegionBlock*>(t);
    region.n_blocks = static_cast<size_t>(hdr.n_blocks);
    t += hdr.n_blocks * sizeof(RegionBlock);
    region.links = reinterpret_cast<const RegionLink*>(t);
    region.n_links = static_cast<size_t>(hdr.n_links);
    t += hdr.n_links * sizeof(RegionLink) + hdr.n_fm_classes * sizeof(FmClass);
    const auto* fm = reinterpret_cast<const FastmemTable::StaticEntry*>(t);
    t += hdr.n_fastmem * sizeof(FastmemTable::StaticEntry);
    region.markers = reinterpret_cast<const LoadedMarker*>(t);
    region.n_markers = static_cast<size_t>(hdr.n_markers);
    t += hdr.n_markers * sizeof(LoadedMarker);
    region.restarts = reinterpret_cast<const LoadedRestart*>(t);
    region.n_restarts = static_cast<size_t>(hdr.n_restarts);
    t += hdr.n_restarts * sizeof(LoadedRestart);
    region.by_offset = reinterpret_cast<const u32*>(t);
    region.dropped.assign((region.n_blocks + 63) / 64, 0);
    region.closed.assign((region.n_blocks + 63) / 64, 0);
    region.armed = std::make_unique<ArmedRanges>();
    region.tables = tables;
    region.tables_size = map_size;
    fastmem_patch_info.AddRegion(base, hdr.code_size, fm, static_cast<size_t>(hdr.n_fastmem), std::move(*callbacks));

    const auto pos = std::upper_bound(loaded_regions.begin(), loaded_regions.end(), base, [](u64 b, const LoadedRegion& x) { return b < x.base; });
    loaded_regions.insert(pos, std::move(region));
    regions_by_guest.clear();
    for (size_t i = 0; i < loaded_regions.size(); i++) {
        regions_by_guest.emplace_back(loaded_regions[i].guest_lo, i);
    }
    std::sort(regions_by_guest.begin(), regions_by_guest.end());
    PublishCachedIndex();
    return static_cast<size_t>(hdr.n_blocks);
}

}  // namespace Dynarmic::Backend::X64
