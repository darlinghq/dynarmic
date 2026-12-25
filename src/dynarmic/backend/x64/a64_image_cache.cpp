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

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

#include <mcl/scope_exit.hpp>

#include "dynarmic/backend/x64/a64_emit_x64.h"
#include "dynarmic/backend/x64/block_of_code.h"

namespace Dynarmic::Backend::X64 {

namespace {

// 02: a block's guest code may start below its PC (FileBlock::guest_before, superblocks)
constexpr char kMagic[8] = {'A', '6', '4', 'I', 'M', 'G', '0', '2'};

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
    u64 n_blocks, n_relocs, n_fastmem, n_links, n_markers, n_restarts;
    u64 payload_hash;  // of everything after the header
    u64 header_hash;   // of the header up to this field
};

// A block translates guest code in [pc - guest_before, pc + guest_bytes); a change anywhere in it drops the block. For
// a superblock, which translates several ranges, that is the span that holds them all.
struct FileBlock {
    u64 desc;
    u32 off, size, guest_bytes, guest_before;
};
static_assert(sizeof(FileBlock) == 24);
u64 FilePC(const FileBlock& b) {
    return A64::LocationDescriptor{IR::LocationDescriptor{b.desc}}.PC();
}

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

struct FileLink {
    u64 target;
    u32 site_off;
    u8 kind, pad[3];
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
    add(terminal_handler_store_pc_return);
    add(code.GetReturnFromRunCodeAddress());
    add(code.GetForceReturnFromRunCodeAddress());
    add(UnlinkedRsbTarget());
    add(code.GetConstantPoolData());
    MixInto(h, code.GetConstantPoolTotalBytes());
    MixInto(h, fast_dispatch_table_size);
    return h;
}

void A64EmitX64::ClearImageCache() {
    cached_blocks.clear();
    cached_blocks.shrink_to_fit();
    cached_links.clear();
    cached_links.shrink_to_fit();
    cached_max_guest_bytes = 0;
    cached_max_guest_before = 0;
    cached_armed = 0;
    image_cache_growth = 0;
}

void A64EmitX64::DiscardCachedRange(u64 lo, u64 hi) {
    DropCachedBlocks(lo, hi, false);
}

void A64EmitX64::DropCachedBlocks(u64 lo, u64 hi, bool armed_only) {
    if (cached_blocks.empty() || lo >= hi) {
        return;
    }
    // A block [pc - guest_before, pc + guest_bytes) overlaps [lo, hi) when pc - guest_before < hi and
    // pc + guest_bytes > lo.
    const u64 from = lo > cached_max_guest_bytes ? lo - cached_max_guest_bytes : 0;
    const u64 to = hi + cached_max_guest_before < hi ? ~u64{0} : hi + cached_max_guest_before;
    auto it = std::lower_bound(cached_blocks.begin(), cached_blocks.end(), from, [](const CachedBlock& b, u64 pc) { return CachedPC(b) < pc; });
    for (; it != cached_blocks.end() && CachedPC(*it) < to; ++it) {
        if (CachedPC(*it) + it->guest_bytes <= lo || CachedPC(*it) - it->guest_before >= hi) {
            continue;
        }
        if (it->state == CachedBlock::Armed) {
            it->state = CachedBlock::Dropped;
            cached_armed--;
        } else if (it->state == CachedBlock::Pending && !armed_only) {
            it->state = CachedBlock::Dropped;
        }
    }
}

size_t A64EmitX64::SaveImageCache(std::FILE* f, const u8 key[16], u64 build_id, const std::vector<std::pair<u64, u64>>& ranges) {
    if (!atomic_patch_sites) {
        return 0;  // link sites can only be written out unlinked when they are the shared kind
    }
    const auto in_ranges = [&ranges](u64 pc) {
        const auto it = std::upper_bound(ranges.begin(), ranges.end(), pc, [](u64 v, const std::pair<u64, u64>& r) { return v < r.first; });
        return it != ranges.begin() && pc < std::prev(it)->second;
    };

    struct Candidate {
        u64 desc;
        u32 off, size, guest_bytes, guest_before;
        bool keep;
    };
    std::vector<Candidate> cands;
    std::vector<FileFastmem> fms;
    std::vector<std::pair<u32, FileLink>> links;  // (candidate, link)
    std::vector<FileReloc> relocs;
    std::vector<FileMarker> markers;
    std::vector<FileRestart> restarts;
    std::vector<u8> slab, pool;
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
            if (!bd.persistable || ep < begin_u || ep + bd.size > begin_u + code_size || !in_ranges(pc) ||
                !in_ranges(pc - bd.guest_before) || !in_ranges(pc + std::max<u32>(bd.guest_bytes, 4) - 1)) {
                continue;
            }
            cands.push_back({loc.Value(), static_cast<u32>(ep - begin_u), bd.size, std::max<u32>(bd.guest_bytes, 4), bd.guest_before, true});
        }
        for (const auto& b : cached_blocks) {
            if ((b.state == CachedBlock::Pending || b.state == CachedBlock::Armed) && in_ranges(CachedPC(b)) &&
                !block_descriptors.count(IR::LocationDescriptor{b.desc})) {
                cands.push_back({b.desc, b.off, b.size, b.guest_bytes, b.guest_before, true});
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
        for (const auto& [rip, marker] : fastmem_recompile_markers) {
            if (rip < begin_u || rip >= begin_u + code_size) {
                continue;
            }
            if (const ptrdiff_t c = find(rip - begin_u, 1); c >= 0) {
                marker_sites.push_back({static_cast<u32>(c), FileMarker{static_cast<u32>(rip - begin_u), std::get<1>(marker), std::get<0>(marker).Value()}});
            }
        }
        for (const auto& m : loaded_markers) {
            const u64 rip = loaded_sites_base + m.site_off;
            if (rip < begin_u || rip >= begin_u + code_size || fastmem_recompile_markers.count(rip)) {
                continue;
            }
            if (const ptrdiff_t c = find(rip - begin_u, 1); c >= 0) {
                marker_sites.push_back({static_cast<u32>(c), FileMarker{static_cast<u32>(rip - begin_u), m.inst, m.block_desc}});
            }
        }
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
        patch_information.ForEach([&](u64 target, PatchInformation::Kind kind, CodePtr site) {
            const u64 sa = reinterpret_cast<u64>(site);
            const u64 len = kind == PatchInformation::MOV_RCX ? 10 : 8;
            if (sa < begin_u || sa + len > begin_u + code_size) {
                return;
            }
            if (const ptrdiff_t c = find(sa - begin_u, len); c >= 0) {
                links.push_back({static_cast<u32>(c), FileLink{target, static_cast<u32>(sa - begin_u), static_cast<u8>(kind), {}}});
            }
        });
        for (const auto& l : cached_links) {
            const u64 len = l.kind == PatchInformation::MOV_RCX ? 10 : 8;
            if (const ptrdiff_t c = find(l.site_off, len); c >= 0) {
                // a registered block's sites are in patch_information already (an activated block's too)
                if (!block_descriptors.count(IR::LocationDescriptor{cands[static_cast<size_t>(c)].desc})) {
                    links.push_back({static_cast<u32>(c), FileLink{l.target, l.site_off, l.kind, {}}});
                }
            }
        }

        const auto kept = [&cands](u32 c) { return cands[c].keep; };
        slab.assign(static_cast<size_t>(code_size), 0xCC);
        size_t n_blocks = 0;
        for (const auto& c : cands) {
            if (c.keep) {
                std::memcpy(slab.data() + c.off, begin + c.off, c.size);
                n_blocks++;
            }
        }
        if (!n_blocks) {
            return 0;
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
        // Every link site goes out unlinked: a jump site with the head that sends it to the dispatcher, an RSB push
        // (mov rcx, imm64) with the code pointer of an unlinked return.
        const u64 rsb_unlinked = reinterpret_cast<u64>(UnlinkedRsbTarget());
        const RelocKind rsb_kind = UnlinkedRsbTarget() == terminal_handler_fast_dispatch_hint ? RelocKind::TermFastDispatch : RelocKind::ReturnFromRun;
        std::vector<FileLink> out_links;
        for (const auto& [c, l] : links) {
            if (!kept(c)) {
                continue;
            }
            if (l.kind == PatchInformation::MOV_RCX) {
                std::memcpy(slab.data() + l.site_off + 2, &rsb_unlinked, 8);
                const u32 imm = l.site_off + 2;
                if (const auto it = reloc_at.find(imm); it != reloc_at.end()) {
                    relocs[it->second].kind = static_cast<u8>(rsb_kind);
                } else {
                    reloc_at.emplace(imm, relocs.size());
                    relocs.push_back(FileReloc{imm, static_cast<u8>(rsb_kind), {}});
                }
            } else {
                const u64 head = UnlinkedHead(IR::LocationDescriptor{l.target});
                std::memcpy(slab.data() + l.site_off, &head, 8);
            }
            out_links.push_back(l);
        }

        std::vector<FileBlock> blocks;
        for (const auto& c : cands) {
            if (c.keep) {
                blocks.push_back(FileBlock{c.desc, c.off, c.size, c.guest_bytes, c.guest_before});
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
        hdr.old_bases[static_cast<size_t>(RelocKind::FastDispatchTable)] = reinterpret_cast<u64>(fast_dispatch_table.data());
        hdr.old_bases[static_cast<size_t>(RelocKind::ObjcHitCounter)] = reinterpret_cast<u64>(conf.inline_objc_hit_counter);
        hdr.old_bases[static_cast<size_t>(RelocKind::ObjcMissCounter)] = reinterpret_cast<u64>(conf.inline_objc_miss_counter);
        hdr.old_bases[static_cast<size_t>(RelocKind::CallbackThis)] = reinterpret_cast<u64>(conf.callbacks);
        hdr.n_blocks = blocks.size();
        hdr.n_relocs = relocs.size();
        hdr.n_fastmem = fms.size();
        hdr.n_links = out_links.size();
        hdr.n_markers = markers.size();
        hdr.n_restarts = restarts.size();

        // The payload, in file order (the lock is no longer needed for it, but it is cheap compared to the write).
        std::vector<u8> payload;
        const auto put = [&payload](const void* p, size_t n) {
            payload.insert(payload.end(), static_cast<const u8*>(p), static_cast<const u8*>(p) + n);
        };
        payload.reserve(blocks.size() * sizeof(FileBlock) + slab.size() + pool.size() + (1 << 20));
        put(blocks.data(), blocks.size() * sizeof(FileBlock));
        put(relocs.data(), relocs.size() * sizeof(FileReloc));
        put(fms.data(), fms.size() * sizeof(FileFastmem));
        put(out_links.data(), out_links.size() * sizeof(FileLink));
        put(markers.data(), markers.size() * sizeof(FileMarker));
        put(restarts.data(), restarts.size() * sizeof(FileRestart));
        put(slab.data(), slab.size());
        put(pool.data(), pool.size());
        slab = std::move(payload);
    }

    hdr.payload_hash = Hash(slab.data(), slab.size());
    hdr.header_hash = Hash(reinterpret_cast<const u8*>(&hdr), offsetof(Header, header_hash));
    if (std::fwrite(&hdr, sizeof hdr, 1, f) != 1 || std::fwrite(slab.data(), 1, slab.size(), f) != slab.size()) {
        return 0;
    }
    return sizeof hdr + slab.size();
}

size_t A64EmitX64::LoadImageCache(const u8* data, size_t size, const u8 key[16], u64 build_id) {
    // One file per emitter: the loaded side tables are a single sorted array each.
    if (!atomic_patch_sites || size < sizeof(Header) || fastmem_patch_info.loaded_size() || !loaded_markers.empty() ||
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
    if (!Take(p, end, blocks, hdr.n_blocks) || !Take(p, end, relocs, hdr.n_relocs) || !Take(p, end, fms, hdr.n_fastmem) ||
        !Take(p, end, links, hdr.n_links) || !Take(p, end, markers, hdr.n_markers) || !Take(p, end, restarts, hdr.n_restarts)) {
        return 0;
    }
    if (hdr.code_size > static_cast<u64>(end - p) || hdr.const_pool_used != static_cast<u64>(end - p) - hdr.code_size) {
        return 0;
    }
    const u8* const file_code = p;
    const u8* const file_pool = p + hdr.code_size;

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
    new_bases[static_cast<size_t>(RelocKind::FastDispatchTable)] = reinterpret_cast<u64>(fast_dispatch_table.data());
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
    u32 max_guest = 0, max_before = 0;
    for (const auto& b : blocks) {
        if (!fits(b.off, b.size) || b.size == 0 || b.guest_bytes == 0 || b.guest_before > FilePC(b)) {
            return 0;
        }
        max_guest = std::max(max_guest, b.guest_bytes);
        max_before = std::max(max_before, b.guest_before);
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
        if (l.kind > PatchInformation::MOV_RCX || !fits(l.site_off, l.kind == PatchInformation::MOV_RCX ? 10 : 8)) {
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
    std::memcpy(begin, file_code, static_cast<size_t>(hdr.code_size));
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
    loaded_markers.reserve(markers.size());
    for (const auto& m : markers) {
        loaded_markers.push_back(LoadedMarker{m.site_off, m.inst, m.block_desc});
    }
    const auto marker_order = [](const LoadedMarker& a, const LoadedMarker& b) { return a.site_off < b.site_off; };
    if (!std::is_sorted(loaded_markers.begin(), loaded_markers.end(), marker_order)) {
        std::sort(loaded_markers.begin(), loaded_markers.end(), marker_order);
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
        cached_blocks.push_back(CachedBlock{b.desc, b.off, b.size, b.guest_bytes, CachedBlock::Pending, b.guest_before});
    }
    const auto by_pc = [](const CachedBlock& a, const CachedBlock& b) { return CachedPC(a) < CachedPC(b); };
    if (!std::is_sorted(cached_blocks.begin(), cached_blocks.end(), by_pc)) {
        std::sort(cached_blocks.begin(), cached_blocks.end(), by_pc);
    }
    cached_links.reserve(links.size());
    for (const auto& l : links) {
        cached_links.push_back(CachedLink{l.target, l.site_off, l.kind});
    }
    const auto by_site = [](const CachedLink& a, const CachedLink& b) { return a.site_off < b.site_off; };
    if (!std::is_sorted(cached_links.begin(), cached_links.end(), by_site)) {
        std::sort(cached_links.begin(), cached_links.end(), by_site);
    }
    cached_max_guest_bytes = max_guest;
    cached_max_guest_before = max_before;
    image_cache_growth = 0;
    return cached_blocks.size();
}

size_t A64EmitX64::ActivateCachedRange(u64 lo, u64 hi) {
    std::unique_lock lock{shared_mutex};
    if (cached_blocks.empty() || lo >= hi) {
        return 0;
    }
    // The blocks are only armed here: each one is registered when it is first looked up (ActivateCachedBlock), so a
    // process pays only for the blocks it runs.
    size_t armed = 0;
    auto it = std::lower_bound(cached_blocks.begin(), cached_blocks.end(), lo, [](const CachedBlock& b, u64 pc) { return CachedPC(b) < pc; });
    for (; it != cached_blocks.end() && CachedPC(*it) < hi; ++it) {
        if (it->state == CachedBlock::Pending && CachedPC(*it) + it->guest_bytes <= hi && CachedPC(*it) - it->guest_before >= lo) {
            it->state = CachedBlock::Armed;
            armed++;
        }
    }
    cached_armed += armed;
    return armed;
}

CodePtr A64EmitX64::ActivateCachedBlock(IR::LocationDescriptor location) {
    if (cached_armed == 0) {
        return nullptr;
    }
    const u64 pc = A64::LocationDescriptor{location}.PC();
    auto it = std::lower_bound(cached_blocks.begin(), cached_blocks.end(), pc, [](const CachedBlock& b, u64 v) { return CachedPC(b) < v; });
    for (; it != cached_blocks.end() && CachedPC(*it) == pc && it->desc != location.Value(); ++it) {
    }
    if (it == cached_blocks.end() || it->desc != location.Value() || it->state != CachedBlock::Armed ||
        block_descriptors.count(location)) {
        return nullptr;
    }
    it->state = CachedBlock::Active;
    cached_armed--;

    u8* const begin = const_cast<u8*>(static_cast<const u8*>(code.GetCodeBegin()));
    const CodePtr ep = begin + it->off;
    const CodePtr save_code_ptr = code.getCurr();
    code.EnableWriting();
    patching = true;
    // The block's own exits: linked where the target is registered already, recorded for later otherwise.
    auto l = std::lower_bound(cached_links.begin(), cached_links.end(), it->off, [](const CachedLink& x, u32 off) { return x.site_off < off; });
    for (; l != cached_links.end() && l->site_off < it->off + it->size; ++l) {
        const IR::LocationDescriptor target{l->target};
        const auto kind = static_cast<PatchInformation::Kind>(l->kind);
        CodePtr site = begin + l->site_off;
        patch_information.Add(target, kind, site);
        if (const auto t = block_descriptors.find(target); t != block_descriptors.end()) {
            PatchSite(kind, site, target, t->second.entrypoint);
        }
    }
    // Then the block itself, which links every exit to it.
    Patch(location, ep);
    patching = false;
    code.DisableWriting();
    code.SetCodePtr(save_code_ptr);
    // persistable 2: saved again by SaveImageCache only (it may be a superblock)
    block_descriptors.insert({location, BlockDescriptor{ep, it->size, 2, it->guest_bytes, it->guest_before}});
    lf_map.Set(location.Value(), ep);
    block_ranges.AddRange(boost::icl::discrete_interval<u64>::closed(pc - it->guest_before, pc + it->guest_bytes - 1), A64::LocationDescriptor{location});
    return ep;
}

}  // namespace Dynarmic::Backend::X64
