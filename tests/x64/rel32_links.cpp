/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

// A conditional jump that is a link between blocks (EmitX64::WriteRel32): to a target out of its reach it goes by its stub,
// and it may be changed while another thread runs it.

#include <array>
#include <atomic>
#include <initializer_list>
#include <thread>
#include <utility>

#include <sys/mman.h>

#include <catch2/catch_test_macros.hpp>
#include <mcl/stdint.hpp>
#include <xbyak/xbyak.h>

// emit_x64.h needs the complete type
#include "dynarmic/ir/basic_block.h"

#include "dynarmic/backend/x64/emit_x64.h"

using namespace Dynarmic;
using namespace Dynarmic::Backend::X64;

namespace {

struct Links : EmitX64 {
    using EmitX64::WriteRel32;
};

struct Pages {
    static constexpr size_t kSize = 0x1'4000'0000;  // 5 GB of addresses, few of them used
    static constexpr size_t kJump = 0xA000'0000, kStub = 32;
    u8* const base = static_cast<u8*>(mmap(nullptr, kSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    u8* site = nullptr;
    size_t site_offset;

    // int f(int): 1 when its argument is not 0, else what the jump leads to; site_offset: of the displacement in 8 bytes
    explicit Pages(size_t site_offset)
            : site_offset(site_offset) {
        REQUIRE(base != MAP_FAILED);
        Put(kJump, {});
        u8* p = base + kJump;
        for (const u8 byte : {0x85, 0xFF}) {  // test edi, edi
            *p++ = byte;
        }
        while ((reinterpret_cast<u64>(p) + 2) % 8 != site_offset) {
            *p++ = 0x90;
        }
        *p++ = 0x0F;  // jz
        *p++ = 0x84;
        site = p;
        p += 4;
        Return(p, 1);
        Return(base + kJump + kStub, 2);
        Link(nullptr);
    }
    ~Pages() { munmap(base, kSize); }
    Pages(const Pages&) = delete;
    Pages& operator=(const Pages&) = delete;

    static void Return(u8* p, u8 value) {
        for (const u8 byte : std::initializer_list<u8>{0xB8, value, 0, 0, 0, 0xC3}) {  // mov eax, value; ret
            *p++ = byte;
        }
    }
    void Put(size_t offset, std::initializer_list<u8> value) {
        REQUIRE(mprotect(base + (offset & ~size_t(4095)), 8192, PROT_READ | PROT_WRITE | PROT_EXEC) == 0);
        for (const u8 v : value) {
            Return(base + offset, v);
        }
    }
    void Link(const u8* target) {
        Links::WriteRel32(site, target, static_cast<s32>(base + kJump + kStub - site));
    }
    int Run(int argument) const { return reinterpret_cast<int (*)(int)>(base + kJump)(argument); }
};

}  // namespace

TEST_CASE("Links: a conditional jump to a target out of reach goes to its stub", "[x64]") {
    Pages pages{2};
    const u8* const end = pages.site + 4;
    constexpr s64 limit = 0x7FFF0000;
    for (const auto& [distance, reached] : std::initializer_list<std::pair<s64, bool>>{
             {0x10000, true}, {-0x10000, true}, {limit - 1, true}, {1 - limit, true}, {limit, false}, {-limit, false}, {0x9000'0000ll, false}, {-0x9000'0000ll, false}}) {
        CAPTURE(distance);
        const u8* const target = end + distance;
        pages.Put(static_cast<size_t>(target - pages.base), {3});
        pages.Link(target);
        CHECK(pages.Run(0) == (reached ? 3 : 2));
        CHECK(pages.Run(1) == 1);
        pages.Link(nullptr);
        CHECK(pages.Run(0) == 2);
    }
}

TEST_CASE("Links: a conditional jump is changed while another thread runs it", "[x64]") {
    for (size_t site_offset = 0; site_offset <= 4; site_offset++) {
        CAPTURE(site_offset);
        Pages pages{site_offset};
        // two targets and the stub: all four bytes of the displacement differ
        const std::array<const u8*, 2> targets{pages.site + 0x1234'5678, pages.site - 0x0765'4321};
        pages.Put(static_cast<size_t>(targets[0] - pages.base), {3});
        pages.Put(static_cast<size_t>(targets[1] - pages.base), {4});
        std::atomic<bool> stop = false;
        std::thread other{[&] {
            for (size_t i = 0; !stop; i++) {
                pages.Link(i % 3 == 2 ? nullptr : targets[i % 3]);
            }
        }};
        std::array<size_t, 5> seen{};
        size_t wrong = 0;
        for (size_t i = 0; i < 1'000'000; i++) {
            const int result = pages.Run(0);
            if (result >= 2 && result <= 4) {
                seen[static_cast<size_t>(result)]++;
            } else {
                wrong++;
            }
        }
        stop = true;
        other.join();
        CHECK(wrong == 0);
        CHECK(seen[2] + seen[3] + seen[4] == 1'000'000);
    }
}
