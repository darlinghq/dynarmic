/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

// A block that jumps to its own start keeps guest registers in host registers from round to round. Nothing may notice: the
// registers have to be right after every way out of the loop, at every stop in it and at every fault, and code that changes
// has to be left. The same programs run with memory_callbacks_access_registers, with which no loop keeps any.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <thread>
#include <utility>
#include <vector>

#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>

#include <catch2/catch_test_macros.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;

namespace {

constexpr u64 kCode = 0x10000;
constexpr u32 kSvc = 0xD4000001;
constexpr u8 kKey[16]{7, 7, 1};

// The same memory twice: the guest's, whose second page faults, and the callbacks'.
struct Memory {
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    u8* guest = nullptr;
    u8* host = nullptr;
    Memory() {
        const int fd = memfd_create("loop_registers", 0);
        REQUIRE(fd >= 0);
        REQUIRE(ftruncate(fd, static_cast<off_t>(3 * page)) == 0);
        guest = static_cast<u8*>(mmap(nullptr, 3 * page, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
        host = static_cast<u8*>(mmap(nullptr, 3 * page, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
        close(fd);
        REQUIRE(guest != MAP_FAILED);
        REQUIRE(host != MAP_FAILED);
        REQUIRE(mprotect(guest + page, page, PROT_NONE) == 0);
    }
    ~Memory() {
        munmap(guest, 3 * page);
        munmap(host, 3 * page);
    }
    Memory(const Memory&) = delete;
    void Fill(u64 seed) {
        std::mt19937_64 random{seed};
        for (size_t i = 0; i < 3 * page; i += 8) {
            const u64 v = random();
            std::memcpy(host + i, &v, 8);
        }
        // A list from the first page to the second and back
        for (size_t i = 0; i < 16; i++) {
            const u64 next = Address(ListOffset((i + 1) % 16));
            std::memcpy(host + ListOffset(i) + 8, &next, 8);
        }
    }
    size_t ListOffset(size_t i) const { return (i % 2) * page + 1024 + i * 32; }
    u64 Address(size_t offset) const { return reinterpret_cast<u64>(guest) + offset; }
};

struct Env final : A64::UserCallbacks {
    A64::Jit* jit = nullptr;
    Memory* memory = nullptr;
    std::vector<u32> code;
    size_t calls = 0, halt_every = 0;
    bool done = false;
    std::optional<std::pair<size_t, u64>> set_register;

    template<typename T>
    T* At(u64 address) {
        calls++;
        if (halt_every && calls % halt_every == 0) {
            jit->HaltExecution(HaltReason::UserDefined1);
        }
        if (set_register) {
            jit->SetRegister(set_register->first, set_register->second);
        }
        const u64 offset = address - reinterpret_cast<u64>(memory->guest);
        REQUIRE(offset + sizeof(T) <= 3 * memory->page);
        return reinterpret_cast<T*>(memory->host + offset);
    }
    template<typename T>
    T Read(u64 address) {
        T value;
        std::memcpy(&value, At<T>(address), sizeof(T));
        return value;
    }
    template<typename T>
    void Write(u64 address, T value) {
        std::memcpy(At<T>(address), &value, sizeof(T));
    }
    std::optional<u32> MemoryReadCode(u64 pc) override {
        const u64 i = (pc - kCode) / 4;
        return i < code.size() ? std::optional{__atomic_load_n(&code[i], __ATOMIC_ACQUIRE)} : std::nullopt;
    }
    u8 MemoryRead8(u64 a) override { return Read<u8>(a); }
    u16 MemoryRead16(u64 a) override { return Read<u16>(a); }
    u32 MemoryRead32(u64 a) override { return Read<u32>(a); }
    u64 MemoryRead64(u64 a) override { return Read<u64>(a); }
    A64::Vector MemoryRead128(u64 a) override { return Read<A64::Vector>(a); }
    void MemoryWrite8(u64 a, u8 v) override { Write(a, v); }
    void MemoryWrite16(u64 a, u16 v) override { Write(a, v); }
    void MemoryWrite32(u64 a, u32 v) override { Write(a, v); }
    void MemoryWrite64(u64 a, u64 v) override { Write(a, v); }
    void MemoryWrite128(u64 a, A64::Vector v) override { Write(a, v); }
    void InterpreterFallback(u64, size_t) override { FAIL("interpreted"); }
    void CallSVC(u32) override {
        done = true;
        jit->HaltExecution();
    }
    void ExceptionRaised(u64, A64::Exception) override { FAIL("exception"); }
    void AddTicks(u64) override {}
    u64 GetTicksRemaining() override { return ~u64(0); }
    u64 GetCNTPCT() override { return 0; }
};

struct State {
    std::array<u64, 31> regs;
    u64 sp, pc;
    u32 pstate;
    bool operator==(const State&) const = default;
};

struct Options {
    bool keeps = true, stops_at_access = false, recompiles = false, looks_ahead = true, folds = true;
    size_t halt_every = 0;
};

struct Process {
    Env env;
    ExclusiveMonitor monitor{1};
    A64::UserConfig conf{&env};
    std::shared_ptr<A64::Jit::SharedCode> shared;
    std::optional<A64::Jit> jit;

    Process(std::vector<u32> code, Memory& memory, const Options& o = {}) {
        env.code = std::move(code);
        env.memory = &memory;
        env.halt_every = o.halt_every;
        conf.global_monitor = &monitor;
        conf.fastmem_pointer = 0;
        conf.fastmem_address_space_bits = 47;
        conf.silently_mirror_fastmem = false;
        conf.fastmem_unchecked = true;
        conf.recompile_on_fastmem_failure = o.recompiles;
        conf.check_halt_on_memory_access = o.stops_at_access;
        conf.fold_addresses_with_halt_check = o.folds;
        conf.enable_cycle_counting = false;
        conf.shared_translations = true;
        conf.flags_look_ahead = o.looks_ahead;
        conf.memory_callbacks_access_registers = !o.keeps;
        conf.pinned_regs = {32, 0, 1, 8};
        conf.persist_svc_lo = 0;
        conf.persist_svc_hi = ~u64(0);
        conf.image_area_size = 64 << 20;
        conf.code_cache_size = 64 << 20;
        shared = A64::Jit::MakeSharedCode(conf);
        jit.emplace(conf, shared);
        env.jit = &*jit;
    }

    State Get() const {
        State s{jit->GetRegisters(), jit->GetSP(), jit->GetPC(), jit->GetPstate()};
        return s;
    }

    void Set(const State& s) {
        jit->SetRegisters(s.regs);
        jit->SetSP(s.sp);
        jit->SetPC(s.pc);
        jit->SetPstate(s.pstate);
    }

    // Every stop's state, the last one's at the end. on_stop: what a signal handler or a debugger does then
    std::vector<State> Run(const State& start, const std::function<void(State&)>& on_stop = {}) {
        Set(start);
        env.done = false;
        env.calls = 0;
        std::vector<State> stops;
        while (!env.done) {
            REQUIRE(stops.size() < 100000);
            jit->Run();
            jit->ClearHalt();
            stops.push_back(Get());
            if (on_stop && !env.done) {
                State changed = stops.back();
                on_stop(changed);
                Set(changed);
            }
        }
        return stops;
    }
};

using Random = std::mt19937_64;
u32 Below(Random& random, u32 n) { return static_cast<u32>(random() % n); }

// x19: 256 bytes before the faulting page. x22: a list. x23: the rounds left. x24: which exit it was.
struct Program {
    std::vector<u32> code;
    size_t loop_end = 0;
};

Program RandomLoop(Random& random) {
    std::vector<u32> body;
    std::vector<size_t> exits;
    const u32 registers = 3 + Below(random, 11);
    const auto reg = [&] { return Below(random, registers); };
    const auto wide = [&] { return Below(random, 3) ? 1u << 31 : 0u; };
    const u32 length = 1 + Below(random, 9);
    for (u32 i = 0; i < length; i++) {
        const u32 d = reg(), n = reg() << 5, m = reg() << 16, imm = Below(random, 4096) << 10;
        const u32 offset = Below(random, 64) << 10;
        switch (Below(random, 21)) {
        case 0: body.push_back(0x0B000000 | wide() | m | n | d); break;                       // add
        case 1: body.push_back(0x4B000000 | wide() | m | n | d); break;                       // sub
        case 2: body.push_back(0x0A000000 | wide() | m | n | d); break;                       // and
        case 3: body.push_back(0x4A000000 | wide() | m | n | d); break;                       // eor
        case 4: body.push_back(0x11000000 | wide() | imm | n | d); break;                     // add #imm
        case 5: body.push_back(0x2B000000 | wide() | m | n | d); break;                       // adds
        case 6: body.push_back(0x7100001F | wide() | imm | n); break;                         // cmp #imm
        case 7: body.push_back(0x1A800000 | wide() | m | n | d | Below(random, 14) << 12); break;  // csel
        case 8: body.push_back(0x1B007C00 | wide() | m | n | d); break;                       // mul
        case 9: body.push_back(0x1AC00800 | wide() | m | n | d); break;                       // udiv
        case 10: body.push_back(0x1AC02000 | wide() | m | n | d); break;                      // lsl by a register
        case 11: body.push_back(0xF9400000 | offset | 19 << 5 | d); break;                    // ldr x, [x19, #]
        case 12: body.push_back(0x39400000 | offset << 2 | 19 << 5 | d); break;               // ldrb w
        case 13: body.push_back(0xF9000000 | offset | 19 << 5 | d); break;                    // str x
        case 14: body.push_back(0xB9000000 | offset | 19 << 5 | d); break;                    // str w
        case 15: body.push_back(0xF94006D6); break;                                          // ldr x22, [x22, #8]
        case 16: body.push_back((Below(random, 2) ? 0x91000000 : 0xD1000000) | 16 << 10 | 31 << 5 | 31); break;  // add, sub sp
        case 17: body.push_back(0xD2800000 | Below(random, 65536) << 5 | d); break;           // mov #imm
        case 19: body.push_back(0x2A0003E0 | (Below(random, 2) ? m : d << 16) | d); break;   // mov w, often of itself
        case 20: body.push_back(0x8B204000 | m | n | d); break;                              // add x, x, w, uxtw
        case 18:                                                                             // a way out
            exits.push_back(body.size());
            switch (Below(random, 3)) {
            case 0: body.push_back(0x34000000 | wide() | d); break;                           // cbz
            case 1: body.push_back(0x54000000 | Below(random, 14)); break;                    // b.cond
            case 2: body.push_back(0x36000000 | 5 << 19 | d); break;                          // tbz #5
            }
            break;
        }
    }
    const auto back = [&](u32 bits) { return (static_cast<u32>(-static_cast<s32>(body.size())) & ((1u << bits) - 1)) << 5; };
    switch (Below(random, 4)) {
    case 0:
        body.push_back(0xD10006F7);  // sub x23, x23, #1
        body.push_back(0xB5000017 | back(19));  // cbnz x23
        break;
    case 1:
        body.push_back(0xF10006F7);  // subs
        body.push_back(0x54000001 | back(19));  // b.ne
        break;
    case 2:
        body.push_back(0xD10006F7);
        body.push_back(0xB6F80017 | back(14));  // tbz x23, #63
        break;
    case 3:
        body.push_back(0xD10006F7);
        body.push_back(0xF10002FF);  // cmp x23, #0
        body.push_back(0x5400000C | back(19));  // b.gt
        break;
    }
    Program p;
    p.loop_end = body.size();
    body.push_back(0xD2800018);  // mov x24, #0
    body.push_back(kSvc);
    for (const size_t at : exits) {
        const u32 to = static_cast<u32>(body.size() - at);
        body[at] |= (body[at] & 0x7E000000) == 0x36000000 ? to << 5 : to << 5;
        body.push_back(0xD2800018 | static_cast<u32>(at + 1) << 5);
        body.push_back(kSvc);
    }
    p.code = std::move(body);
    return p;
}

State Start(Random& random, const Memory& memory) {
    State s{};
    for (u64& r : s.regs) {
        r = Below(random, 3) ? random() : Below(random, 64);
    }
    s.regs[19] = memory.Address(memory.page - 256);
    s.regs[22] = memory.Address(memory.ListOffset(Below(random, 16)));
    s.regs[23] = 1 + Below(random, 40);
    s.sp = random() & ~u64(15);
    s.pc = kCode;
    s.pstate = static_cast<u32>(random()) & 0xF0000000;
    return s;
}

using File = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;

// x5 += x4 for x23 rounds, with a load at x20
const std::vector<u32> kSum{
    0xF9400286,  // ldr x6, [x20]
    0x8B0400A5,  // add x5, x5, x4
    0xD10006F7,  // sub x23, x23, #1
    0xB5FFFFB7,  // cbnz x23, the first
    kSvc,
};

File MakeRegion(const std::vector<u32>& code, Memory& memory) {
    File file{std::tmpfile(), &std::fclose};
    REQUIRE(file);
    Process builder{code, memory};
    std::vector<u64> todo{kCode};
    u64 area = 0, pool_begin = 0, pool_end = 0;
    A64::Jit::ImageAreaLayout(*builder.shared, area, pool_begin, pool_end);
    REQUIRE(A64::Jit::BeginImageRegion(*builder.shared, 0, 8 << 20, pool_begin, 0x10000));
    for (size_t i = 0; i < todo.size(); i++) {
        std::vector<u64> successors;
        REQUIRE(builder.jit->PretranslateCollect(todo[i], successors));
        for (const u64 to : successors) {
            if (std::find(todo.begin(), todo.end(), to) == todo.end()) {
                todo.push_back(to);
            }
        }
    }
    REQUIRE(A64::Jit::SaveImageRegion(*builder.shared, file.get(), kKey, 1) > 0);
    REQUIRE(std::fflush(file.get()) == 0);
    A64::Jit::EndImageRegion(*builder.shared);
    return file;
}

// The blocks of the file are used from here on.
void Load(Process& process, const File& file) {
    const size_t blocks = A64::Jit::LoadImageRegion(*process.shared, fileno(file.get()), 0, kKey, 1);
    REQUIRE(blocks > 0);
    REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, kCode + process.env.code.size() * 4) == blocks);
}

}  // namespace

TEST_CASE("Loop registers: random loops", "[a64][loop-registers]") {
    Memory memory;
    for (u64 seed = 0; seed < 3000; seed++) {
        CAPTURE(seed);
        Random random{seed};
        const Program program = RandomLoop(random);
        Options o;
        o.stops_at_access = Below(random, 2);
        o.recompiles = Below(random, 4) == 0;
        o.looks_ahead = Below(random, 4) != 0;
        o.folds = Below(random, 4) != 0;
        o.halt_every = Below(random, 2) ? 1 + Below(random, 5) : 0;
        Options plain = o;
        plain.keeps = false;
        Process kept{program.code, memory, o}, other{program.code, memory, plain};
        const bool changes = Below(random, 2);
        for (int round = 0; round < 3; round++) {
            const State start = Start(random, memory);
            std::array<std::vector<State>, 2> stops;
            std::array<std::vector<u8>, 2> after;
            for (size_t i = 0; i < 2; i++) {
                memory.Fill(seed);
                Random changing{seed};
                stops[i] = (i ? other : kept).Run(start, [&](State& s) {
                    if (!changes) {
                        return;
                    }
                    s.regs[Below(changing, 14)] = changing();
                    s.sp ^= u64(Below(changing, 2)) << 20;
                    s.pstate ^= Below(changing, 16) << 28;
                    if (Below(changing, 4) == 0) {
                        s.regs[22] = memory.Address(memory.ListOffset(Below(changing, 16)));
                        s.regs[23] = 1 + Below(changing, 8);
                    }
                });
                after[i].assign(memory.host, memory.host + 3 * memory.page);
            }
            REQUIRE(stops[0].size() == stops[1].size());
            for (size_t i = 0; i < stops[0].size(); i++) {
                CAPTURE(i, stops[0][i].pc, stops[1][i].pc, stops[0][i].pstate, stops[1][i].pstate);
                REQUIRE(stops[0][i].regs == stops[1][i].regs);
                REQUIRE(stops[0][i] == stops[1][i]);
            }
            REQUIRE(after[0] == after[1]);
        }
    }
}

// That they are kept at all: a callback that writes one, which it has promised not to do, is not noticed before the loop ends.
TEST_CASE("Loop registers: a register is not read again", "[a64][loop-registers]") {
    Memory memory;
    memory.Fill(1);
    enum class From { Memory, Kept, KeptInFile };
    for (const From from : {From::Memory, From::Kept, From::KeptInFile}) {
        const bool keeps = from != From::Memory;
        Options o;
        o.keeps = keeps;
        Process process{kSum, memory, o};
        if (from == From::KeptInFile) {
            Load(process, MakeRegion(kSum, memory));
        }
        process.env.set_register = {4, 100};
        State start{};
        start.pc = kCode;
        start.regs[4] = 1;
        start.regs[20] = memory.Address(memory.page);
        start.regs[23] = 6;  // (a block that faults more often is translated again)
        REQUIRE(process.Run(start).back().regs[5] == (keeps ? 6 : 600));
        REQUIRE((A64::Jit::ImageCacheGrowth(*process.shared) == 0) == (from == From::KeptInFile));  // the file's block ran
    }
}

TEST_CASE("Loop registers: blocks of an image region", "[a64][loop-registers]") {
    Memory memory;
    for (u64 seed = 0; seed < 300; seed++) {
        CAPTURE(seed);
        Random random{seed};
        const Program program = RandomLoop(random);
        const File file = MakeRegion(program.code, memory);
        Options plain;
        plain.keeps = false;
        Process loaded{program.code, memory}, other{program.code, memory, plain};
        Load(loaded, file);
        for (int round = 0; round < 3; round++) {
            const State start = Start(random, memory);
            memory.Fill(seed);
            const auto a = loaded.Run(start);
            memory.Fill(seed);
            REQUIRE(a == other.Run(start));
            if (round == 0 && loaded.env.calls == 0) {
                REQUIRE(A64::Jit::ImageCacheGrowth(*loaded.shared) == 0);  // nothing was translated here
            }
            if (round == 1) {  // the loop is translated again, with other loads
                A64::Jit::InvalidateCacheRange(*loaded.shared, kCode, 4);
            }
        }
    }
}

// Another thread changes the loop while it runs, to one that keeps other registers. Each round is of one or the other.
TEST_CASE("Loop registers: another thread replaces the loop", "[a64][loop-registers]") {
    Memory memory;
    memory.Fill(1);
    Process process{kSum, memory};
    std::atomic<bool> stop = false;
    std::atomic<size_t> changes = 0;
    std::thread other{[&] {
        for (bool first = true; !stop; first = !first) {
            // add x5, x5, x7 or x4
            __atomic_store_n(&process.env.code[1], first ? 0x8B0700A5 : 0x8B0400A5, __ATOMIC_RELEASE);
            A64::Jit::InvalidateCacheRange(*process.shared, kCode + 4, 4);
            changes++;
        }
    }};
    size_t mixed = 0;
    for (size_t i = 0; i < 40 || mixed == 0; i++) {
        REQUIRE(i < 100'000);
        State start{};
        start.pc = kCode;
        start.regs[4] = 1;
        start.regs[7] = u64(1) << 32;
        start.regs[20] = memory.Address(0);
        start.regs[23] = 200'000;
        const State end = process.Run(start).back();
        REQUIRE((end.regs[5] >> 32) + (end.regs[5] & 0xFFFFFFFF) == 200'000);
        REQUIRE(end.regs[23] == 0);
        mixed += (end.regs[5] >> 32) != 0 && (end.regs[5] & 0xFFFFFFFF) != 0;
    }
    stop = true;
    other.join();
}

// The base of an access is in a kept register, also when the access loads or stores that register, and each access faults: the
// callback has to see the right address and value, and every register has to be right at the stop and after it.
TEST_CASE("Loop registers: faults of accesses through a kept register", "[a64][loop-registers]") {
    Memory memory;
    // rN is the base in all of them; the others are read, so that all four host registers are in use
    const auto program = [](u32 base, u32 access) {
        return std::vector<u32>{
            access,
            0x8B0B0000 | base << 5 | 12,  // add x12, base, x11
            0xCA0001AD | 12 << 16,        // eor x13, x13, x12
            0x8B0A016B,                   // add x11, x11, x10
            0xD10006F7,                   // sub x23, x23, #1
            0xB5FFFF77,                   // cbnz x23, the first
            kSvc,
        };
    };
    for (const u32 base : {2u, 3u, 5u, 10u, 11u, 22u}) {
        const std::array<u32, 7> accesses{
            0xF9400400 | base << 5 | base,  // ldr base, [base, #8]
            0xF9000400 | base << 5 | base,  // str base, [base, #8]
            0xF9400400 | base << 5 | 9,     // ldr x9, [base, #8]
            0xF9000400 | base << 5 | 10,    // str x10, [base, #8]
            0x39402000 | base << 5 | 9,     // ldrb w9, [base, #8]
            0xB9000800 | base << 5 | 10,    // str w10, [base, #8]
            0xF8408C00 | base << 5 | 9,     // ldr x9, [base, #8]!
        };
        for (const u32 access : accesses) {
            for (const bool stops : {false, true}) {
                for (const bool changes : {false, true}) {
                    CAPTURE(base, access, stops, changes);
                    Options o;
                    o.stops_at_access = stops;
                    o.halt_every = 1;
                    Options plain = o;
                    plain.keeps = false;
                    Process kept{program(base, access), memory, o}, other{program(base, access), memory, plain};
                    State start{};
                    for (size_t i = 0; i < 31; i++) {
                        start.regs[i] = 0x1000 * (i + 1) + i;
                    }
                    start.pc = kCode;
                    start.regs[10] = base == 11 ? 0 : 8;
                    start.regs[base] = memory.Address(memory.ListOffset(1));
                    start.regs[23] = 5;
                    std::array<std::vector<State>, 2> seen;
                    std::array<std::vector<u8>, 2> after;
                    for (size_t i = 0; i < 2; i++) {
                        memory.Fill(1);
                        for (size_t e = 1; e < 16; e += 2) {  // a list that stays in the page that faults
                            const u64 next = memory.Address(memory.ListOffset((e + 2) % 16));
                            std::memcpy(memory.host + memory.ListOffset(e) + 8, &next, 8);
                        }
                        size_t turn = 3;
                        seen[i] = (i ? other : kept).Run(start, [&](State& s) {
                            if (changes) {
                                s.regs[base] = memory.Address(memory.ListOffset(turn % 16));
                                turn += 2;
                            }
                        });
                        after[i].assign(memory.host, memory.host + 3 * memory.page);
                    }
                    REQUIRE(seen[0] == seen[1]);
                    REQUIRE(seen[0].size() > 1);
                    REQUIRE(after[0] == after[1]);
                }
            }
        }
    }
}

// Only registers are kept, never memory: a loop that waits for another thread, or for a signal handler of its own thread, sees
// what that writes, without a stop.
TEST_CASE("Loop registers: the loop sees memory that changes", "[a64][loop-registers]") {
    static u64* flag;
    Memory memory;
    memory.Fill(1);
    flag = reinterpret_cast<u64*>(memory.host + 512);
    Process process{{
                        0xF9400286,  // ldr x6, [x20]
                        0x910004A5,  // add x5, x5, #1
                        0xEB0700DF,  // cmp x6, x7
                        0x54FFFFA1,  // b.ne the first
                        kSvc,
                    },
                    memory};
    struct sigaction action {}, before;
    action.sa_handler = [](int) { __atomic_add_fetch(flag, 1, __ATOMIC_RELEASE); };
    sigemptyset(&action.sa_mask);
    REQUIRE(sigaction(SIGUSR2, &action, &before) == 0);
    const pthread_t self = pthread_self();
    for (const bool by_signal : {false, true}) {
        __atomic_store_n(flag, 0, __ATOMIC_RELEASE);
        std::atomic<bool> stop = false;
        std::thread other{[&] {
            for (int i = 0; !stop && i < 1000; i++) {
                by_signal ? static_cast<void>(pthread_kill(self, SIGUSR2)) : static_cast<void>(__atomic_add_fetch(flag, 1, __ATOMIC_RELEASE));
                const u64 now = static_cast<u64>(i) + 1;
                while (!stop && __atomic_load_n(flag, __ATOMIC_ACQUIRE) < now + 1000000) {
                    // the loop answers each value by asking for the next one
                    std::this_thread::yield();
                }
                __atomic_fetch_sub(flag, 1000000, __ATOMIC_ACQ_REL);
            }
        }};
        bool one_stop = true;
        for (u64 i = 1; i <= 1000; i++) {
            State start{};
            start.pc = kCode;
            start.regs[7] = i;
            start.regs[20] = memory.Address(512);
            one_stop &= process.Run(start).size() == 1;
            __atomic_add_fetch(flag, 1000000, __ATOMIC_ACQ_REL);
            while (__atomic_load_n(flag, __ATOMIC_ACQUIRE) >= 1000000) {
                std::this_thread::yield();
            }
        }
        stop = true;
        other.join();
        REQUIRE(one_stop);
    }
    REQUIRE(sigaction(SIGUSR2, &before, nullptr) == 0);
}

// Another thread stops the loop at any time and changes registers that it keeps, as thread_set_state does.
TEST_CASE("Loop registers: registers that change at a stop", "[a64][loop-registers]") {
    Memory memory;
    memory.Fill(1);
    Process process{kSum, memory};
    State start{};
    start.pc = kCode;
    start.regs[4] = 1;
    start.regs[20] = memory.Address(0);
    start.regs[23] = 100'000'000;
    std::atomic<bool> stop = false;
    std::thread other{[&] {
        while (!stop) {
            process.jit->HaltExecution(HaltReason::UserDefined1);
            std::this_thread::sleep_for(std::chrono::microseconds{50});
        }
    }};
    u64 sum = 0, left = start.regs[23], step = 1;
    size_t wrong = 0, changes = 0;
    const auto stops = process.Run(start, [&](State& s) {
        sum += (left - s.regs[23]) * step;
        wrong += s.regs[5] != sum;
        step = ++changes * 3 + 1;
        s.regs[4] = step;
        s.regs[5] = sum = changes * 1000;
        if (s.regs[23] > 7) {  // (it may be past the loop already, or in one of its last rounds)
            s.regs[23] -= 7;
        }
        left = s.regs[23];
    });
    stop = true;
    other.join();
    REQUIRE(changes > 10);
    REQUIRE(wrong == 0);
    REQUIRE(stops.back().regs[5] == sum + left * step);
}

TEST_CASE("Loop registers: another thread halts the loop", "[a64][loop-registers]") {
    Memory memory;
    memory.Fill(1);
    Process process{kSum, memory};
    State start{};
    start.pc = kCode;
    start.regs[4] = 3;
    start.regs[20] = memory.Address(0);
    start.regs[23] = 200'000'000;
    std::atomic<bool> stop = false;
    std::thread other{[&] {
        while (!stop) {
            process.jit->HaltExecution(HaltReason::UserDefined1);
            std::this_thread::sleep_for(std::chrono::microseconds{50});
        }
    }};
    const auto stops = process.Run(start);
    stop = true;
    other.join();
    REQUIRE(stops.size() > 10);
    for (const State& s : stops) {
        REQUIRE(s.regs[5] == 3 * (200'000'000 - s.regs[23]));
    }
}
