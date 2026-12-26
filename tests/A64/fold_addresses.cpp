/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

// UserConfig::fold_addresses_with_halt_check: a load or store with its offset or index in the host operand has to do what
// one with a separate address does, above all when it faults: the callback gets the same address, a value it returns
// arrives, no register changes, and where it stops the CPU the state is the same.

#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>
#include <mcl/stdint.hpp>

#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;

namespace {

constexpr u64 kCode = 0x10000;
constexpr u32 kSvc = 0xD4000001;
constexpr u8 kKey[16]{4, 5, 6};
constexpr size_t kPageSize = 4096;

// Guest memory. Accesses to a Slow page (or stores to a ReadOnly one) fault on the host and succeed in the callback;
// those to a Denied page stop the CPU.
class Memory {
public:
    enum class Kind { Fast, Slow, ReadOnly, Denied };
    static constexpr Kind kPages[] = {Kind::Fast, Kind::Slow, Kind::Fast, Kind::ReadOnly, Kind::Fast, Kind::Slow, Kind::Slow, Kind::Denied, Kind::Fast};
    static constexpr size_t kSize = std::size(kPages) * kPageSize;
    static constexpr u64 kReserved = u64(1) << 40;

    Memory() {
        const int fd = memfd_create("dynarmic-test", 0);
        REQUIRE(ftruncate(fd, kSize) == 0);
        // In the middle of 1 TB that nothing else is in, aligned to its size: a pointer that a narrow store changed in any of
        // its lower five bytes still points there, and the access faults.
        reserved = static_cast<u8*>(mmap(nullptr, 2 * kReserved, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
        REQUIRE(reserved != MAP_FAILED);
        u8* const middle = reserved + (-reinterpret_cast<u64>(reserved) & (kReserved - 1)) + kReserved / 2;
        guest = static_cast<u8*>(mmap(middle, kSize, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0));
        all = static_cast<u8*>(mmap(nullptr, kSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
        close(fd);
        REQUIRE((guest != MAP_FAILED && all != MAP_FAILED));
        for (size_t i = 0; i < std::size(kPages); i++) {
            const int prot = kPages[i] == Kind::Fast ? PROT_READ | PROT_WRITE : kPages[i] == Kind::ReadOnly ? PROT_READ : PROT_NONE;
            REQUIRE(mprotect(guest + i * kPageSize, kPageSize, prot) == 0);
        }
    }
    ~Memory() {
        munmap(reserved, 2 * kReserved);
        munmap(all, kSize);
    }
    Memory(const Memory&) = delete;

    void Fill() {  // with addresses, as loaded values become bases
        for (size_t i = 0; i < kSize; i += 8) {
            const u64 v = Page(0) + i * 0x9E3779B1 % (kSize - 8);
            std::memcpy(all + i, &v, 8);
        }
    }
    u64 Page(size_t i) const { return reinterpret_cast<u64>(guest) + i * kPageSize; }
    // What the callbacks use. Null: denied.
    u8* Translate(u64 address, size_t size) const {
        const u64 offset = (address & 0x00FFFFFFFFFFFFFF) - reinterpret_cast<u64>(guest);
        if (offset >= kSize || offset + size > kSize || kPages[offset / kPageSize] == Kind::Denied || kPages[(offset + size - 1) / kPageSize] == Kind::Denied) {
            return nullptr;
        }
        return all + offset;
    }
    const u8* Data() const { return all; }

private:
    u8* reserved;
    u8* guest;
    u8* all;
};

struct Env final : A64::UserCallbacks {
    A64::Jit* jit = nullptr;
    const Memory* memory = nullptr;
    const std::vector<u32>* code = nullptr;
    bool note_registers = false;
    std::vector<u64> accesses;  // address, size, and the registers if the callbacks may read them
    bool done = false;
    size_t interrupted = 0;

    void Note(u64 address, size_t size) {
        accesses.insert(accesses.end(), {address, size});
        if (note_registers) {
            const auto regs = jit->GetRegisters();
            accesses.insert(accesses.end(), regs.begin(), regs.end());
        }
    }
    template<typename T>
    T Read(u64 a) {
        T v{};
        Note(a, sizeof v);
        if (const u8* p = memory->Translate(a, sizeof v)) {
            std::memcpy(&v, p, sizeof v);
        } else {
            jit->HaltExecution(HaltReason::MemoryAbort);
        }
        return v;
    }
    template<typename T>
    void Write(u64 a, T v) {
        Note(a, sizeof v);
        if (u8* p = memory->Translate(a, sizeof v)) {
            std::memcpy(p, &v, sizeof v);
        } else {
            jit->HaltExecution(HaltReason::MemoryAbort);
        }
    }

    std::optional<u32> MemoryReadCode(u64 pc) override {
        const u64 i = (pc - kCode) / 4;
        return i < code->size() ? std::optional{(*code)[i]} : std::nullopt;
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
    void ExceptionRaised(u64 pc, A64::Exception) override { FAIL(fmt::format("exception at {:x}", pc)); }
    void AddTicks(u64) override {}
    u64 GetTicksRemaining() override { return ~u64(0); }
    u64 GetCNTPCT() override { return 0; }
};

struct Settings {
    bool fold = true;
    bool callbacks_see_registers = false;
    bool recompile = false;
};

struct Process {
    Env env;
    ExclusiveMonitor monitor{2};
    A64::UserConfig conf{&env};
    std::shared_ptr<A64::Jit::SharedCode> shared;
    std::optional<A64::Jit> jit;

    Process(const std::vector<u32>& code, const Memory& memory, Settings settings) {
        env.code = &code;
        env.memory = &memory;
        env.note_registers = settings.callbacks_see_registers;
        conf.global_monitor = &monitor;
        conf.fastmem_pointer = 0;
        conf.fastmem_address_space_bits = 47;
        conf.silently_mirror_fastmem = false;
        conf.fastmem_unchecked = true;
        conf.recompile_on_fastmem_failure = settings.recompile;
        conf.check_halt_on_memory_access = true;
        conf.fold_addresses_with_halt_check = settings.fold;
        conf.enable_cycle_counting = false;
        conf.shared_translations = true;
        conf.memory_callbacks_access_registers = settings.callbacks_see_registers;
        conf.pinned_regs = {32, 0, 1, 8};
        conf.persist_svc_lo = 0;
        conf.persist_svc_hi = ~u64(0);
        conf.image_area_size = 64 << 20;
        shared = A64::Jit::MakeSharedCode(conf);
        jit.emplace(conf, shared);
        env.jit = &*jit;
    }

    HaltReason Run(u64 pc) {
        jit->SetPC(pc);
        env.done = false;
        env.accesses.clear();
        HaltReason reason{};
        while (!env.done && !Has(reason, HaltReason::MemoryAbort)) {
            reason = jit->Run();
        }
        return reason;
    }
};

u32 Load(u32 size, bool load, u32 rest) { return size << 30 | 0x38000000 | u32(load) << 22 | rest; }

class Random {
public:
    explicit Random(u64 seed) : engine{seed} {}
    u32 Below(u32 n) { return static_cast<u32>(engine() % n); }

    // Near the start or the end of a page.
    u64 Address(const Memory& memory) {
        u64 a = memory.Page(1 + Below(std::size(Memory::kPages) - 1)) + Below(9) * 8 - 32;
        if (Below(4) == 0) {
            a += Below(8);
        }
        return Below(6) == 0 ? a | u64(1 + Below(255)) << 56 : a;
    }

    u32 Instruction() {
        const u32 rt = Below(10), base = Pick(), other = Below(10);
        switch (Below(10)) {
        case 0:  // add xd, xn, #imm
            return 0x91000000 | Below(64) << 10 | base << 5 | Below(4);
        case 1:  // subs xd, xn, xm
            return 0xEB000000 | base << 16 | Pick() << 5 | (9 + Below(2));
        case 2:  // [xn, #imm], scaled
            return Load(Below(4), Below(2), 1 << 24 | Below(8) << 10 | base << 5 | rt);
        case 3:  // [xn, #simm], unscaled
            return Load(Below(4), Below(2), (Below(64) - 32 & 0x1FF) << 12 | base << 5 | rt);
        case 4:  // [xn, #simm]! and [xn], #simm
            return rt == base ? 0xD503201F : Load(Below(4), Below(2), (Below(64) - 32 & 0x1FF) << 12 | (Below(2) ? 3 : 1) << 10 | base << 5 | rt);
        case 5: {  // [xn, xm, lsl], [xn, wm, sxtw] and the like; x11, x12: small indexes
            const u32 option = Below(2) ? 3 : 6;
            return Load(Below(4), Below(2), 1 << 21 | (11 + Below(2)) << 16 | option << 13 | Below(2) << 12 | 2 << 10 | base << 5 | rt);
        }
        case 6:  // ldp, stp of x registers; the forms with write-back must not load the base
            if (rt == other) {
                return 0xD503201F;
            }
            return 0xA9000000 | Below(2) << 22 | (Below(8) - 4 & 0x7F) << 15 | other << 10 | base << 5 | rt;
        case 7:
            if (rt == other || rt == base || other == base) {
                return 0xD503201F;
            }
            return (Below(2) ? 0xA9800000 : 0xA8800000) | Below(2) << 22 | (Below(8) - 4 & 0x7F) << 15 | other << 10 | base << 5 | rt;
        case 8:  // ldr, str q
            return Below(2) ? 0x3D800000 | Below(2) << 22 | Below(4) << 10 | base << 5 | rt
                            : 0x3CA06800 | Below(2) << 22 | (11 + Below(2)) << 16 | Below(2) << 12 | base << 5 | rt;
        default:  // ldp, stp q; ldr, str d
            return Below(2) ? (rt == other ? 0xD503201F : 0xAD000000 | Below(2) << 22 | (Below(4) - 2 & 0x7F) << 15 | other << 10 | base << 5 | rt)
                            : 0xFD000000 | Below(2) << 22 | Below(8) << 10 | base << 5 | rt;
        }
    }

private:
    u32 Pick() { return Below(10); }  // x0, x1 and x8 are pinned

    std::mt19937_64 engine;
};

struct Outcome {
    bool aborted;
    u64 pc, sp;
    u32 pstate;
    std::array<u64, 31> regs;
    std::array<A64::Vector, 32> vecs;
    std::vector<u64> accesses;
    std::vector<u8> memory;

    bool operator==(const Outcome&) const = default;
};

struct Counters {
    size_t aborted = 0, slow = 0;
};

Counters CompareFolded(Settings settings, u64 seed, size_t cases) {
    constexpr size_t kLength = 8;
    Random random{seed};
    std::vector<u32> code;
    for (size_t k = 0; k < cases; k++) {
        for (size_t i = 0; i < kLength; i++) {
            code.push_back(random.Instruction());
        }
        code.push_back(kSvc);
    }
    const auto memory = std::make_unique<Memory>();
    settings.fold = false;
    Process plain{code, *memory, settings};
    settings.fold = true;
    Process folded{code, *memory, settings};

    Counters counters;
    for (size_t k = 0; k < cases; k++) {
        const u64 pc = kCode + k * (kLength + 1) * 4;
        std::array<u64, 31> regs;
        for (u64& r : regs) {
            r = random.Address(*memory);
        }
        regs[11] = static_cast<u64>(s64(random.Below(17)) - 8);
        regs[12] = 0xABCD00000000 | random.Below(8);  // the upper half counts for lsl only
        std::array<A64::Vector, 32> vecs;
        for (size_t i = 0; i < vecs.size(); i++) {
            vecs[i] = {i * 0x0101010101010101, ~i};
        }
        const auto run = [&](Process& process) {
            memory->Fill();
            process.jit->SetRegisters(regs);
            process.jit->SetVectors(vecs);
            process.jit->SetSP(0);
            process.jit->SetPstate(0);
            const bool aborted = Has(process.Run(pc), HaltReason::MemoryAbort);
            return Outcome{aborted, process.jit->GetPC(), process.jit->GetSP(), process.jit->GetPstate(), process.jit->GetRegisters(),
                           process.jit->GetVectors(), process.env.accesses, std::vector<u8>(memory->Data(), memory->Data() + Memory::kSize)};
        };
        const Outcome a = run(plain), b = run(folded);
        if (a != b) {
            std::string text;
            for (size_t i = 0; i <= kLength; i++) {
                text += fmt::format("{:08x} ", code[k * (kLength + 1) + i]);
            }
            for (size_t i = 0; i < 31; i++) {
                text += fmt::format("\nx{} {:x}: {:x} {:x}", i, regs[i], a.regs[i], b.regs[i]);
            }
            INFO("case " << k << fmt::format(" pc {:x} {:x} ", a.pc - pc, b.pc - pc) << text);
            REQUIRE(a == b);
        }
        counters.aborted += a.aborted;
        counters.slow += !a.accesses.empty();
        if (settings.recompile) {
            REQUIRE(run(plain).memory == run(folded).memory);  // the accesses that failed use the callbacks now
        }
    }
    REQUIRE(A64::Jit::GetSharedStats(*folded.shared).code_bytes < A64::Jit::GetSharedStats(*plain.shared).code_bytes);
    return counters;
}

// ldr x4, [x0, #16]; ldr x5, [x9, x10, lsl #3]; str x5, [x1, #24]; ldp x6, x7, [x9, #-8]; svc #0
constexpr u32 kSmallBlock[] = {0xF9400804, 0xF86A7925, 0xF9000C25, 0xA97F9D26, kSvc};
constexpr size_t kBlocks = 500;

std::vector<u32> SmallBlocks() {
    std::vector<u32> code;
    for (size_t b = 0; b < kBlocks; b++) {
        code.insert(code.end(), std::begin(kSmallBlock), std::end(kSmallBlock));
    }
    return code;
}

// Every access of a small block faults: its callbacks succeed on the slow page, and the first one that is denied stops it.
void CheckSmallBlock(Process& process, const Memory& memory, size_t b) {
    CAPTURE(b);
    auto& jit = *process.jit;
    const u64 pc = kCode + b * sizeof kSmallBlock;
    const auto value = [&](u64 a) {
        u64 v;
        std::memcpy(&v, memory.Translate(a, 8), 8);
        return v;
    };
    const u64 slow = memory.Page(1) + 256;
    jit.SetRegister(0, slow);
    jit.SetRegister(1, slow + 512);
    jit.SetRegister(9, slow + 64);
    jit.SetRegister(10, 3);
    const u64 expected[] = {value(slow + 16), value(slow + 64 + 24), value(slow + 64 - 8), value(slow + 64)};
    REQUIRE(!Has(process.Run(pc), HaltReason::MemoryAbort));
    REQUIRE(process.env.accesses == std::vector<u64>{slow + 16, 8, slow + 88, 8, slow + 536, 8, slow + 64, 8, slow + 56, 8});
    for (size_t i = 0; i < 4; i++) {
        REQUIRE(jit.GetRegister(4 + i) == expected[i]);
    }
    REQUIRE(value(slow + 536) == expected[1]);
    REQUIRE(jit.GetRegister(0) == slow);
    REQUIRE(jit.GetRegister(1) == slow + 512);
    REQUIRE(jit.GetRegister(9) == slow + 64);
    REQUIRE(jit.GetRegister(10) == 3);

    // The second register of the pair is in the denied page
    const u64 denied = memory.Page(7);
    jit.SetRegister(9, denied);
    jit.SetRegister(10, ~u64(0));  // [x9, #-8]
    REQUIRE(Has(process.Run(pc), HaltReason::MemoryAbort));
    REQUIRE(jit.GetPC() == pc + 12);
    REQUIRE(process.env.accesses.back() == 8);
    REQUIRE(process.env.accesses[process.env.accesses.size() - 2] == denied);
    REQUIRE(jit.GetRegister(5) == value(denied - 8));
    REQUIRE(jit.GetRegister(9) == denied);
}

void Pretranslate(Process& process) {
    std::vector<u64> successors;
    for (size_t b = 0; b < kBlocks; b++) {
        REQUIRE(process.jit->PretranslateCollect(kCode + b * sizeof kSmallBlock, successors));
    }
}

using File = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;

}  // namespace

TEST_CASE("Folded addresses: random accesses around page ends", "[a64][fold-addresses]") {
    for (const bool see : {false, true}) {
        const Counters counters = CompareFolded({.callbacks_see_registers = see}, 10 + see, 20000);
        REQUIRE(counters.aborted > 1000);
        REQUIRE(counters.slow > counters.aborted + 1000);  // and in others every callback succeeds
    }
    CompareFolded({.recompile = true}, 20, 5000);
}

TEST_CASE("Folded addresses: a fault that the callback resolves", "[a64][fold-addresses]") {
    const auto code = SmallBlocks();
    const Memory memory;
    for (const bool see : {false, true}) {
        Process process{code, memory, {.callbacks_see_registers = see}};
        if (!see) {
            CheckSmallBlock(process, memory, 0);
            CheckSmallBlock(process, memory, 0);
        }
    }
}

TEST_CASE("Folded addresses: blocks of an image cache", "[a64][fold-addresses]") {
    const auto code = SmallBlocks();
    const Memory memory;
    const std::vector<std::pair<u64, u64>> ranges{{kCode, kCode + code.size() * 4}};
    const File f{std::tmpfile(), &std::fclose};
    size_t size;
    {
        Process process{code, memory, {}};
        Pretranslate(process);
        size = A64::Jit::SaveImageCache(*process.shared, f.get(), kKey, 1, ranges);
        REQUIRE(size > 0);
    }
    std::rewind(f.get());
    std::vector<u8> data(size);
    REQUIRE(std::fread(data.data(), 1, size, f.get()) == size);
    {
        Process other{code, memory, {.fold = false}};  // another kind of code
        REQUIRE(A64::Jit::LoadImageCache(*other.shared, data.data(), data.size(), kKey, 1) == 0);
    }
    Process loaded{code, memory, {}};
    REQUIRE(A64::Jit::LoadImageCache(*loaded.shared, data.data(), data.size(), kKey, 1) == kBlocks);
    REQUIRE(A64::Jit::ActivateCachedRange(*loaded.shared, ranges[0].first, ranges[0].second) == kBlocks);
    for (const size_t b : {size_t{0}, kBlocks / 2, kBlocks - 1}) {
        CheckSmallBlock(loaded, memory, b);
    }
}

TEST_CASE("Folded addresses: blocks of an image region", "[a64][fold-addresses]") {
    const auto code = SmallBlocks();
    const Memory memory;
    const File f{std::tmpfile(), &std::fclose};
    {
        Process builder{code, memory, {}};
        u64 area = 0, pool_begin = 0, pool_end = 0;
        A64::Jit::ImageAreaLayout(*builder.shared, area, pool_begin, pool_end);
        REQUIRE(A64::Jit::BeginImageRegion(*builder.shared, 0, 8 << 20, pool_begin, 0x10000));
        Pretranslate(builder);
        REQUIRE(A64::Jit::SaveImageRegion(*builder.shared, f.get(), kKey, 1) > 0);
        REQUIRE(std::fflush(f.get()) == 0);
        A64::Jit::EndImageRegion(*builder.shared);
    }
    {
        Process other{code, memory, {.fold = false}};
        REQUIRE(A64::Jit::LoadImageRegion(*other.shared, fileno(f.get()), 0, kKey, 1) == 0);
    }
    Process process{code, memory, {}};
    REQUIRE(A64::Jit::LoadImageRegion(*process.shared, fileno(f.get()), 0, kKey, 1) == kBlocks);
    REQUIRE(A64::Jit::ActivateCachedRange(*process.shared, kCode, kCode + code.size() * 4) > 0);
    for (const size_t b : {size_t{0}, kBlocks / 2, kBlocks - 1}) {
        CheckSmallBlock(process, memory, b);
    }
}

TEST_CASE("Folded addresses: faults while another thread invalidates the block", "[a64][fold-addresses]") {
    // loop: ldr x4, [x0, #16]; ldr x5, [x9, x10, lsl #3]; add x2, x2, x4; add x2, x2, x5; subs x3, x3, #1; b.ne loop; svc #0
    const std::vector<u32> code{0xF9400804, 0xF86A7925, 0x8B040042, 0x8B050042, 0xF1000463, 0x54FFFF61, kSvc};
    const auto memory = std::make_unique<Memory>();
    memory->Fill();
    Process process{code, *memory, {}};
    const u64 slow = memory->Page(1);
    u64 a, b;
    std::memcpy(&a, memory->Translate(slow + 16, 8), 8);
    std::memcpy(&b, memory->Translate(slow + 88, 8), 8);

    Env env;
    env.code = &code;
    env.memory = memory.get();
    A64::UserConfig conf = process.conf;
    conf.callbacks = &env;
    conf.processor_id = 1;
    A64::Jit other{conf, process.shared};
    env.jit = &other;

    std::atomic<bool> stop{false};
    std::thread invalidator{[&] {
        while (!stop) {
            other.InvalidateCacheRange(kCode, code.size() * 4);
            std::this_thread::sleep_for(std::chrono::microseconds{20});  // the lock has to be free for the other thread too
        }
    }};
    constexpr u64 kLoops = 200;
    for (size_t i = 0; i < 300; i++) {
        process.jit->SetRegister(0, slow);
        process.jit->SetRegister(2, 0);
        process.jit->SetRegister(3, kLoops);
        process.jit->SetRegister(9, slow + 64);
        process.jit->SetRegister(10, 3);
        process.Run(kCode);
        if (process.jit->GetRegister(2) != kLoops * (a + b) || process.jit->GetRegister(0) != slow || process.jit->GetRegister(9) != slow + 64) {
            break;
        }
    }
    stop = true;
    invalidator.join();
    REQUIRE(process.jit->GetRegister(2) == kLoops * (a + b));
    REQUIRE(process.jit->GetRegister(0) == slow);
    REQUIRE(process.jit->GetRegister(9) == slow + 64);
}
