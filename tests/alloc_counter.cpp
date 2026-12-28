#include "test_harness.hpp"

#include <atomic>
#include <cstdlib>
#include <new>

#if RL_HAS_ALLOC_COUNTER

namespace {
std::atomic<bool> g_count_allocs{false};
std::atomic<std::size_t> g_alloc_count{0};
} // namespace

namespace rl::test {

void ResetAllocCount() noexcept {
    g_alloc_count.store(0, std::memory_order_relaxed);
}

void SetAllocCounting(bool enabled) noexcept {
    g_count_allocs.store(enabled, std::memory_order_seq_cst);
}

std::size_t GetAllocCount() noexcept {
    return g_alloc_count.load(std::memory_order_relaxed);
}

} // namespace rl::test

void* operator new(std::size_t sz) {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz == 0 ? 1 : sz);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void* operator new[](std::size_t sz) {
    return ::operator new(sz);
}

void* operator new(std::size_t sz, std::align_val_t align) {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    const std::size_t a = static_cast<std::size_t>(align);
    const std::size_t padded = ((sz == 0 ? 1 : sz) + a - 1) & ~(a - 1);
    void* p = std::aligned_alloc(a < sizeof(void*) ? sizeof(void*) : a, padded);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void* operator new[](std::size_t sz, std::align_val_t align) {
    return ::operator new(sz, align);
}

void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

void operator delete[](void* ptr) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

void operator delete[](void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::align_val_t) noexcept {
    std::free(ptr);
}

void operator delete[](void* ptr, std::align_val_t) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept {
    std::free(ptr);
}

void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept {
    std::free(ptr);
}

#else

namespace rl::test {

void ResetAllocCount() noexcept {}
void SetAllocCounting(bool) noexcept {}
std::size_t GetAllocCount() noexcept { return 0; }

} // namespace rl::test

#endif
