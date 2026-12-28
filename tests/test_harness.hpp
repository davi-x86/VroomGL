#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>

#if defined(__SANITIZE_ADDRESS__)
#define RL_ASAN_ACTIVE 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define RL_ASAN_ACTIVE 1
#else
#define RL_ASAN_ACTIVE 0
#endif
#else
#define RL_ASAN_ACTIVE 0
#endif

#if !RL_ASAN_ACTIVE
#define RL_HAS_ALLOC_COUNTER 1
#else
#define RL_HAS_ALLOC_COUNTER 0
#endif

namespace rl::test {

void ResetAllocCount() noexcept;
void SetAllocCounting(bool enabled) noexcept;
std::size_t GetAllocCount() noexcept;

struct TestCase {
    const char* name = nullptr;
    void (*fn)() = nullptr;
    TestCase* next = nullptr;
};

struct TestFailure {
    std::string message;
};

inline TestCase*& RegistryHead() noexcept {
    static TestCase* head = nullptr;
    return head;
}

inline TestCase*& RegistryTail() noexcept {
    static TestCase* tail = nullptr;
    return tail;
}

inline void RegisterTest(TestCase* tc) noexcept {
    if (!RegistryHead()) {
        RegistryHead() = tc;
        RegistryTail() = tc;
    } else {
        RegistryTail()->next = tc;
        RegistryTail() = tc;
    }
}

template <typename T>
concept StreamPrintable = requires(std::ostream& os, const T& v) {
    os << v;
};

template <typename T>
inline std::string FormatValue(const T& v) {
    if constexpr (StreamPrintable<T>) {
        std::ostringstream oss;
        oss << v;
        return oss.str();
    } else if constexpr (std::is_enum_v<T>) {
        return std::to_string(static_cast<std::underlying_type_t<T>>(v));
    } else {
        return "<unprintable>";
    }
}

inline void Fail(const char* file, int line, const std::string& msg) {
    std::ostringstream oss;
    oss << file << ":" << line << ": " << msg;
    throw TestFailure{oss.str()};
}

template <typename A, typename B>
inline void AssertEq(const A& a, const B& b, const char* expr_a, const char* expr_b,
                     const char* file, int line) {
    if (!(a == b)) {
        std::ostringstream oss;
        oss << "RL_ASSERT_EQ(" << expr_a << ", " << expr_b << ") failed: "
            << FormatValue(a) << " != " << FormatValue(b);
        Fail(file, line, oss.str());
    }
}

inline void AssertNear(double a, double b, double eps,
                       const char* expr_a, const char* expr_b, const char* expr_eps,
                       const char* file, int line) {
    const double diff = std::fabs(a - b);
    if (!(diff <= eps) || std::isnan(a) || std::isnan(b)) {
        std::ostringstream oss;
        oss << "RL_ASSERT_NEAR(" << expr_a << ", " << expr_b << ", " << expr_eps
            << ") failed: |" << a << " - " << b << "| = " << diff << " > " << eps;
        Fail(file, line, oss.str());
    }
}

} // namespace rl::test

#define RL_TEST_CONCAT_IMPL(a, b) a##b
#define RL_TEST_CONCAT(a, b) RL_TEST_CONCAT_IMPL(a, b)

#define RL_TEST(name)                                                       \
    static void RL_TEST_CONCAT(rl_test_fn_, name)();                        \
    namespace {                                                             \
    struct RL_TEST_CONCAT(rl_test_reg_, name) {                             \
        RL_TEST_CONCAT(rl_test_reg_, name)() noexcept {                     \
            static ::rl::test::TestCase tc{                                 \
                #name, &RL_TEST_CONCAT(rl_test_fn_, name), nullptr};        \
            ::rl::test::RegisterTest(&tc);                                  \
        }                                                                   \
    } RL_TEST_CONCAT(rl_test_reg_inst_, name);                              \
    }                                                                       \
    static void RL_TEST_CONCAT(rl_test_fn_, name)()

#define RL_ASSERT(cond)                                                     \
    do {                                                                    \
        if (!(cond)) {                                                      \
            ::rl::test::Fail(__FILE__, __LINE__,                            \
                             std::string("RL_ASSERT(") + #cond + ") failed"); \
        }                                                                   \
    } while (false)

#define RL_ASSERT_EQ(a, b)                                                  \
    ::rl::test::AssertEq((a), (b), #a, #b, __FILE__, __LINE__)

#define RL_ASSERT_NEAR(a, b, eps)                                           \
    ::rl::test::AssertNear(static_cast<double>(a), static_cast<double>(b),  \
                           static_cast<double>(eps), #a, #b, #eps,          \
                           __FILE__, __LINE__)
