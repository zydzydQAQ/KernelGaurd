#pragma once

#include <exception>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#define KG_ASSERT(cond, msg)                                                                     \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::ostringstream _oss;                                                             \
            _oss << "ASSERT FAILED at " << __FILE__ << ":" << __LINE__ << " (" << #cond << "): " \
                 << (msg);                                                                       \
            throw std::runtime_error(_oss.str());                                                \
        }                                                                                        \
    } while (0)

#define KG_ASSERT_THROWS(expr, msg)                                                              \
    do {                                                                                         \
        bool _threw = false;                                                                     \
        try {                                                                                    \
            (void)(expr);                                                                        \
        } catch (const std::exception&) {                                                        \
            _threw = true;                                                                       \
        }                                                                                        \
        KG_ASSERT(_threw, msg);                                                                  \
    } while (0)

namespace kernelguard::test {

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

inline int run_suite(const std::string& suite_name, const std::vector<TestCase>& cases) {
    size_t passed = 0;
    size_t failed = 0;
    for (const auto& tc : cases) {
        try {
            tc.fn();
            ++passed;
        } catch (const std::exception& ex) {
            ++failed;
            std::cerr << "[" << suite_name << "] FAIL " << tc.name << ": " << ex.what() << "\n";
        } catch (...) {
            ++failed;
            std::cerr << "[" << suite_name << "] FAIL " << tc.name << ": unknown exception\n";
        }
    }
    if (failed == 0) {
        std::cout << "[" << suite_name << "] PASS " << passed << "/" << cases.size()
                  << " test cases\n";
        return 0;
    }
    std::cerr << "[" << suite_name << "] FAILED " << failed << "/" << cases.size()
              << " test cases\n";
    return 1;
}

} // namespace kernelguard::test
