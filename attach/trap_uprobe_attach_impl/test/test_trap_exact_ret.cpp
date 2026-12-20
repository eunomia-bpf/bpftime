// SPDX-License-Identifier: MIT
#include "trap_uprobe_attach_impl.hpp"
#include <catch2/catch_test_macros.hpp>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <csignal>
#include <thread>
#include <vector>

extern "C" int exact_ret_target(int);
extern "C" char exact_ret_site;
asm(".text\n.global exact_ret_target\n.type exact_ret_target,@function\n"
    "exact_ret_target:\n lea 1(%rdi),%eax\n.global exact_ret_site\n"
    "exact_ret_site:\n ret\n.size exact_ret_target,.-exact_ret_target\n");
using namespace bpftime::attach::trap;
namespace {
volatile sig_atomic_t forwarded = 0;
void host_trap(int) { forwarded = 1; }
}
TEST_CASE("Exact C3 preserves native return, concurrency and detach", "[exact-ret]")
{
    struct sigaction old{}, host{};
    host.sa_handler = host_trap;
    sigemptyset(&host.sa_mask);
    REQUIRE(sigaction(SIGTRAP, &host, &old) == 0);
    {
        trap_attach_impl impl;
        std::atomic<unsigned> hits{0}, bad{0};
        REQUIRE(impl.create_uprobe_at((void *)exact_ret_target,
            [](const bpftime::pt_regs &) {}) < 0);
        REQUIRE(impl.create_uretprobe_at(&exact_ret_site,
            [](const bpftime::pt_regs &) {}) == -EOPNOTSUPP);
        REQUIRE(impl.create_uprobe_override_at(&exact_ret_site,
            [](const bpftime::pt_regs &) { return 0; }) == -EOPNOTSUPP);
        auto callback = [&](const bpftime::pt_regs &r) {
            if (r.ip != (uintptr_t)&exact_ret_site || r.ax != r.di + 1)
                bad.fetch_add(1, std::memory_order_relaxed);
            hits.fetch_add(1, std::memory_order_relaxed);
        };
        int id = impl.create_uprobe_at(&exact_ret_site, callback);
        REQUIRE(id >= 0);
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t)
            threads.emplace_back([&] {
                for (int i = 0; i < 1000; ++i)
                    if (exact_ret_target(i) != i + 1) ++bad;
            });
        for (auto &t : threads) t.join();
        CHECK(hits == 4000);
        CHECK(bad == 0);
        REQUIRE(impl.detach_by_id(id) == 0);
        CHECK((unsigned char)exact_ret_site == 0xc3);
        CHECK(exact_ret_target(41) == 42);
        CHECK(hits == 4000);
        REQUIRE(raise(SIGTRAP) == 0);
        CHECK(forwarded == 1);
    }
    REQUIRE(sigaction(SIGTRAP, &old, nullptr) == 0);
}
TEST_CASE("Exact C3 native versus attached cost", "[exact-ret-bench]")
{
    trap_attach_impl impl;
    for (int workers : {1, 4}) {
        for (bool attached : {false, true}) {
            std::atomic<unsigned> hits{0}, bad{0};
            int id = -1;
            if (attached) {
                id = impl.create_uprobe_at(&exact_ret_site,
                    [&](const bpftime::pt_regs &) { ++hits; });
                REQUIRE(id >= 0);
            }
            auto begin = std::chrono::steady_clock::now();
            std::vector<std::thread> threads;
            for (int t = 0; t < workers; ++t)
                threads.emplace_back([&] {
                    for (int i = 0; i < 10000; ++i)
                        if (exact_ret_target(i) != i + 1) ++bad;
                });
            for (auto &t : threads) t.join();
            auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - begin).count();
            CHECK(bad == 0);
            CHECK(hits == (attached ? workers * 10000u : 0u));
            std::printf("workers=%d attached=%d wall_ns_per_call=%.3f\n",
                workers, attached, double(ns) / (workers * 10000));
            if (attached) REQUIRE(impl.detach_by_id(id) == 0);
        }
    }
}
