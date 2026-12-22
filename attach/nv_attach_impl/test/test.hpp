#pragma once
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <utility>
#include <vector>

inline std::vector<std::pair<std::string_view, void (*)()>> nv_tests;

#define NV_CASE(name, line)                                                    \
	static void test_##line();                                             \
	static const int reg_##line = (nv_tests.emplace_back(name, test_##line), 0); \
	static void test_##line()
#define NV_CASE_AT(name, line) NV_CASE(name, line)
#define TEST_CASE(name, ...) NV_CASE_AT(name, __LINE__)
#define REQUIRE(...)                                                           \
	((__VA_ARGS__) ? (void)0 :                                              \
	 (std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__), \
	  std::exit(EXIT_FAILURE)))
#define REQUIRE_FALSE(...) REQUIRE(!(__VA_ARGS__))
