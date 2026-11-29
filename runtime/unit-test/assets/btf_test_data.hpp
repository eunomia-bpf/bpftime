/* SPDX-License-Identifier: MIT */
#pragma once
#include <linux/btf.h>
#include <cstddef>
#include <cstdint>
struct int_btf_test_data {
	btf_header header{ BTF_MAGIC,
			   BTF_VERSION,
			   0,
			   sizeof(btf_header),
			   0,
			   sizeof(btf_type) + 4,
			   sizeof(btf_type) + 4,
			   5 };
	btf_type type{ 1, BTF_KIND_INT << 24, { .size = 4 } };
	uint32_t encoding = (BTF_INT_SIGNED << 24) | 32;
	char strings[5] = { 0, 'i', 'n', 't', 0 };
};
inline constexpr size_t int_btf_test_size =
	offsetof(int_btf_test_data, strings) + 5;
