#pragma once
#include <cstddef>
#include <cstdint>

// Temporary internal calls from the remaining C++ components until Wave 2.
struct nv_symbols;
struct nv_range {
	uintptr_t addr;
	size_t size;
};
#pragma GCC visibility push(hidden)
extern "C" {
nv_symbols *nv_symbols_new();
void nv_symbols_free(nv_symbols *);
void nv_symbols_add(nv_symbols *, const char *, uintptr_t);
void nv_symbols_sort(nv_symbols *);
const char *nv_symbol(const nv_symbols *, uintptr_t);
void nv_fatbins(const char *, uintptr_t, const nv_range *, size_t, void *,
		void (*)(void *, const uint8_t *, size_t));

int nv_map_create(size_t, uint32_t, int, uint64_t, size_t, size_t, size_t,
		  size_t, void *, void *(*)(void *, size_t));
uint64_t nv_address(void *, bool);
size_t nv_threads(const void *);
void nv_release(void *, bool);
void nv_release_views();
void *nv_lookup(void *, const void *, bool, uint64_t);
int nv_update(void *, const void *, const void *, uint64_t, bool);
int nv_delete(void *, const void *);
int nv_next(void *, const void *, void *);
void nv_drain(void *, void *, void (*)(const void *, uint64_t, void *));

char *nv_rewrite(const char *, const char *);
void nv_string_free(char *);
int nv_compute_capability();
void *nv_load_module(const uint8_t *, uintptr_t, const void *, size_t);
}
#pragma GCC visibility pop
