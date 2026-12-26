#define _GNU_SOURCE
#include <assert.h>
#include <link.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include "inline_hook.h"

/*
 * Regression test for IH_STACK_FRAME (eBPF DWARF stack-delta unwinder parity):
 * Implements the strict CFA/FP/RA-only DWARF unwind rules used by eBPF
 * stack-delta profilers (such as opentelemetry-ebpf-profiler):
 *   - Rejects any CIE with signal-frame augmentation ('S')
 *   - Rejects any FDE with DW_CFA_expression (0x10) or DW_CFA_val_expression (0x16)
 *   - Tracks ONLY (PC, SP, FP, RA); never reads or restores r15 (x86_64) / x28 (aarch64)
 *
 * Inside the hooked function, nested callees pin r15 / x28 to a poison sentinel
 * across the unwind probe, reproducing real callee-saved register clobbering.
 */

static uint64_t read_uleb(const uint8_t **p, const uint8_t *end) {
    uint64_t v = 0;
    unsigned shift = 0;
    while (*p < end) {
        uint8_t b = *(*p)++;
        v |= (uint64_t)(b & 0x7fu) << shift;
        if (!(b & 0x80u)) break;
        shift += 7;
    }
    return v;
}

static int64_t read_sleb(const uint8_t **p, const uint8_t *end) {
    uint64_t v = 0;
    unsigned shift = 0;
    uint8_t b = 0;
    while (*p < end) {
        b = *(*p)++;
        v |= (uint64_t)(b & 0x7fu) << shift;
        shift += 7;
        if (!(b & 0x80u)) break;
    }
    if (shift < 64 && (b & 0x40u))
        v |= ~0ULL << shift;
    return (int64_t)v;
}

static uintptr_t read_enc(const uint8_t **p, uint8_t enc, uintptr_t datarel_base) {
    if (enc == 0xff) return 0;
    uintptr_t loc = (uintptr_t)*p;
    int64_t val = 0;
    switch (enc & 0x0f) {
    case 0x00: { uintptr_t x; memcpy(&x, *p, sizeof x); *p += sizeof x; val = (int64_t)x; break; }
    case 0x02: { uint16_t x; memcpy(&x, *p, 2); *p += 2; val = (int64_t)x; break; }
    case 0x03: { uint32_t x; memcpy(&x, *p, 4); *p += 4; val = (int64_t)x; break; }
    case 0x04: { uint64_t x; memcpy(&x, *p, 8); *p += 8; val = (int64_t)x; break; }
    case 0x0a: { int16_t x; memcpy(&x, *p, 2); *p += 2; val = x; break; }
    case 0x0b: { int32_t x; memcpy(&x, *p, 4); *p += 4; val = x; break; }
    case 0x0c: { int64_t x; memcpy(&x, *p, 8); *p += 8; val = x; break; }
    default: assert(0 && "unsupported DWARF pointer encoding");
    }
    switch (enc & 0x70) {
    case 0x00: return (uintptr_t)val;
    case 0x10: return (uintptr_t)((intptr_t)loc + val);
    case 0x30: return (uintptr_t)((intptr_t)datarel_base + val);
    default: assert(0 && "unsupported DWARF base encoding");
    }
    return 0;
}

typedef struct {
    uintptr_t target_pc;
    int found;
    uintptr_t fde_start;
    uintptr_t fde_end;
    int cfa_reg;
    int64_t cfa_off;
    int fp_saved;
    int64_t fp_cfa_off;
    int ra_saved;
    int64_t ra_cfa_off;
    int has_signal_cie;
    int has_expression;
} EbpfRow;

static void eval_cfi(const uint8_t *ins, const uint8_t *end, uintptr_t pc_begin,
                     uintptr_t target_pc, uint64_t code_align, int64_t data_align,
                     EbpfRow *row) {
#if defined(__x86_64__)
    const int FP_REG = 6, RA_REG = 16;
#elif defined(__aarch64__)
    const int FP_REG = 29, RA_REG = 30;
#endif
    uintptr_t loc = pc_begin;
    EbpfRow saved_stack[4];
    int sp_depth = 0;
    const uint8_t *p = ins;
    while (p < end) {
        if (loc > target_pc) break;
        uint8_t op = *p++;
        uint8_t hi = op & 0xc0u;
        if (hi == 0x40u) {
            loc += (uintptr_t)(op & 0x3fu) * code_align;
        } else if (hi == 0x80u) {
            int reg = (int)(op & 0x3fu);
            uint64_t f = read_uleb(&p, end);
            if (reg == FP_REG) { row->fp_saved = 1; row->fp_cfa_off = (int64_t)f * data_align; }
            if (reg == RA_REG) { row->ra_saved = 1; row->ra_cfa_off = (int64_t)f * data_align; }
        } else if (hi == 0xc0u) {
            int reg = (int)(op & 0x3fu);
            if (reg == FP_REG) row->fp_saved = 0;
            if (reg == RA_REG) row->ra_saved = 0;
        } else {
            switch (op) {
            case 0x00: break;
            case 0x02: loc += (uintptr_t)(*p++) * code_align; break;
            case 0x03: { uint16_t d; memcpy(&d, p, 2); p += 2; loc += d * code_align; break; }
            case 0x04: { uint32_t d; memcpy(&d, p, 4); p += 4; loc += d * code_align; break; }
            case 0x05: {
                uint64_t reg = read_uleb(&p, end), f = read_uleb(&p, end);
                if ((int)reg == FP_REG) { row->fp_saved = 1; row->fp_cfa_off = (int64_t)f * data_align; }
                if ((int)reg == RA_REG) { row->ra_saved = 1; row->ra_cfa_off = (int64_t)f * data_align; }
                break;
            }
            case 0x06: {
                uint64_t reg = read_uleb(&p, end);
                if ((int)reg == FP_REG) row->fp_saved = 0;
                if ((int)reg == RA_REG) row->ra_saved = 0;
                break;
            }
            case 0x07: case 0x08: (void)read_uleb(&p, end); break;
            case 0x09: (void)read_uleb(&p, end); (void)read_uleb(&p, end); break;
            case 0x0a: assert(sp_depth < 4); saved_stack[sp_depth++] = *row; break;
            case 0x0b: assert(sp_depth > 0); *row = saved_stack[--sp_depth]; break;
            case 0x0c:
                row->cfa_reg = (int)read_uleb(&p, end);
                row->cfa_off = (int64_t)read_uleb(&p, end);
                break;
            case 0x0d: row->cfa_reg = (int)read_uleb(&p, end); break;
            case 0x0e: row->cfa_off = (int64_t)read_uleb(&p, end); break;
            case 0x0f:
            case 0x10:
            case 0x16: {
                row->has_expression = 1;
                if (op != 0x0f) (void)read_uleb(&p, end);
                uint64_t len = read_uleb(&p, end);
                p += len;
                break;
            }
            case 0x11: {
                uint64_t reg = read_uleb(&p, end);
                int64_t sf = read_sleb(&p, end);
                if ((int)reg == FP_REG) { row->fp_saved = 1; row->fp_cfa_off = sf * data_align; }
                if ((int)reg == RA_REG) { row->ra_saved = 1; row->ra_cfa_off = sf * data_align; }
                break;
            }
            case 0x12:
                row->cfa_reg = (int)read_uleb(&p, end);
                row->cfa_off = read_sleb(&p, end) * data_align;
                break;
            case 0x13: row->cfa_off = read_sleb(&p, end) * data_align; break;
            case 0x2e: (void)read_uleb(&p, end); break;
            default:
                row->has_expression = 1;
                return;
            }
        }
    }
}

static int parse_fde_for_pc(const uint8_t *fde, uintptr_t hdr_base, EbpfRow *row) {
    uint32_t fde_len;
    memcpy(&fde_len, fde, 4);
    assert(fde_len != 0 && fde_len != 0xffffffffu);
    const uint8_t *fde_end = fde + 4 + fde_len;
    uint32_t cie_ptr;
    memcpy(&cie_ptr, fde + 4, 4);
    assert(cie_ptr != 0);
    const uint8_t *cie = (fde + 4) - cie_ptr;
    uint32_t cie_len;
    memcpy(&cie_len, cie, 4);
    const uint8_t *cie_end = cie + 4 + cie_len;
    const uint8_t *cp = cie + 8;
    uint8_t ver = *cp++;
    assert(ver == 1 || ver == 3);
    const char *aug = (const char *)cp;
    while (*cp++) {}
    uint64_t code_align = read_uleb(&cp, cie_end);
    int64_t data_align = read_sleb(&cp, cie_end);
    (void)read_uleb(&cp, cie_end);

    uint8_t fde_enc = 0;
    int has_z = (aug[0] == 'z');
    if (has_z) {
        uint64_t alen = read_uleb(&cp, cie_end);
        const uint8_t *ap = cp;
        cp += alen;
        for (const char *a = aug + 1; *a; ++a) {
            if (*a == 'R') fde_enc = *ap++;
            else if (*a == 'P') { uint8_t pe = *ap++; (void)read_enc(&ap, pe, hdr_base); }
            else if (*a == 'L') { (void)*ap++; }
            else if (*a == 'S') { row->has_signal_cie = 1; }
        }
    } else if (strchr(aug, 'S')) {
        row->has_signal_cie = 1;
    }

    const uint8_t *fp = fde + 8;
    uintptr_t pc_begin = read_enc(&fp, fde_enc, hdr_base);
    uintptr_t pc_range = read_enc(&fp, fde_enc & 0x0fu, hdr_base);
    if (has_z) {
        uint64_t alen = read_uleb(&fp, fde_end);
        fp += alen;
    }
    if (row->target_pc < pc_begin || row->target_pc >= pc_begin + pc_range)
        return 0;

    row->found = 1;
    row->fde_start = pc_begin;
    row->fde_end = pc_begin + pc_range;
#if defined(__x86_64__)
    row->ra_saved = 1;
    row->ra_cfa_off = -8;
#endif
    eval_cfi(cp, cie_end, pc_begin, row->target_pc, code_align, data_align, row);
    eval_cfi(fp, fde_end, pc_begin, row->target_pc, code_align, data_align, row);
    return 1;
}

static int find_eh_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    EbpfRow *row = (EbpfRow *)data;
    const ElfW(Phdr) *eh_hdr = NULL;
    int in_exec = 0;
    for (int i = 0; i < info->dlpi_phnum; ++i) {
        const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
        if (ph->p_type == PT_LOAD && (ph->p_flags & PF_X)) {
            uintptr_t lo = info->dlpi_addr + ph->p_vaddr;
            uintptr_t hi = lo + ph->p_memsz;
            if (row->target_pc >= lo && row->target_pc < hi) in_exec = 1;
        } else if (ph->p_type == PT_GNU_EH_FRAME) {
            eh_hdr = ph;
        }
    }
    if (!in_exec || !eh_hdr) return 0;

    uintptr_t hdr_addr = info->dlpi_addr + eh_hdr->p_vaddr;
    const uint8_t *p = (const uint8_t *)hdr_addr;
    assert(p[0] == 1);
    uint8_t eh_ptr_enc = p[1];
    uint8_t fde_cnt_enc = p[2];
    uint8_t tbl_enc = p[3];
    p += 4;
    (void)read_enc(&p, eh_ptr_enc, hdr_addr);
    uintptr_t fde_count = read_enc(&p, fde_cnt_enc, hdr_addr);

    assert(tbl_enc == 0x3b);
    const int32_t *tbl = (const int32_t *)p;
    size_t lo = 0, hi = (size_t)fde_count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        uintptr_t start = (uintptr_t)((intptr_t)hdr_addr + tbl[2 * mid]);
        if (start <= row->target_pc) lo = mid + 1;
        else hi = mid;
    }
    if (lo == 0) return 0;
    uintptr_t fde_addr = (uintptr_t)((intptr_t)hdr_addr + tbl[2 * (lo - 1) + 1]);
    return parse_fde_for_pc((const uint8_t *)fde_addr, hdr_addr, row);
}

static size_t ebpf_dwarf_unwind(uintptr_t pc, uintptr_t sp, uintptr_t fp,
                                uintptr_t *out_pcs, size_t max_frames,
                                int *saw_plain_stack_frame_stub) {
#if defined(__x86_64__)
    const int SP_REG = 7, FP_REG = 6;
#elif defined(__aarch64__)
    const int SP_REG = 31, FP_REG = 29;
#endif
    size_t n = 0;
    while (n < max_frames && pc != 0) {
        out_pcs[n++] = pc;
        EbpfRow row;
        memset(&row, 0, sizeof row);
        row.target_pc = (n == 1) ? pc : (pc - 1);
        dl_iterate_phdr(find_eh_cb, &row);
        if (!row.found) break;
        if (row.has_signal_cie || row.has_expression) break;
        if (row.cfa_reg != SP_REG && row.cfa_reg != FP_REG) break;

        uintptr_t base = (row.cfa_reg == SP_REG) ? sp : fp;
        uintptr_t cfa = (uintptr_t)((intptr_t)base + row.cfa_off);
        if (cfa <= sp) break;

        if (row.cfa_reg == SP_REG && row.cfa_off == 16 &&
            row.fp_saved && row.fp_cfa_off == -16 &&
            row.ra_saved && row.ra_cfa_off == -8) {
            (*saw_plain_stack_frame_stub)++;
        }

        uintptr_t next_fp = row.fp_saved ? *(const uintptr_t *)(cfa + row.fp_cfa_off) : fp;
        if (!row.ra_saved) break;
        uintptr_t next_pc = *(const uintptr_t *)(cfa + row.ra_cfa_off);
        sp = cfa;
        fp = next_fp;
        pc = next_pc;
    }
    return n;
}

static uintptr_t g_unwind_pcs[64];
static volatile size_t g_unwind_count;
static volatile int g_plain_stub_hits;
static volatile int g_entry_hits, g_leave_hits;
static volatile uintptr_t g_saved_ret_pc;
static volatile int g_override_active;
static volatile uint64_t g_last_retval;
static volatile int g_unwind_in_leave;
static uintptr_t g_leave_unwind_pcs[64];
static volatile size_t g_leave_unwind_count;
static sigjmp_buf g_jmp_env;

static void on_entry(ih_context *c, void *u) {
    (void)u;
    g_entry_hits++;
    if (g_override_active) {
        c->overridden = 1;
        c->override_value = 9999;
    }
}

static void capture_unwind_into(uintptr_t *pcs, volatile size_t *count, volatile int *stub_hits);

static void on_leave(ih_context *c, void *u) {
    (void)u;
    g_leave_hits++;
    g_last_retval = c->retval;
    g_saved_ret_pc = ih_saved_return_pc();
    if (g_unwind_in_leave) {
        volatile int ignored = 0;
        capture_unwind_into(g_leave_unwind_pcs, &g_leave_unwind_count, &ignored);
    }
}

__attribute__((noinline)) static void capture_unwind_into(uintptr_t *pcs,
                                                          volatile size_t *count,
                                                          volatile int *stub_hits) {
    uintptr_t pc = 0, sp = 0, fp = 0;
#if defined(__x86_64__)
    __asm__ volatile(
        "lea 1f(%%rip), %0\n\t"
        "mov %%rsp, %1\n\t"
        "mov %%rbp, %2\n\t"
        "1:"
        : "=r"(pc), "=r"(sp), "=r"(fp));
#elif defined(__aarch64__)
    __asm__ volatile(
        "adr %0, 1f\n\t"
        "mov %1, sp\n\t"
        "mov %2, x29\n\t"
        "1:"
        : "=r"(pc), "=r"(sp), "=r"(fp));
#endif
    int hits = 0;
    *count = ebpf_dwarf_unwind(pc, sp, fp, pcs, 64, &hits);
    *stub_hits = hits;
}

__attribute__((noinline)) static void capture_unwind_here(void) {
    capture_unwind_into(g_unwind_pcs, &g_unwind_count, &g_plain_stub_hits);
}

__attribute__((noinline)) int64_t inner_clobber_2(int64_t x) {
    volatile int64_t sink = x + 3;
#if defined(__x86_64__)
    register uint64_t poison __asm__("r15") = 0xdeadbeefcafebabeULL;
    __asm__ volatile("" : "+r"(poison));
    capture_unwind_here();
    __asm__ volatile("" : "+r"(poison));
#elif defined(__aarch64__)
    register uint64_t poison __asm__("x28") = 0xdeadbeefcafebabeULL;
    __asm__ volatile("" : "+r"(poison));
    capture_unwind_here();
    __asm__ volatile("" : "+r"(poison));
#endif
    return sink + (int64_t)(poison & 1) + 1;
}

__attribute__((noinline)) int64_t inner_clobber_1(int64_t x) {
    volatile int64_t v = inner_clobber_2(x + 2);
    return v * 2;
}

__attribute__((noinline)) int64_t hooked_target(int64_t a, int64_t b, int64_t c,
                                                int64_t d, int64_t e, int64_t f) {
    volatile int64_t sum = a + b + c + d + e + f;
    return inner_clobber_1(sum);
}

__attribute__((noinline)) int64_t mid_caller(int64_t x) {
    volatile int64_t r = hooked_target(x, x + 1, x + 2, x + 3, x + 4, x + 5);
    return r + 7;
}

__attribute__((noinline)) int64_t outer_caller(int64_t x) {
    volatile int64_t r = mid_caller(x);
    return r + 11;
}

__attribute__((noinline)) int64_t recursive_sf(int64_t n) {
    if (n <= 0) {
        capture_unwind_here();
        return 1;
    }
    volatile int64_t sub = recursive_sf(n - 1);
    return sub + n;
}

__attribute__((noinline)) int64_t longjmp_target(int64_t x, int do_jump) {
    volatile int64_t v = x * 3;
    if (do_jump) siglongjmp(g_jmp_env, 1);
    return v + 1;
}

__attribute__((noinline)) int64_t mixed_inner(int64_t x) {
    volatile int64_t v = x + 10;
    return v;
}

__attribute__((noinline)) int64_t mixed_outer(int64_t x) {
    volatile int64_t v = mixed_inner(x) + 20;
    return v;
}

static int pc_in_fn(const uintptr_t *pcs, size_t n, const void *fn, size_t max_bytes) {
    uintptr_t lo = (uintptr_t)fn;
    uintptr_t hi = lo + max_bytes;
    for (size_t i = 0; i < n; ++i) {
        if (pcs[i] >= lo && pcs[i] < hi) return 1;
    }
    return 0;
}

static uint64_t read_carrier_reg(void) {
    uint64_t v = 0;
#if defined(__x86_64__)
    __asm__ volatile("mov %%r15, %0" : "=r"(v));
#elif defined(__aarch64__)
    __asm__ volatile("mov %0, x28" : "=r"(v));
#endif
    return v;
}


__attribute__((noinline)) static int64_t stack_arg_target(
    int64_t a1, int64_t a2, int64_t a3, int64_t a4, int64_t a5,
    int64_t a6, int64_t a7, int64_t a8, int64_t a9) {
    int64_t s = a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9;
    __asm__ volatile("" : "+r"(s) : : "memory");
    return s;
}

__attribute__((noinline)) static int64_t variadic_target(int n, ...) {
    va_list ap;
    va_start(ap, n);
    int64_t sum = 0;
    for (int i = 0; i < n; ++i) sum += va_arg(ap, int64_t);
    va_end(ap);
    return sum;
}

int main(void) {
    const uint64_t modes[] = {0, IH_FAST_ABI, IH_INT_ONLY};

    /* 1. Contrast check: default TLS-carrier mode truncates strict eBPF DWARF unwinder
     *    at ih_return (DW_CFA_expression), whereas IH_STACK_FRAME unwinds all the way
     *    to mid_caller and outer_caller across all 3 ABI modes! */
    for (size_t m = 0; m < 3; ++m) {
        ih_site *site = NULL;
        ih_options opts = {
            .entry = on_entry,
            .leave = on_leave,
            .flags = IH_QUIESCENT | modes[m] | IH_STACK_FRAME,
        };
        g_entry_hits = g_leave_hits = 0;
        g_saved_ret_pc = 0;
        g_last_retval = 0;
        g_override_active = 0;
        g_unwind_in_leave = 1;
        g_leave_unwind_count = 0;

        int rc = ih_attach((void *)(uintptr_t)hooked_target, &opts, &site);
        assert(rc == 0 && site != NULL);

        uint64_t carrier_before = read_carrier_reg();
        int64_t res = outer_caller(1);
        uint64_t carrier_after = read_carrier_reg();
        g_unwind_in_leave = 0;

        assert(res == 72);
        assert(g_last_retval == 54);
        assert(carrier_before == carrier_after);
        assert(g_entry_hits == 1 && g_leave_hits == 1);
        assert(g_saved_ret_pc >= (uintptr_t)mid_caller &&
               g_saved_ret_pc < (uintptr_t)mid_caller + 256);
        /* Fast/Int return stubs preserve standard CFI all the way through leave callbacks. */
        if (modes[m] != 0) {
            assert(pc_in_fn(g_leave_unwind_pcs, g_leave_unwind_count,
                            (const void *)(uintptr_t)mid_caller, 256));
            assert(pc_in_fn(g_leave_unwind_pcs, g_leave_unwind_count,
                            (const void *)(uintptr_t)outer_caller, 256));
        }

        assert(g_plain_stub_hits >= 1);
        assert(pc_in_fn(g_unwind_pcs, g_unwind_count, (const void *)(uintptr_t)inner_clobber_1, 256));
        assert(pc_in_fn(g_unwind_pcs, g_unwind_count, (const void *)(uintptr_t)hooked_target, 256));
        assert(pc_in_fn(g_unwind_pcs, g_unwind_count, (const void *)(uintptr_t)mid_caller, 256));
        assert(pc_in_fn(g_unwind_pcs, g_unwind_count, (const void *)(uintptr_t)outer_caller, 256));

        /* Entry override works cleanly with IH_STACK_FRAME (no stack frame pushed). */
        g_override_active = 1;
        g_entry_hits = g_leave_hits = 0;
        int64_t (*volatile call_hooked)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) =
            hooked_target;
        assert(call_hooked(1, 2, 3, 4, 5, 6) == 9999);
        assert(g_entry_hits == 1 && g_leave_hits == 0);
        g_override_active = 0;

        assert(ih_detach(site) == 0);
        assert(ih_reclaim_quiescent(site) == 0);
    }

    /* 2. Deep recursion (6 active IH_STACK_FRAME uretprobes simultaneously). */
    for (size_t m = 0; m < 3; ++m) {
        ih_site *site = NULL;
        ih_options opts = {
            .entry = on_entry,
            .leave = on_leave,
            .flags = IH_QUIESCENT | modes[m] | IH_STACK_FRAME,
        };
        g_entry_hits = g_leave_hits = 0;
        assert(ih_attach((void *)(uintptr_t)recursive_sf, &opts, &site) == 0);
        int64_t r = recursive_sf(5);
        assert(r == 16);
        assert(g_entry_hits == 6 && g_leave_hits == 6);
        assert(g_plain_stub_hits >= 6);
        assert(pc_in_fn(g_unwind_pcs, g_unwind_count, (const void *)(uintptr_t)main, 4096));
        assert(ih_detach(site) == 0 && ih_reclaim_quiescent(site) == 0);
    }

    /* 3. longjmp bypass: bypassed IH_STACK_FRAME frame pruned cleanly on next call. */
    {
        ih_site *site = NULL;
        ih_options opts = {
            .entry = on_entry,
            .leave = on_leave,
            .flags = IH_QUIESCENT | IH_FAST_ABI | IH_STACK_FRAME,
        };
        g_entry_hits = g_leave_hits = 0;
        assert(ih_attach((void *)(uintptr_t)longjmp_target, &opts, &site) == 0);
        if (sigsetjmp(g_jmp_env, 1) == 0) {
            (void)longjmp_target(10, 1);
            assert(0 && "unreachable");
        }
        assert(g_entry_hits == 1 && g_leave_hits == 0);
        assert(longjmp_target(10, 0) == 31);
        assert(g_entry_hits == 2 && g_leave_hits == 1);
        assert(ih_detach(site) == 0 && ih_reclaim_quiescent(site) == 0);
    }

    /* 4. Mixed nesting: IH_STACK_FRAME outer calling TLS-carrier inner AND vice versa. */
    for (int flip = 0; flip < 2; ++flip) {
        ih_site *s_out = NULL, *s_in = NULL;
        ih_options o_out = {
            .entry = on_entry, .leave = on_leave,
            .flags = IH_QUIESCENT | IH_FAST_ABI | (flip ? 0 : IH_STACK_FRAME),
        };
        ih_options o_in = {
            .entry = on_entry, .leave = on_leave,
            .flags = IH_QUIESCENT | IH_INT_ONLY | (flip ? IH_STACK_FRAME : 0),
        };
        g_entry_hits = g_leave_hits = 0;
        assert(ih_attach((void *)(uintptr_t)mixed_outer, &o_out, &s_out) == 0);
        assert(ih_attach((void *)(uintptr_t)mixed_inner, &o_in, &s_in) == 0);
        assert(mixed_outer(5) == 35);
        assert(g_entry_hits == 2 && g_leave_hits == 2);
        assert(ih_detach(s_in) == 0 && ih_reclaim_quiescent(s_in) == 0);
        assert(ih_detach(s_out) == 0 && ih_reclaim_quiescent(s_out) == 0);
    }

    /* 5. Auto IH_STACK_FRAME (flags has NO IH_STACK_FRAME!):
     *    - register-only hooked_target & glibc malloc auto-upgrade to plain CFA/FP/RA
     *    - 9-arg stack_arg_target & variadic_target stay in 0-byte SP shift with intact args. */
    for (size_t m = 0; m < 3; ++m) {
        ih_site *site = NULL;
        ih_options opts = { .entry = on_entry, .leave = on_leave, .flags = IH_QUIESCENT | modes[m] };
        g_entry_hits = g_leave_hits = g_plain_stub_hits = 0;
        g_unwind_count = 0;
        assert(ih_attach((void *)(uintptr_t)hooked_target, &opts, &site) == 0);
        assert(outer_caller(1) == 72);
        assert(g_entry_hits == 1 && g_leave_hits == 1);
        assert(g_plain_stub_hits >= 1);
        assert(pc_in_fn(g_unwind_pcs, g_unwind_count, (const void *)(uintptr_t)outer_caller, 256));
        assert(pc_in_fn(g_unwind_pcs, g_unwind_count, (const void *)(uintptr_t)main, 4096));
        assert(ih_detach(site) == 0 && ih_reclaim_quiescent(site) == 0);

        site = NULL;
        g_entry_hits = g_leave_hits = 0;
        assert(ih_attach((void *)(uintptr_t)stack_arg_target, &opts, &site) == 0);
        assert(stack_arg_target(1, 2, 3, 4, 5, 6, 7, 8, 9) == 45);
        assert(g_entry_hits == 1 && g_leave_hits == 1);
        assert(ih_detach(site) == 0 && ih_reclaim_quiescent(site) == 0);

        site = NULL;
        g_entry_hits = g_leave_hits = 0;
        assert(ih_attach((void *)(uintptr_t)variadic_target, &opts, &site) == 0);
        assert(variadic_target(10, (int64_t)1, (int64_t)2, (int64_t)3, (int64_t)4, (int64_t)5,
                               (int64_t)6, (int64_t)7, (int64_t)8, (int64_t)9, (int64_t)10) == 55);
        assert(g_entry_hits == 1 && g_leave_hits == 1);
        assert(ih_detach(site) == 0 && ih_reclaim_quiescent(site) == 0);
    }
    {
        ih_site *site = NULL;
        ih_options opts = { .entry = on_entry, .leave = on_leave, .flags = IH_QUIESCENT | IH_FAST_ABI };
        g_entry_hits = g_leave_hits = 0;
        assert(ih_attach((void *)(uintptr_t)malloc, &opts, &site) == 0);
        void *volatile ptr = malloc(64);
        assert(ptr != NULL);
        free(ptr);
        assert(g_entry_hits >= 1 && g_leave_hits >= 1);
        assert(ih_detach(site) == 0 && ih_reclaim_quiescent(site) == 0);
    }

    printf("IH_STACK_FRAME eBPF DWARF unwind, recursion, longjmp, and mixed-mode tests passed\n");
    return 0;
}
