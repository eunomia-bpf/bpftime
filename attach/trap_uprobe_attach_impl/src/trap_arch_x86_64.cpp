// SPDX-License-Identifier: MIT
// Exact one-byte RET sites. Return probes and overrides are rejected at admission.
#include "trap_arch.hpp"
#include <cstring>

namespace bpftime::attach::trap::arch {
const char *name() { return "x86_64-exact-ret"; }
std::optional<insn_info> decode(const uint8_t *code, std::string &err) {
    if (*code != 0xc3) { err = "only single-byte C3 return sites are supported"; return {}; }
    return insn_info{1, insn_kind::execute_out_of_line};
}
size_t trap_bytes(size_t, uint8_t out[MAX_TRAP_LEN]) { out[0] = 0xcc; return 1; }
uintptr_t trap_pc(const ucontext_t *uc) { return uc->uc_mcontext.gregs[REG_RIP] - 1; }
void set_pc(ucontext_t *uc, uintptr_t pc) { uc->uc_mcontext.gregs[REG_RIP] = pc; }
uintptr_t get_sp(const ucontext_t *uc) { return uc->uc_mcontext.gregs[REG_RSP]; }
// These operations belong to entry/return-address hijacking, which this
// architecture deliberately rejects in attach_at before arming a site.
uintptr_t get_return_address(const ucontext_t *) { return 0; }
void set_return_address(ucontext_t *, uintptr_t) {}
void do_return(ucontext_t *, uint64_t) {}
uint64_t get_return_value(const ucontext_t *uc) { return uc->uc_mcontext.gregs[REG_RAX]; }
void fill_pt_regs(const ucontext_t *uc, uintptr_t pc, bpftime::pt_regs &r) {
    const auto *g = uc->uc_mcontext.gregs;
    r = {static_cast<uint64_t>(g[REG_R15]), static_cast<uint64_t>(g[REG_R14]),
         static_cast<uint64_t>(g[REG_R13]), static_cast<uint64_t>(g[REG_R12]),
         static_cast<uint64_t>(g[REG_RBP]), static_cast<uint64_t>(g[REG_RBX]),
         static_cast<uint64_t>(g[REG_R11]), static_cast<uint64_t>(g[REG_R10]),
         static_cast<uint64_t>(g[REG_R9]), static_cast<uint64_t>(g[REG_R8]),
         static_cast<uint64_t>(g[REG_RAX]), static_cast<uint64_t>(g[REG_RCX]),
         static_cast<uint64_t>(g[REG_RDX]), static_cast<uint64_t>(g[REG_RSI]),
         static_cast<uint64_t>(g[REG_RDI]), static_cast<uint64_t>(-1), pc,
         static_cast<uint64_t>(g[REG_CSGSFS] & 0xffff), static_cast<uint64_t>(g[REG_EFL]),
         static_cast<uint64_t>(g[REG_RSP]), 0};
}
bool get_arg(const bpftime::pt_regs &r, unsigned n, uint64_t *v) {
    const uint64_t args[] = {r.di, r.si, r.dx, r.cx, r.r8, r.r9};
    if (n >= 6) return false;
    *v = args[n]; return true;
}
bool prepare_out_of_line(const uint8_t *orig, const insn_info &info, uintptr_t,
        uint8_t *slot, size_t size, size_t *trap_offset, std::string &err) {
    if (info.len != 1 || *orig != 0xc3 || size < 2) { err = "invalid exact-C3 slot"; return false; }
    slot[0] = 0xc3; slot[1] = 0xcc; *trap_offset = 1; return true;
}
void emulate(ucontext_t *, const uint8_t *, const insn_info &, uintptr_t) {}
void flush_icache(void *p, size_t n) { __builtin___clear_cache(static_cast<char *>(p), static_cast<char *>(p) + n); }
}
