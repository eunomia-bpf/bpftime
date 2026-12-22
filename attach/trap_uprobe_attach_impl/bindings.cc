// SPDX-License-Identifier: MIT
// C ABI for the inline manager. Linked only into the late-load fixture.
#include <trap_uprobe_attach_impl.hpp>
#include <cstdio>

using namespace bpftime;
using namespace bpftime::attach;
using namespace bpftime::attach::trap;
using Manager = trap_attach_impl;
using Run = int (*)(void *, uint64_t, uint64_t, uint64_t, size_t, uint64_t *);

extern "C" {
Manager *open_manager() { spdlog::set_level(spdlog::level::trace); return new Manager; }
void close_manager(Manager *m) { delete m; }
int remove_id(Manager *m, int id) { return m->detach_by_id(id); }
int remove_site(Manager *m, void *p) { return m->detach_by_func_addr(p); }
void visit(Manager *m, void (*fn)(int, const void *, int)) { m->iterate_attaches(fn); }
void *stack(Manager *m) { return m->call_attach_specific_function("generate_stack", nullptr); }
uint64_t set_result(uint64_t v) { return bpftime_set_retval(v); }
void *symbol(const char *name) { return find_function_addr_by_name(name); }
void *module_base(const char *name) { return get_module_base_addr(name); }
void *module_symbol(const char *path, const char *name) { return find_module_export_by_name(path, name); }

bool mapped_path(const char *name, char *out)
{
    auto path = resolve_mapped_module_path(name);
    if (path)
        std::snprintf(out, PATH_MAX, "%s", path->c_str());
    return path.has_value();
}

int parse_target(const char *spec, uintptr_t *addr, char *module, char *text)
{
    uprobe_attach_private_data data;
    int rc = data.initialize_from_string(spec);
    if (!rc) {
        *addr = data.addr;
        std::snprintf(module, PATH_MAX, "%s", data.module_name.c_str());
        std::snprintf(text, PATH_MAX, "%s", data.to_string().c_str());
    }
    return rc;
}

int add_probe(Manager *m, void *p, int kind, Run run, void *ctx, void (*release)(void *),
              const char *spec)
{
    auto cb = [run, data = std::shared_ptr<void>(ctx, release)](void *mem, size_t n, uint64_t *out) {
        auto *r = static_cast<pt_regs *>(mem);
        return run(data.get(), PT_REGS_PARM1(r), PT_REGS_PARM2(r), PT_REGS_RC(r), n, out);
    };
    if (spec && p)
        return m->attach_at_with_ebpf_callback(p, { cb, kind });
    if (spec) {
        attach_private_data other;
        uprobe_attach_private_data data;
        if (!*spec)
            return m->create_attach_with_ebpf_callback(cb, other, kind);
        int rc = data.initialize_from_string(spec);
        return rc ? rc : m->create_attach_with_ebpf_callback(cb, data, kind);
    }
    uprobe_callback probe;
    if (run)
        probe = [cb](const pt_regs &r) { cb(const_cast<pt_regs *>(&r), sizeof(r), nullptr); };
    if (kind == ATTACH_UPROBE)
        return m->create_uprobe_at(p, std::move(probe));
    if (kind == ATTACH_URETPROBE)
        return m->create_uretprobe_at(p, std::move(probe));
    return m->create_uprobe_override_at(p, std::move(probe));
}
}
