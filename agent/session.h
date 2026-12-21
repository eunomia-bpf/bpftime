#pragma once

#include "bpftime_runtime_rs.h"
#include "bpftime_attach_ops.h"
#include <stdatomic.h>
#include <string.h>

enum session_op { SESSION_REFRESH, SESSION_DETACH, SESSION_LATE };
// Backend errors are negative. Only admission failures are safe to retry.
enum { SESSION_BUSY = 1 };

extern atomic_bool injected_with_frida;

#pragma GCC visibility push(hidden)
extern atomic_bool ipc_pending;
const BootstrapConfig *agent_config(void);
void set_agent_logger(const char *sink);
void start_preload(void);
#ifdef __APPLE__
bool preload_ready(void);
#endif
bool session_idle(void);
bool active_here(void);
void loader_depth(int delta);
bool delegate_to_resident(const char *data);
int update_session(enum session_op op, const char *data);

bool skip_agent(const char *argv0);
void configure_logger(const char *sink);
int attach_handlers(bpftime_attach_ctx *ctx);
bool forward_refresh(const char *data);
bool read_agent_epoch(uint64_t *epoch);
#pragma GCC visibility pop
