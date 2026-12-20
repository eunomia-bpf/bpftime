#pragma once

#include "bpftime_runtime_rs.h"
#include <sys/types.h>

enum session_op { SESSION_REFRESH, SESSION_DETACH, SESSION_LATE_ATTACH };
// Backend errors are negative. Only admission failures are safe to retry.
enum { SESSION_BUSY = 1, SESSION_EXCEPTION };

#ifndef __cplusplus
#include <stdatomic.h>
#include <string.h>

extern atomic_bool ipc_pending __attribute__((visibility("hidden")));

static inline bool token_is(const char *start, size_t len, const char *word)
{
	return len == strlen(word) && !memcmp(start, word, len);
}
#else
extern "C" {
#endif
extern bool injected_with_frida;

#pragma GCC visibility push(hidden)
const BootstrapConfig *agent_config(void);
void set_agent_logger(const char *sink);
void start_preload(void);
void start_agent(const char *data, int *stay_resident);
void set_agent_pid(pid_t pid);
void quiesce_agent_for_process_exit(void);
bool parse_injected_args(const char *data, bool apply_overrides);
int update_session(enum session_op op, const char *data);

bool skip_agent(const char *argv0);
void configure_logger(const char *sink);
bool init_attach_session(const char *data);
int apply_session_update(enum session_op op, const char *data);
void quiesce_callbacks(void);
#ifdef __linux__
bool forward_refresh(const char *data);
void start_agent_ipc(void);
bool read_agent_epoch(uint64_t *epoch);
#else
static inline void start_agent_ipc(void)
{
}
#endif
#ifdef __cplusplus
}
#endif
#pragma GCC visibility pop
