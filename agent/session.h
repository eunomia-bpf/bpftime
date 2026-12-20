#pragma once

#include <stdbool.h>
#include <sys/types.h>

enum session_op { SESSION_REFRESH, SESSION_DETACH, SESSION_LATE_ATTACH };
// Backend errors are negative. Only admission failures are safe to retry.
enum { SESSION_BUSY = 1, SESSION_EXCEPTION };

#ifndef __cplusplus
#include <stdatomic.h>
#include <string.h>

static inline bool token_is(const char *start, size_t len, const char *word)
{
	return len == strlen(word) && !memcmp(start, word, len);
}
#endif

#pragma GCC visibility push(hidden)
#ifdef __cplusplus
extern "C" {
#else
extern atomic_bool ipc_pending;
#endif
void start_preload(void);
void start_agent_ipc_server_once(void);
void start_agent(const char *data, int *stay_resident);
void set_agent_pid(pid_t pid);
void quiesce_agent_for_process_exit(void);
bool parse_injected_args(const char *data, bool apply_overrides);
int update_session(enum session_op op, const char *data);
void install_agent_bootstrap_logger(void);

bool should_skip_agent_process(const char *argv0);
void configure_agent_logger(const char *sink);
bool init_attach_session(const char *data);
int apply_session_update(enum session_op op, const char *data);
void quiesce_callbacks(void);
#ifdef __linux__
bool forward_refresh(const char *data);
void start_agent_ipc(void);
const char *agent_status(char *buf);
#endif
#ifdef __cplusplus
}
#endif
#pragma GCC visibility pop
