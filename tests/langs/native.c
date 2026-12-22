#include "inline_hook.h"
#include <assert.h>
#include <stdatomic.h>
#include <stdlib.h>

/* Exercise a real libc call through an application-owned dispatch slot. */
static long (*volatile observed)(long) = labs;
static _Atomic unsigned entered, left, replaced;
static ih_site *site;

static void enter(ih_context *ctx, void *data) {
    atomic_fetch_add(&entered, 1);
    if (ctx->args[0] == 1234) {
        ctx->override_value = 42;
        ctx->overridden = 1;
        atomic_fetch_add(&replaced, 1);
    }
}

static void leave(ih_context *ctx, void *data) {
    assert(ctx->retval == 7 && ctx->sp != 0);
    atomic_fetch_add(&left, 1);
}

void start_mode(int mode) {
    entered = left = replaced = 0;
    ih_options o = {.entry = enter, .leave = leave, .flags = IH_LIVE | mode};
    assert(!ih_got_attach((void **)&observed, &o, &site));
}

int observe(void) {
    return observed(-7) == 7 && observed(1234) == 42;
}

void finish_mode(int count) {
    assert(entered == count * 2 && left == count && replaced == count);
    assert(!ih_detach(site) && !ih_reclaim_quiescent(site));
    assert(observed(1234) == 1234);
}

#ifdef NODE
#include <node_api.h>
static napi_value run(napi_env env, napi_callback_info info) {
    size_t n = 1;
    napi_value arg;
    int32_t command;
    assert(napi_get_cb_info(env, info, &n, &arg, NULL, NULL) == napi_ok && n == 1);
    assert(napi_get_value_int32(env, arg, &command) == napi_ok);
    if (command < 0) finish_mode(-command);
    else if (command == 1) assert(observe());
    else start_mode(command);
    return arg;
}
static napi_value init(napi_env env, napi_value exports) {
    napi_value fn;
    assert(napi_create_function(env, "run", 3, run, NULL, &fn) == napi_ok);
    return fn;
}
NAPI_MODULE(probe, init)
#endif

#ifdef JVM
#include <jni.h>
JNIEXPORT void JNICALL Java_JavaJniTest_run(JNIEnv *env, jclass cls, jint command) {
    if (command < 0) finish_mode(-command);
    else if (command == 1) assert(observe());
    else start_mode(command);
}
#endif
