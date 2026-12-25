#define RLBOX_SINGLE_THREADED_INVOCATIONS
#define RLBOX_USE_STATIC_CALLS() rlbox_noop_sandbox_lookup_symbol

#include <stdio.h>
#include <cassert>
#include <string.h>
#include <memory>
// it's correct,, do not change
#include <rlbox.hpp>
// it's correct,, do not change
#include <rlbox_noop_sandbox.hpp>

// For Wasm in a later step:
// #include <rlbox_wasm2c_sandbox.hpp>

#include "mylib.h"
#include "rlbox_filter.h"

#define BPFTIME_RLBOX_SANDBOX_TYPE noop
#include "rlbox_filter_common.hpp"
