#define RLBOX_SINGLE_THREADED_INVOCATIONS

// Define the module name for wasm2c (must be defined before including wasm2c headers)
#define RLBOX_WASM2C_MODULE_NAME mylib
// Use static calls for wasm2c
#define RLBOX_USE_STATIC_CALLS() rlbox_wasm2c_sandbox_lookup_symbol

// Include system headers
#include <stdio.h>
#include <cassert>
#include <string.h>
#include <memory>

// Include RLBox headers (before mylib.wasm.h to ensure proper macro definitions)
#include "rlbox.hpp"
#include "rlbox_wasm2c_sandbox.hpp"

// Include the generated wasm2c header
#include "mylib.wasm.h"

#include "rlbox_filter.h"

#define BPFTIME_RLBOX_SANDBOX_TYPE wasm2c
#include "rlbox_filter_common.hpp"
