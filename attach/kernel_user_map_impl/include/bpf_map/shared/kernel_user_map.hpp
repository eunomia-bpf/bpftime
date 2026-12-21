// SPDX-License-Identifier: MIT
#pragma once

// The runtime dispatches all operations through the registered hook table.
extern "C" void bpftime_register_kernel_user_map_hooks() noexcept;
