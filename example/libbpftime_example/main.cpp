#include <iostream>
#include "bpftime_shm.h"
#include "spdlog/spdlog.h"

int main() {
    bpftime_initialize_global_shm(shm_open_type::SHM_CREATE_OR_OPEN);
    const char* jsonFileName = "example_shm.json";
    const char* importJsonName = "ebpf.json";
    SPDLOG_INFO("GLOBAL memory initialized ");
    // load json program to shm
    int rc = bpftime_import_global_shm_from_json(importJsonName);
    // export it to another json file
    if (rc == 0)
        rc = bpftime_export_global_shm_to_json(jsonFileName);
    // remove content from global shm
    bpftime_remove_global_shm();
    return rc != 0;
}
