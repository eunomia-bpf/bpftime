#include "bpftime_shm.h"
#include <cstdio>

int main()
{
    bpftime_initialize_global_shm(SHM_CREATE_OR_OPEN);
    if (!bpftime_global_shm_is_initialized())
        return 1;
    const bool failed = bpftime_import_global_shm_from_json("ebpf.json") ||
                        bpftime_export_global_shm_to_json("example_shm.json");
    if (failed)
        std::perror("shared memory snapshot");
    bpftime_remove_global_shm();
    return failed;
}
