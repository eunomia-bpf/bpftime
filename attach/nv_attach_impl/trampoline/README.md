# CUDA helper trampoline

Run `make` here to regenerate `../trampoline_ptx.h` from the device code
and build `./test`. On a CUDA host, run `./test` to launch two independently
loaded copies of the bundled trampoline on separate streams. Each sends a
different map ID through the same pinned mailbox. The test checks that the
mailbox lock is held for both requests and released at completion.
