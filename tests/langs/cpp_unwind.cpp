extern "C" {
#include "inline_hook.h"
}
#include <initializer_list>
#include <cassert>
#include <cstdio>

static int destroyed, entries, leaves;
struct Scope {
    ~Scope() { ++destroyed; }
};

__attribute__((noipa, aligned(65536), section("probe"), patchable_function_entry(16, 0)))
static int target(int n) {
    Scope s;
    if (n < -1) return target(n + 1) - 1;
    if (n == -1) throw 42;
    if (n) return target(n - 1) + 1;
    return 7;
}

static void enter(ih_context *, void *) { ++entries; }
static void leave(ih_context *, void *) { ++leaves; }

int main() {
    for (int mode : {0, 8, 16}) {
        for (bool pending : {false, true}) {
            ih_options opts{enter, pending ? leave : nullptr, nullptr, nullptr,
                            IH_QUIESCENT | static_cast<unsigned>(mode)};
            ih_site *site;
            assert(!ih_attach((void *)target, &opts, &site));
            entries = leaves = destroyed = 0;
            int calls = 0;
            for (int i = 0; i < 100; ++i) {
                // Alternate shallow throws with a throw just beyond the 23 saved links.
                int depth = i % 2 ? 24 : 3;
                calls += depth + 3;
                try {
                    target(-depth);
                    assert(false);
                } catch (int value) {
                    assert(value == 42);
                }
                assert(target(2) == 9);
            }
            assert(entries == calls && destroyed == calls && leaves == (pending ? 300 : 0));
            assert(!ih_detach(site) && !ih_reclaim_quiescent(site));
            std::printf("C++ unwind mode %d pending %d passed\n", mode, pending);
        }
    }
}
