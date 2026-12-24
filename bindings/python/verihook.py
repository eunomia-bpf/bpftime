"""Raw ctypes API. Keep callbacks and user storage alive through quiescent reclaim."""
import ctypes as c

IH_QUIESCENT, IH_LIVE, IH_HOTPATCH = 1, 2, 4
IH_FAST_ABI, IH_INT_ONLY, IH_STACK_FRAME = 8, 16, 32


class Context(c.Structure):
    _fields_ = [
        ("args", c.c_uint64 * 8), ("retval", c.c_uint64), ("sp", c.c_uint64),
        ("ip", c.c_uint64), ("flags", c.c_uint64), ("override_value", c.c_uint64),
        ("overridden", c.c_uint64), ("gpr", c.c_uint64 * 32),
    ]


Callback = c.CFUNCTYPE(None, c.POINTER(Context), c.c_void_p)


class Options(c.Structure):
    _fields_ = [
        ("entry", Callback), ("leave", Callback), ("replace", Callback),
        ("user", c.c_void_p), ("flags", c.c_uint64),
    ]


def load(path):
    """Return a typed library. Inspect the output handle even on attach errors."""
    lib = c.CDLL(path)
    ptr, word = c.c_void_p, c.c_size_t
    slot = c.POINTER(ptr)
    for name, args, result in (
        ("ih_attach", [ptr, c.POINTER(Options), slot], c.c_int),
        ("ih_got_attach", [slot, c.POINTER(Options), slot], c.c_int),
        ("ih_got_find", [c.c_char_p, c.c_char_p, c.POINTER(slot)], c.c_int),
        ("ih_pointer_replace", [slot, ptr, ptr], c.c_int),
        ("ih_set_leave", [ptr, Callback], c.c_int),
        ("ih_detach", [ptr], c.c_int),
        ("ih_enable", [ptr], c.c_int),
        ("ih_reclaim_quiescent", [ptr], c.c_int),
        ("ih_saved_return_pc", [], word),
        ("ih_resolve_return_pc", [word, word, c.POINTER(word)], word),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    return lib
