import ctypes
import gc
import sys
from concurrent.futures import ThreadPoolExecutor
import verihook

hooks = verihook.load(sys.argv[2])
assert ctypes.sizeof(verihook.Context) == 368 and ctypes.sizeof(verihook.Options) == 40
assert hooks.ih_attach(None, None, None) == -22
assert hooks.ih_saved_return_pc() == 0

lib = ctypes.CDLL(sys.argv[1])
lib.start_mode.restype = lib.finish_mode.restype = None


@ctypes.CFUNCTYPE(ctypes.c_int)
def callback():
    return lib.observe()


def worker(i):
    try:
        if i % 25 == 0:
            gc.collect()
        raise ValueError(i)
    except ValueError:
        assert callback() == 1 and lib.observe() == 1


for mode in (0, 8, 16):
    lib.start_mode(mode)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(400)))
    lib.finish_mode(800)
print("Python ctypes passed")
