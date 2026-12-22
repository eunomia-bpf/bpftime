import ctypes
import gc
import sys
from concurrent.futures import ThreadPoolExecutor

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
