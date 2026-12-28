import BpftimeRuntime.Extraction.Types
namespace bpftime_runtime

def core.mem.size_of (α : Type) [Layout α] := ok (Layout.bytes α)
def core.sync.atomic.AtomicU64Align8U64.load (n : Nat) (_ : core.sync.atomic.Ordering) := ok n
def shm.lock.bpftime_shm_lock_try_acquire (s : sys.lock.RawLock) := ok s.mutex.acquired
def shm.lock.skipped := ok ()

end bpftime_runtime
