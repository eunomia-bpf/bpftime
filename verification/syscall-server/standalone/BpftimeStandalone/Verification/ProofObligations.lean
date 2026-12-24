import BpftimeSyscallServerRs.Extraction.Funs
import BpftimeStandalone.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_standalone
set_option linter.concreteInstances false

namespace BpftimeStandalone

theorem shared_encoding (low high) :
    local_epoll.pair low high = bpftime_syscall_server_rs.local_epoll.pair low high := rfl

theorem shared_high (id) :
    local_epoll.high id = bpftime_syscall_server_rs.local_epoll.high id := rfl

theorem shared_classification [Calls] [bpftime_syscall_server_rs.Calls] (fd)
    (h : Calls.owner fd = bpftime_syscall_server_rs.Calls.owner fd) :
    local_epoll.is_epoll fd = bpftime_syscall_server_rs.local_epoll.is_epoll fd := by
  unfold local_epoll.is_epoll bpftime_syscall_server_rs.local_epoll.is_epoll
  rw [h]

end BpftimeStandalone
