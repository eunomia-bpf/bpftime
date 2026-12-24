import BpftimeSyscallServerRs.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_syscall_server_rs
set_option linter.concreteInstances false

namespace BpftimeSyscallServerRs

theorem high_zero (low) :
    local_epoll.pair low 0#u32 = ok (UScalar.cast .U64 (IScalar.hcast .U32 low)) := by
  have z : UScalar.cast .U64 0#u32 <<< 32#i32 = ok 0#u64 := by rfl
  simp [local_epoll.pair, lift,z]

theorem entry_offset : utils.BASE.val = 2^30 ∧
    utils.syscall_entry 0#u32 = ok 1073741826#u32 := by
  have a : 0#u32 + 1#u32 = ok 1#u32 := by rfl
  have b : 2#u32 * 1#u32 = ok 2#u32 := by rfl
  unfold utils.BASE
  exact ⟨rfl, by simp [utils.syscall_entry,utils.BASE,a,b]; rfl⟩

theorem high_half (id shifted) (h : id >>> 32#i32 = ok shifted) :
    local_epoll.high id = ok (UScalar.cast .U32 shifted) := by simp [local_epoll.high,h]

theorem absent_owner [Calls] (fd) (h : Calls.owner fd = ok .None) :
    local_epoll.is_epoll fd = ok 0#i32 := by
  simp [local_epoll.is_epoll,h,core.option.Option.is_some,core.convert.Into.Blanket.into]
  rfl

theorem final_drain [Calls] : log_output.finish = Calls.drain true := rfl

end BpftimeSyscallServerRs
