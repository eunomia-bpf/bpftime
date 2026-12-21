import InlineHookCore.Isa.X86_64

namespace X86Dispatcher

-- BEGIN TEXT
def tls_addressCode : List (BitVec 8) := [
  0x64, 0x48, 0x8b, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0x48, 0x03, 0x05, 0x00, 0x00, 0x00, 0x00,
  0xc3]

def returnCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x8d, 0x64, 0x24, 0x80, 0x41, 0x53, 0x49, 0xc7, 0xc3, 0x00, 0x00,
  0x00, 0x00, 0xe9, 0x00, 0x00, 0x00, 0x00]

def overrideCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x8d, 0xa4, 0x24, 0x88, 0x00, 0x00, 0x00, 0xc3]

def entryCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0x9c, 0x50, 0x51, 0x52, 0x53, 0x55, 0x56, 0x57, 0x41, 0x50, 0x41, 0x51,
  0x41, 0x52, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x4d, 0x89, 0xdd, 0x48, 0x89, 0xe5,
  0x64, 0x4c, 0x8b, 0x24, 0x25, 0x00, 0x00, 0x00, 0x00, 0x4c, 0x03, 0x25, 0x00, 0x00, 0x00, 0x00,
  0x41, 0x80, 0xbc, 0x24, 0x10, 0x06, 0x00, 0x00, 0x00, 0x75, 0x5c, 0x41, 0xc6, 0x84, 0x24, 0x10,
  0x06, 0x00, 0x00, 0x01, 0x49, 0x81, 0xc4, 0x40, 0x06, 0x00, 0x00, 0x48, 0x83, 0xe4, 0xf0, 0x8b,
  0x05, 0x00, 0x00, 0x00, 0x00, 0x85, 0xc0, 0x74, 0x09, 0x31, 0xd2, 0x49, 0x0f, 0xae, 0x24, 0x24,
  0xeb, 0x05, 0x49, 0x0f, 0xae, 0x04, 0x24, 0x4c, 0x89, 0xdf, 0x48, 0x89, 0xee, 0xfc, 0xe8, 0x00,
  0x00, 0x00, 0x00, 0x48, 0x89, 0x45, 0xf8, 0x8b, 0x05, 0x00, 0x00, 0x00, 0x00, 0x85, 0xc0, 0x74,
  0x09, 0x31, 0xd2, 0x49, 0x0f, 0xae, 0x2c, 0x24, 0xeb, 0x05, 0x49, 0x0f, 0xae, 0x0c, 0x24, 0x41,
  0xc6, 0x44, 0x24, 0xd0, 0x00, 0xeb, 0x08, 0x49, 0x8b, 0x43, 0x28, 0x48, 0x89, 0x45, 0xf8, 0x48,
  0x89, 0xec, 0x41, 0x5f, 0x41, 0x5e, 0x4d, 0x85, 0xed, 0x41, 0x5d, 0x41, 0x5c, 0x41, 0x5a, 0x41,
  0x59, 0x41, 0x58, 0x5f, 0x5e, 0x5d, 0x5b, 0x5a, 0x59, 0x58, 0x74, 0x0a, 0x9d, 0x4c, 0x8b, 0x1c,
  0x24, 0x3e, 0xff, 0x64, 0x24, 0x80, 0x9d, 0x4c, 0x8b, 0x1c, 0x24, 0x48, 0x8d, 0x64, 0x24, 0x80,
  0xc2, 0x00, 0x01]

def fast_overrideCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0xc3]

def fast_entryCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x8d, 0x64, 0x24, 0xf8, 0x41, 0x52, 0x50, 0x41, 0x51, 0x41, 0x50,
  0x51, 0x52, 0x56, 0x57, 0x4c, 0x89, 0xdf, 0x48, 0x89, 0xe6, 0x48, 0x8d, 0x64, 0x24, 0x80, 0x0f,
  0x29, 0x04, 0x24, 0x0f, 0x29, 0x4c, 0x24, 0x10, 0x0f, 0x29, 0x54, 0x24, 0x20, 0x0f, 0x29, 0x5c,
  0x24, 0x30, 0x0f, 0x29, 0x64, 0x24, 0x40, 0x0f, 0x29, 0x6c, 0x24, 0x50, 0x0f, 0x29, 0x74, 0x24,
  0x60, 0x0f, 0x29, 0x7c, 0x24, 0x70, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x49, 0x89, 0xc3, 0x0f, 0x28,
  0x04, 0x24, 0x0f, 0x28, 0x4c, 0x24, 0x10, 0x0f, 0x28, 0x54, 0x24, 0x20, 0x0f, 0x28, 0x5c, 0x24,
  0x30, 0x0f, 0x28, 0x64, 0x24, 0x40, 0x0f, 0x28, 0x6c, 0x24, 0x50, 0x0f, 0x28, 0x74, 0x24, 0x60,
  0x0f, 0x28, 0x7c, 0x24, 0x70, 0x48, 0x8d, 0xa4, 0x24, 0x80, 0x00, 0x00, 0x00, 0x5f, 0x5e, 0x5a,
  0x59, 0x41, 0x58, 0x41, 0x59, 0x58, 0x41, 0x5a, 0x48, 0x8d, 0x64, 0x24, 0x08, 0x3e, 0x41, 0xff,
  0xe3]

def fast_returnCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0x52, 0x50, 0x49, 0xc7, 0xc3, 0x00, 0x00, 0x00, 0x00, 0x4c, 0x89, 0xdf,
  0x48, 0x89, 0xe6, 0x48, 0x8d, 0x64, 0x24, 0xe0, 0x0f, 0x29, 0x04, 0x24, 0x0f, 0x29, 0x4c, 0x24,
  0x10, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x49, 0x89, 0xc3, 0x0f, 0x28, 0x04, 0x24, 0x0f, 0x28, 0x4c,
  0x24, 0x10, 0x48, 0x8d, 0x64, 0x24, 0x20, 0x58, 0x5a, 0x3e, 0x41, 0xff, 0xe3]

def int_entryCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0x48, 0x8d, 0x64, 0x24, 0xf8, 0x41, 0x52, 0x50, 0x41, 0x51, 0x41, 0x50,
  0x51, 0x52, 0x56, 0x57, 0x4c, 0x89, 0xdf, 0x48, 0x89, 0xe6, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x49,
  0x89, 0xc3, 0x5f, 0x5e, 0x5a, 0x59, 0x41, 0x58, 0x41, 0x59, 0x58, 0x41, 0x5a, 0x48, 0x8d, 0x64,
  0x24, 0x08, 0x3e, 0x41, 0xff, 0xe3]

def int_returnCode : List (BitVec 8) := [
  0xf3, 0x0f, 0x1e, 0xfa, 0x52, 0x50, 0x49, 0xc7, 0xc3, 0x00, 0x00, 0x00, 0x00, 0x4c, 0x89, 0xdf,
  0x48, 0x89, 0xe6, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x49, 0x89, 0xc3, 0x58, 0x5a, 0x3e, 0x41, 0xff,
  0xe3]
-- END TEXT

open Isa X86_64
set_option maxHeartbeats 16000000
set_option maxRecDepth 8192

-- Keep offsets and the length of every instruction, including both sides of
-- conditional branches. Empty or undecodable tails cannot match the schedule.
def scan (code : List Byte) : Nat → List (Nat × Op)
  | 0 => []
  | fuel+1 =>
    if code.isEmpty then [] else
    let (n,op) := decode fun i => code[i]?.getD 0
    (n,op) :: scan (code.drop n) fuel

def order : List Reg := [0,1,2,3,5,6,7,8,9,10,12,13,14,15]
def width (r : Reg) := if r.val < 8 then 1 else 2

def prologue : List (Nat × Op) :=
  [(4,.nop),(1,.pushf)] ++ order.map (fun r => (width r,.push r)) ++
  [(3,.mov 13 11),(3,.mov 5 4),(9,.tls 12),(7,.rip 3 12 0 true),
   (9,.guardTest),(2,.jcc 5 92)]

def dispatch : List (Nat × Op) := [
  (9,.guardSet true),(7,.addTLS),(4,.alignSP),(6,.rip 139 0 0 false),
  (2,.testMask),(2,.jcc 4 9),(2,.clearDX),(5,.save false),(2,.jump false false 5),
  (5,.save false),(3,.mov 7 11),(3,.mov 6 5),(1,.cld),(5,.jump true false 0),
  (4,.destination),(6,.rip 139 0 0 false),(2,.testMask),(2,.jcc 4 9),
  (2,.clearDX),(5,.save true),(2,.jump false false 5),(5,.save true),
  (6,.guardSet false),(2,.jump false false 8)]

def nested : List (Nat × Op) := [(4,.original),(4,.destination)]

def epilogue : List (Nat × Op) :=
  [(3,.mov 4 5),(2,.pop 15),(2,.pop 14),(3,.testSite)] ++
  (order.reverse.drop 2).map (fun r => (width r,.pop r)) ++
  [(2,.jcc 4 10),(1,.popf),(4,.reload),(5,.transfer),
   (1,.popf),(4,.reload),(5,.adjust (-128)),(3,.ret 256)]

theorem entry_bytes :
    scan entryCode 80 = prologue ++ dispatch ++ nested ++ epilogue ∧
    ((scan entryCode 80).map Prod.fst).sum = entryCode.length := by decide +kernel

theorem return_bytes : scan returnCode 6 = [(4,.nop),(5,.adjust (-128)),(2,.push 11),
    (7,.imm 11 0),(5,.jump false false 0)] := by decide +kernel

theorem override_bytes : scan overrideCode 4 = [(4,.nop),(8,.adjust 136),(1,.ret 0)] := by
  decide +kernel

def align (p : Addr) := p &&& ~~~(15 : Addr)

theorem call_alignment (p : Addr) :
    (execute {gpr := fun _ => p} .alignSP 0).gpr 4 &&& 15 = 0 := by
  change (p &&& ~~~(15 : Addr)) &&& 15 = 0
  rw [BitVec.and_assoc, show ~~~(15 : Addr) &&& 15 = 0 from by decide]
  exact BitVec.and_zero

-- Frame slots contain register provenance, independent of the saved values.
inductive Cell where
  | g (r : Reg) | flags | extended | other | replacement | destination | fallback | caller
  deriving DecidableEq

structure Frame where
  live : Cell → Cell := id
  stack : CallFrame.Bytes Cell := fun _ => (.other,0)
  tls : Cell := .other
  depth : Nat := 0
  writes : List Nat := []
  pc : Cell := .other

def changeReg (f : Frame) (r v : Cell) : Frame :=
  {f with live := fun i => if i = r then v else f.live i}

def store (f : Frame) (c : Cell) :=
  {f with stack := CallFrame.store f.stack (512-f.depth-8) 8 (f.live c),
          depth := f.depth + 8, writes := (f.depth+8) :: f.writes}

def load (f : Frame) (c : Cell) :=
  changeReg {f with depth := f.depth - 8} c (CallFrame.readAs .other f.stack (512-f.depth) 8)

def trace (f : Frame) : Op → Frame
  | .push r => store f (.g r)
  | .pop r => load f (.g r)
  | .pushf => store f .flags
  | .popf => load f .flags
  | .save false => {f with tls := f.live .extended}
  | .save true => changeReg f .extended f.tls
  | .jump true _ _ => {f with live := fun _ => .other, writes := (f.depth+8) :: f.writes}
  | .adjust d => {f with depth := (f.depth - d.toInt).toNat}
  | .destination => {f with writes := (f.depth+8) :: f.writes}
  | .testSite | .guardTest | .testMask | .cld => changeReg f .flags .other
  | .reload => changeReg f (.g 11) (CallFrame.readAs .other f.stack (512-f.depth) 8)
  | .mov d r => changeReg f (.g d) (f.live (.g r))
  | .tls d | .imm d _ | .rip _ d _ _ => changeReg f (.g d) .other
  | .clearDX => changeReg f (.g 2) .other
  | .original => changeReg f (.g 0) .other
  | _ => f

def route (busy fx resume : Bool) : List Op :=
  let path := if busy then nested else dispatch.take 6 ++
    (if fx then (dispatch.drop 9).take 1 else (dispatch.drop 6).take 3) ++
    (dispatch.drop 10).take 8 ++
    (if fx then (dispatch.drop 21).take 1 else (dispatch.drop 18).take 3) ++ dispatch.drop 22
  let exitOps := epilogue.take 17 ++ if resume then epilogue.drop 20 else (epilogue.drop 17).take 3
  ([Op.adjust (-128),.push 11,.imm 11 0] ++ (prologue ++ path ++ exitOps).map Prod.snd)

def restored (f : Frame) : Bool :=
  (List.range 16).all (fun i => i == 4 || decide (f.live (.g (Fin.ofNat 16 i)) = .g (Fin.ofNat 16 i))) &&
  decide (f.live .flags = .flags) && decide (f.live .extended = .extended) &&
  f.writes.all (fun depth => 136 ≤ depth)

theorem frame_round_trip (busy fx resume : Bool) :
    restored ((route busy fx resume).foldl trace {}) = true := by
  cases busy <;> cases fx <;> cases resume <;> decide +kernel

theorem continuation_sp (p : Addr) : p - 136 + 136 = p := by
  exact BitVec.sub_add_cancel _ _

theorem resume_sp (p : Addr) : p - 136 - 128 + 8 + 256 = p := by
  simp only [BitVec.sub_eq_add_neg, BitVec.add_assoc]
  exact BitVec.add_zero p

end X86Dispatcher

namespace X86Dispatcher
open Isa X86_64
set_option maxRecDepth 8192
set_option maxHeartbeats 16000000

theorem helpers :
    scan tls_addressCode 4 = [(9,.tls 0),(7,.rip 3 0 0 true),(1,.ret 0)] ∧
    scan fast_overrideCode 3 = [(4,.nop),(1,.ret 0)] := by decide +kernel

theorem tls_result (s : State) (slot : Addr) :
    let a := execute s (.tls 0) 0
    let b := execute a (.rip 3 0 0 true) slot
    let r := execute b (.ret 0) 0
    r.gpr 0 = read s.mem s.fs_base 8 + read s.mem slot 8 ∧
      r.rip = read s.mem (s.gpr 4) 8 ∧ r.gpr 4 = s.gpr 4 + 8 := by
  simp [execute,put]
  bv_decide

theorem override_exit (s : State) (fast : Bool) :
    let a := if fast then s else execute s (.adjust 136) 0
    let r := execute a (.ret 0) 0
    r.rip = read s.mem (s.gpr 4 + (if fast then 0 else 136)) 8 ∧
    r.gpr 4 = s.gpr 4 + (if fast then 0 else 136) + 8 ∧ r.gpr 0 = s.gpr 0 := by
  cases fast <;> simp [execute,put]

def quick (leave intOnly : Bool) :=
  if leave then (if intOnly then int_returnCode else fast_returnCode)
  else (if intOnly then int_entryCode else fast_entryCode)

def runOp (leave intOnly replace pending : Bool) (s : CallFrame.State) : Op → CallFrame.State
  | .nop => s
  | .imm d n => {s with g := CallFrame.set s.g d.val (if n == 0 then .zero else .unknown)}
  | .adjust n => {s with sp := (s.sp + n.toInt).toNat}
  | .push r => CallFrame.access {s with sp := s.sp-8} false false r.val (s.sp-8)
  | .pop r => CallFrame.access {s with sp := s.sp+8} true false r.val s.sp
  | .mov d r => {s with g := CallFrame.set s.g d.val (if r.val == 4 then .frame s.sp else s.g r.val)}
  | .movaps load r off =>
    let p := s.sp + off.toNat
    CallFrame.access {s with valid := s.valid && p%16 == 0 && !intOnly} load true r.val p
  | .jump true false _ => CallFrame.dispatch s false leave intOnly replace pending
  | .jump11 => {s with pc := s.g 11}
  | _ => {s with valid := false}

theorem quick_preservation (leave intOnly replace pending : Bool)
    (legal : (leave && (replace || pending)) = false) (allowed : (pending && replace) = false) :
    let code := quick leave intOnly
    let ops := scan code 64
    (ops.map Prod.fst).sum = code.length ∧
      CallFrame.preserved ((ops.map Prod.snd).foldl (runOp leave intOnly replace pending)
        (CallFrame.initial false leave)) false leave intOnly replace pending = true := by
  cases leave <;> cases intOnly <;> cases replace <;> cases pending <;> first | contradiction | decide +kernel

def intStep (call : State → State) (s : State) (op : Op) :=
  match op with
  | .jump true false _ => call s
  | _ => execute s op 0

theorem int_vectors (call : State → State) (integer : ∀ s, (call s).xmm = s.xmm)
    (s : State) (leave : Bool) :
    (((scan (quick leave true) 64).map Prod.snd).foldl (intStep call) s).xmm = s.xmm := by
  cases leave
  · exact integer _
  · exact integer _
end X86Dispatcher

namespace X86Dispatcher
open Isa X86_64
set_option maxHeartbeats 16000000
set_option maxRecDepth 8192

-- The destination at rbp-8 is loaded at [rsp-128] or by ret 256.
-- Dispatch may replace only saved RAX (the fourteenth stacked GPR).
def fullStep (replace resume : Bool) (f : Frame) : Op → Frame
  | .jump true _ _ =>
    {f with live := fun c => if c = .g 0 then (if resume then .caller else .destination) else .other
            stack := if replace then CallFrame.store f.stack (512-f.depth+104) 8 .replacement else f.stack}
  | .original => changeReg f (.g 0) .fallback
  | .destination => {f with stack := CallFrame.store f.stack (512-f.depth-8) 8 (f.live (.g 0))}
  | .transfer => {f with pc := CallFrame.readAs .other f.stack (512-f.depth-128) 8}
  | .ret n => {f with pc := CallFrame.readAs .other f.stack (512-f.depth) 8,
                      depth := f.depth - (8+n.toNat)}
  | op => trace f op

theorem full_transfer (busy fx resume replace : Bool)
    (valid : (busy && resume) = false) (entryOnly : (replace && (busy || resume)) = false) :
    let f := (route busy fx resume).foldl (fullStep replace resume) {}
    f.pc = (if busy then .fallback else if resume then .caller else .destination) ∧
    f.depth = (if resume then 0 else 136) ∧
    f.live (.g 0) = (if replace then .replacement else .g 0) ∧
    restored (changeReg f (.g 0) (.g 0)) = true := by
  cases busy <;> cases fx <;> cases resume <;> cases replace <;>
    first | contradiction | decide +kernel
end X86Dispatcher
