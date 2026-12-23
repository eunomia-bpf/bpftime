import InlineHookCore.Isa.Memory

namespace X86_64
open Isa
abbrev Reg := Fin 16

-- ModR/M order: AX, CX, DX, BX, SP, BP, SI, DI, R8 through R15.
structure State where
  rip : Addr := 0
  gpr : Reg → Addr := fun _ => 0
  rflags : Addr := 2
  mem : Memory := fun _ => 0
  fs_base : Addr := 0
  xsave_state : BitVec 21504 := 0
  halted : Bool := false
  fault : Bool := false

-- Legacy region of the extended state, byte offset 160.
def State.xmm (s : State) (r : Reg) : BitVec 128 :=
  s.xsave_state.extractLsb' (1280 + 128*r.val) 128

def putXmm (s : State) (r : Reg) (v : BitVec 128) : State :=
  let off := 1280 + 128*r.val
  let mask := (~~~(0 : BitVec 128)).zeroExtend 21504 <<< off
  {s with xsave_state := (s.xsave_state &&& ~~~mask) ||| (v.zeroExtend 21504 <<< off)}

def put (s : State) (r : Reg) (v : Addr) : State :=
  {s with gpr := fun i => if i == r then v else s.gpr i}

def push (s : State) (v : Addr) : State :=
  let p := s.gpr 4 - 8
  put {s with mem := write s.mem p 8 v} 4 p

def flag (f : Addr) (i : Nat) (b : Bool) : Addr :=
  if b then f ||| (1 <<< i) else f &&& ~~~((1 : Addr) <<< i)

def condition (f : Addr) (c : Nat) : Bool :=
  let cf := f.getLsbD 0
  let pf := f.getLsbD 2
  let zf := f.getLsbD 6
  let sf := f.getLsbD 7
  let ofl := f.getLsbD 11
  let pass := match c / 2 with
    | 0 => ofl | 1 => cf | 2 => zf | 3 => cf || zf
    | 4 => sf | 5 => pf | 6 => sf != ofl | _ => zf || (sf != ofl)
  if c % 2 == 1 then !pass else pass

def flags (f a b v : Addr) (bits : Nat) (sub logic : Bool) : Addr :=
  let sign := bits - 1
  let pf := (List.range 8).foldl (fun p i => p != v.getLsbD i) true
  let cf := !logic && (if sub then a < b else v < a)
  let ofl := !logic && ((a.getLsbD sign != b.getLsbD sign) == sub) &&
    (v.getLsbD sign != a.getLsbD sign)
  let f := flag (flag f 0 cf) 2 pf
  let f := if logic then f else flag f 4 ((a ^^^ b ^^^ v).getLsbD 4)
  flag (flag (flag f 6 (v == 0)) 7 (v.getLsbD sign)) 11 ofl

inductive Op where
  | nop | cld | pushf | popf | invalid
  | push (r : Reg) | pop (r : Reg)
  | imm (r : Reg) (v : Addr)
  | mov (d r : Reg)
  | adjust (n : Addr)
  | arith (sub : Bool) (dst : Reg) (imm : Addr)
  | vzero (all : Bool)
  | indirectReg (link : Bool) (r : Reg)
  | jump (call indirect : Bool) (disp : Addr)
  | jcc (c : Nat) (disp : Addr)
  | rip (opc : Nat) (r : Reg) (disp : Addr) (wide : Bool)
  | ret (extra : Addr)
  | tls (r : Reg)
  | save (restore : Bool)
  | guardTest | guardSet (locked : Bool)
  | allocate | header | clearAX | stosq | alignSP | testMask | testSite | clearDX
  | movaps (load : Bool) (r : Reg) (offset : Addr) | jump11
  | destination | original | reload | transfer
  deriving DecidableEq, Repr

abbrev Bytes := Nat → Byte
def dword (b : Bytes) (i : Nat) : Addr :=
  (b (i+3) ++ b (i+2) ++ b (i+1) ++ b i).signExtend 64

def decode (b : Bytes) : Nat × Op :=
  let a := (b 0).toNat
  let c := (b 1).toNat
  let d := (b 2).toNat
  let rex := a >= 0x40 && a < 0x50
  let i := if rex then 1 else 0
  let op := (b i).toNat
  let m := (b (i+1)).toNat
  let r := Fin.ofNat 16 (m / 8 % 8 + (if rex && a &&& 4 != 0 then 8 else 0))
  let rm := Fin.ofNat 16 (m % 8 + (if rex && a % 2 == 1 then 8 else 0))
  let low := Fin.ofNat 16 (op % 8 + (if rex && a % 2 == 1 then 8 else 0))
  let wide := rex && a >= 0x48
  if a == 0x90 then (1,.nop)
  else if a == 0x66 && c == 0x90 then (2,.nop)
  else if a == 0xf3 && c == 15 && d == 30 && b 3 == 250 then (4,.nop)
  else if a == 15 && c == 31 && d == 64 && b 3 == 0 then (4,.nop)
  else if a == 15 && c == 31 && d == 68 && b 3 == 36 then (5,.nop)
  else if a == 0xe8 || a == 0xe9 then (5,.jump (a == 0xe8) false (dword b 1))
  else if a == 0xeb then (2,.jump false false ((b 1).signExtend 64))
  else if a / 16 == 7 then (2,.jcc (a % 16) ((b 1).signExtend 64))
  else if a == 15 && c / 16 == 8 then (6,.jcc (c % 16) (dword b 2))
  else if a == 0xff && (c == 37 || c == 21) then (6,.jump (c == 21) true (dword b 2))
  else if m &&& 199 == 5 && [0x8b,0x8d,0x89,0x03,0x3b,0x39].contains op then
    (i+6,.rip op r (dword b (i+2)) wide)
  else if op / 8 == 10 then (i+1,.push low)
  else if op / 8 == 11 then (i+1,.pop low)
  else if wide && op / 8 == 23 then
    (10,.imm low (((dword b 2).setWidth 32).zeroExtend 64 ||| (dword b 6 <<< 32)))
  else if op == 137 && wide && m >= 192 then (3,.mov rm r)
  else if a == 73 && c == 199 && d == 195 then (7,.imm 11 (dword b 3))
  else if a == 72 && c == 141 && b 3 == 36 && d == 100 then (5,.adjust ((b 4).signExtend 64))
  else if a == 72 && c == 141 && b 3 == 36 && d == 164 then (8,.adjust (dword b 4))
  else if a == 0xc3 then (1,.ret 0)
  else if a == 0xc2 then (3,.ret ((b 2 ++ b 1).zeroExtend 64))
  else if a == 0x9c then (1,.pushf)
  else if a == 0x9d then (1,.popf)
  else if a == 0xfc then (1,.cld)
  else if a == 100 && (c == 76 || c == 72) && d == 139 && b 4 == 37 && dword b 5 == 0 &&
          b 3 == (if c == 76 then 36 else 4) then (9,.tls (if c == 76 then 12 else 0))
  else if a == 65 && c == 128 && d == 188 && b 3 == 36 && dword b 4 == 236 && b 8 == 0 then (9,.guardTest)
  else if a == 65 && c == 198 && d == 132 && b 3 == 36 && dword b 4 == 236 && b 8 == 1 then (9,.guardSet true)
  else if a == 65 && c == 198 && d == 134 && dword b 3 == 236 && b 7 == 0 then (8,.guardSet false)
  else if a == 72 && c == 129 && d == 236 && dword b 3 == 2696 then (7,.allocate)
  else if a == 72 && c == 131 && d == 228 && b 3 == 192 then (4,.alignSP)
  else if a == 73 && c == 141 && d == 188 && b 3 == 36 && dword b 4 == 512 then (8,.header)
  else if a == 49 && c == 192 then (2,.clearAX)
  else if a == 185 then (5,.imm 1 ((dword b 1).setWidth 32 |>.zeroExtend 64))
  else if a == 243 && c == 72 && d == 171 then (3,.stosq)
  else if a == 133 && c == 192 then (2,.testMask)
  else if a == 77 && c == 133 && d == 237 then (3,.testSite)
  else if a == 49 && c == 210 then (2,.clearDX)
  else if a == 73 && c == 15 && d == 174 && b 4 == 36 && [4,12,36,44].contains (b 3).toNat then
    (5,.save ((b 3).getLsbD 3))
  else if a == 72 && c == 137 && d == 69 && b 3 == 248 then (4,.destination)
  else if a == 73 && c == 139 && d == 67 && b 3 == 40 then (4,.original)
  else if a == 76 && c == 139 && d == 28 && b 3 == 36 then (4,.reload)
  else if a == 62 && c == 255 && d == 100 && b 3 == 36 && b 4 == 128 then (5,.transfer)
  else if a == 62 && c == 65 && d == 255 && b 3 == 227 then (4,.jump11)
  else if a == 15 && (c == 40 || c == 41) && b 3 == 36 && (d &&& 199 == 4 || d &&& 199 == 68) then
    let disp := d >= 64
    (if disp then 5 else 4,.movaps (c == 40) (Fin.ofNat 16 (d / 8 % 8))
      (if disp then (b 4).signExtend 64 else 0))
  else if wide && (op == 0x81 || op == 0x83) && m >= 192 &&
      (m / 8 % 8 == 0 || m / 8 % 8 == 5) then
    (if op == 0x83 then 4 else 7, .arith (m / 8 % 8 == 5) rm
      (if op == 0x83 then (b 3).signExtend 64 else dword b 3))
  else if a == 0xc5 && (c == 0xf8 || c == 0xfc) && d == 0x77 then (3,.vzero (c == 0xfc))
  else if op == 0xff && m >= 192 && (m / 8 % 8 == 2 || m / 8 % 8 == 4) then
    (i+2,.indirectReg (m / 8 % 8 == 2) rm)
  else if wide && op == 0x8b && m >= 192 then (3,.mov r rm)
  else (0,.invalid)

-- Standard XSAVE layout for XMM0..15, YMM_Hi128 and ZMM_Hi256.
def clearVectors (v : BitVec 21504) (all : Bool) : BitVec 21504 :=
  let clear := fun (x : BitVec 21504) (start count : Nat) =>
    x &&& ~~~((((1 : BitVec 21504) <<< (8*count)) - 1) <<< (8*start))
  let u := clear (clear v 576 256) 1152 512
  if all then clear u 160 256 else u

def execute (s : State) (op : Op) (next : Addr) : State :=
  let t := {s with rip := next}
  let sp := s.gpr 4
  let base := s.gpr 12
  let data := fun (p : Addr) => read s.mem p 8
  match op with
  | .nop => t
  | .cld => {t with rflags := flag s.rflags 10 false}
  | .push r => push t (s.gpr r)
  | .pop r => put (put t 4 (sp+8)) r (data sp)
  | .pushf => push t (s.rflags &&& ~~~(0x30000 : Addr))
  | .popf => put {t with rflags := data sp} 4 (sp+8)
  | .imm r v => put t r v
  | .mov d r => put t d (s.gpr r)
  | .adjust n => put t 4 (sp+n)
  | .arith sub dst imm =>
    let x := s.gpr dst
    let v := if sub then x-imm else x+imm
    put {t with rflags := flags s.rflags x imm v 64 sub false} dst v
  | .vzero all => {t with xsave_state := clearVectors s.xsave_state all}
  | .indirectReg link r =>
    let u := {t with rip := s.gpr r}
    if link then push u next else u
  | .jump call indirect d =>
    let dest := if indirect then data (next+d) else next+d
    let u := {t with rip := dest}
    if call then push u next else u
  | .jcc c d => if condition s.rflags c then {t with rip := next+d} else t
  | .ret n => put {t with rip := data sp} 4 (sp+8+n)
  | .rip opcode r d wide =>
    let p := next+d
    let mask : Addr := if wide then ~~~(0 : Addr) else 0xffffffff
    let v := if wide then data p else (read s.mem p 4).zeroExtend 64
    let u := s.gpr r &&& mask
    match opcode with
    | 0x8b => put t r v
    | 0x8d => put t r (p &&& mask)
    | 0x89 => {t with mem := if wide then write s.mem p 8 u else write s.mem p 4 (u.setWidth 32)}
    | _ =>
      let a := if opcode == 0x39 then v else u
      let b := if opcode == 0x39 then u else v
      let sub := opcode != 3
      let x := (if sub then a-b else a+b) &&& mask
      let out := {t with rflags := flags s.rflags a b x (if wide then 64 else 32) sub false}
      if sub then out else put out r x
  | .tls r => put t r (data s.fs_base)
  | .save restore =>
    if restore then {t with xsave_state := read s.mem base 2688}
    else {t with mem := write s.mem base 2688 s.xsave_state}
  | .guardTest =>
    let v := (s.mem (base+236)).zeroExtend 64
    {t with rflags := flags s.rflags v 0 v 8 true false}
  | .guardSet b =>
    let p := (if b then base else s.gpr 14) + 236
    {t with mem := write s.mem p 1 (if b then 1 else 0)}
  | .allocate =>
    let v := sp - 2696
    put {t with rflags := flags s.rflags sp 2696 v 64 true false} 4 v
  | .alignSP =>
    let v := sp &&& ~~~(63 : Addr)
    put {t with rflags := flags s.rflags sp 0 v 64 false true} 4 v
  | .header => put t 7 (base + 512)
  | .clearAX => put {t with rflags := flags s.rflags 0 0 0 32 false true} 0 0
  | .stosq =>
    -- Only the forward, eight-zero-word form used by the dispatcher.
    if s.gpr 1 == 8 && s.gpr 0 == 0 && !s.rflags.getLsbD 10 then
      put (put {t with mem := write s.mem (s.gpr 7) 64 0} 1 0) 7 (s.gpr 7 + 64)
    else {s with fault := true}
  | .testMask => {t with rflags := flags s.rflags 0 0 (s.gpr 0 &&& 0xffffffff) 32 false true}
  | .testSite => {t with rflags := flags s.rflags 0 0 (s.gpr 13) 64 false true}
  | .clearDX => put {t with rflags := flags s.rflags 0 0 0 32 false true} 2 0
  | .destination => {t with mem := write s.mem (s.gpr 5-8) 8 (s.gpr 0)}
  | .original => put t 0 (data (s.gpr 11+40))
  | .reload => put t 11 (data sp)
  | .jump11 => {t with rip := s.gpr 11}
  | .movaps load r off =>
    let p := sp + off
    if p &&& 15 != 0 then {s with fault := true}
    else if load then putXmm t r (read s.mem p 16)
    else {t with mem := write s.mem p 16 (s.xmm r)}
  | .transfer => {t with rip := data (sp-128)}
  | .invalid => {s with fault := true}

def step (s : State) (b : Bytes) : State :=
  let (n,op) := decode b
  if s.halted || s.fault then s else execute s op (s.rip + BitVec.ofNat 64 n)

def steps (s : State) : Nat → State
  | 0 => s
  | n+1 => steps (step s fun i => s.mem (s.rip + BitVec.ofNat 64 i)) n

theorem call_link (s : State) (next d : Addr) (indirect : Bool) :
    let u := execute s (.jump true indirect d) next
    u.gpr 4 = s.gpr 4 - 8 ∧ read u.mem (u.gpr 4) 8 = next := by
  exact ⟨rfl,roundtrip _ _ _⟩

theorem short_jump (s : State) (b : Bytes) (ok : !s.halted && !s.fault)
    (h : decode b = (2,.jump false false ((b 1).signExtend 64))) :
    step s b = {s with rip := s.rip + 2 + (b 1).signExtend 64} := by
  simp at ok
  simp [step, h, ok, execute]

theorem jcc_equivalence (s : State) (src dst d e : Addr) (c : Nat)
    (t : src+d = dst+e) :
    execute s (.jcc c e) dst =
      if condition s.rflags c then execute s (.jcc c d) src
      else {execute s (.jcc c d) src with rip := dst} := by
  unfold execute
  split <;> simp_all

theorem rip_equivalence (s : State) (src dst d e : Addr) (opcode : Nat) (r : Reg)
    (wide : Bool) (t : src+d = dst+e) :
    execute s (.rip opcode r e wide) dst =
      {execute s (.rip opcode r d wide) src with rip := dst} := by
  simp only [execute, t]
  split <;> try rfl
  split <;> rfl

theorem stack_sub_decode (b : Bytes)
    (a : b 0 = 0x48) (c : b 1 = 0x83) (d : b 2 = 0xec) :
    decode b = (4, .arith true 4 ((b 3).signExtend 64)) := by
  unfold decode
  simp [a,c,d] <;>
    rfl

theorem vzeroupper_decode (b : Bytes)
    (a : b 0 = 0xc5) (c : b 1 = 0xf8) (d : b 2 = 0x77) :
    decode b = (3,.vzero false) := by
  unfold decode
  simp [a,c,d] <;>
    rfl

theorem indirect_call_link (s : State) (r : Reg) (next : Addr) :
    let t := execute s (.indirectReg true r) next
    t.rip = s.gpr r ∧ read t.mem (t.gpr 4) 8 = next := by
  exact ⟨rfl,roundtrip _ _ _⟩
end X86_64
