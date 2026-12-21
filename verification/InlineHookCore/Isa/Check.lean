import InlineHookCore.Isa.X86_64
import InlineHookCore.Isa.AArch64

open Isa

-- Flat, statically linked test images. Report only defined, observed fields.
def observe (arch : String) (image : Array Byte) (fuel : Nat) : List Nat :=
  let mem := fun (a : Addr) => image[(a-0x400000).toNat]?.getD 0
  if arch == "x86_64" then
    let s := X86_64.steps {rip := 0x400000, mem, gpr := fun r => if r == 4 then 65536 else 0} fuel
    [s.rip.toNat, (s.gpr 0).toNat, (s.gpr 1).toNat, (s.gpr 11).toNat,
      (s.rflags &&& 0xcd5).toNat, (s.gpr 4).toNat, s.fault.toNat]
  else
    let s := AArch64.steps {pc := 0x400000, sp := 65536, mem} fuel
    [s.pc.toNat, (s.x 0).toNat, (s.x 1).toNat, (s.x 2).toNat, (s.x 3).toNat,
     (s.x 30).toNat, (s.q 0).toNat, s.nzcv.toNat, s.sp.toNat, s.fault.toNat]

def main (args : List String) : IO Unit := do
  let [arch, path, count] := args | throw (IO.userError "expected architecture, image, steps")
  let image ← IO.FS.readBinFile path
  IO.println (observe arch (image.data.map UInt8.toBitVec) count.toNat!)
