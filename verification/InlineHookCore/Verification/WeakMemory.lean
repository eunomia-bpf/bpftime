import InlineHookCore.Verification.Interleaving
import InlineHookCore.Verification.Retention
import InlineHookCore.Verification.ArmMemoryModel

namespace WeakMemory
abbrev ThreadId := Nat
abbrev Word := BitVec 64
abbrev Rel (E : Type) := E → E → Prop
variable {E : Type}

inductive Plus (r : Rel E) : Rel E
  | one {x y} : r x y → Plus r x y
  | trans {x y z} : Plus r x y → Plus r y z → Plus r x z

inductive Kind where
  | read | write | stlr | ldar | rmw | dmbIsh | dcCvau | dsbIsh | icIvau | isb | fetch

structure Graph (E : Type) where
  thread : E → ThreadId
  kind : E → Kind
  loc : E → Word
  val : E → Word
  po : Rel E
  rf : Rel E
  co : Rel E
  ife : Rel E
  icache : Rel E

variable (g : Graph E)
def load (x : E) := g.kind x = .read ∨ g.kind x = .ldar ∨ g.kind x = .rmw
def store (x : E) := g.kind x = .write ∨ g.kind x = .stlr ∨ g.kind x = .rmw
def sw (x y : E) := g.kind x = .stlr ∧ g.rf x y ∧ g.kind y = .ldar
def hb := Plus fun x y => g.po x y ∨ sw g x y
def fr (x y : E) := ∃ w, g.rf w x ∧ g.co w y
def eco := Plus fun x y => g.rf x y ∨ g.co x y ∨ fr g x y
def external (r : Rel E) (x y : E) := r x y ∧ g.thread x ≠ g.thread y
def barrier (x y : E) := g.po x y ∧
  (g.kind x = .ldar ∨ g.kind y = .stlr ∨ ∃ b, g.po x b ∧ g.kind b = .dmbIsh ∧ g.po b y)
def ob := Plus fun x y => barrier g x y ∨ external g g.rf x y ∨
  external g g.co x y ∨ external g (fr g) x y

-- Only the coherence, atomicity and order restrictions used below. No SC
-- total-order witness is required of arbitrary extra events in the graph.
structure Coherence : Prop where
  localOrder : ∀ {x y}, g.po x y → g.thread x = g.thread y
  poTrans : ∀ {x y z}, g.po x y → g.po y z → g.po x z
  reads : ∀ {r}, load g r → ∃ w, g.rf w r
  unique : ∀ {w v r}, g.rf w r → g.rf v r → w = v
  value : ∀ {w r}, g.rf w r → store g w ∧ load g r ∧ g.loc w = g.loc r ∧ g.val r = g.val w
  writes : ∀ {x y}, g.co x y → store g x ∧ store g y ∧ g.loc x = g.loc y
  strict : ∀ x, ¬g.co x x
  trans : ∀ {x y z}, g.co x y → g.co y z → g.co x z
  total : ∀ {x y}, store g x → store g y → g.loc x = g.loc y → x = y ∨ g.co x y ∨ g.co y x
  indivisible : ∀ {x y z}, g.kind y = .rmw → g.rf x y → g.co x z → ¬g.co z y

structure RC11 : Prop extends Coherence g where
  noThinAir : ∀ x, ¬Plus (fun a b => g.po a b ∨ g.rf a b) x x
  irreflexive : ∀ x, ¬hb g x x
  coherent : ∀ {x y}, hb g x y → ¬eco g y x

structure ArmOrder : Prop extends Coherence g where
  externalOrder : ∀ x, ¬ob g x x

theorem publication (ok : RC11 g) {init pub acq r : E}
    (prior : g.po init pub) (seen : sw g pub acq) (later : g.po acq r)
    (rd : load g r) (wr : store g init) (same : g.loc init = g.loc r)
    (immutable : ∀ w, ¬g.co init w) :
    hb g init r ∧ g.rf init r ∧ g.val r = g.val init := by
  have h : hb g init r := .trans (.one (.inl prior)) (.trans (.one (.inr seen)) (.one (.inl later)))
  obtain ⟨w,hw⟩ := ok.reads rd
  obtain ⟨ww,_,addr,v⟩ := ok.value hw
  rcases ok.total wr ww (same.trans addr.symm) with eq | newer | older
  · subst w; exact ⟨h,hw,v⟩
  · exact False.elim (immutable w newer)
  · exact False.elim (ok.coherent h (.one (.inr (.inr ⟨w,hw,older⟩))))

theorem arm_publication (ok : ArmOrder g) {init pub acq r : E}
    (prior : g.po init pub) (seen : sw g pub acq) (later : g.po acq r)
    (remote : g.thread pub ≠ g.thread acq) : ¬fr g r init := by
  intro stale
  have diff : g.thread r ≠ g.thread init := by
    rw [ok.localOrder prior,← ok.localOrder later]
    exact Ne.symm remote
  apply ok.externalOrder init
  exact .trans (.one (.inl ⟨prior,.inr (.inl seen.1)⟩))
    (.trans (.one (.inr (.inl ⟨seen.2.1,remote⟩)))
      (.trans (.one (.inl ⟨later,.inl seen.2.2⟩)) (.one (.inr (.inr (.inr ⟨stale,diff⟩))))))

-- Instantiated for enabled (publish, disable, enable) and leave (including null).
theorem switch_value (ok : RC11 g) (r : E) (acq : g.kind r = .ldar)
    (writers : ∀ w, store g w → g.loc w = g.loc r → g.kind w = .stlr) :
    ∃ w, sw g w r ∧ g.val r = g.val w ∧ (∀ v, g.rf v r → v = w) ∧
      ∀ v, hb g v r → ¬g.co w v := by
  obtain ⟨w,h⟩ := ok.reads (.inr (.inl acq))
  obtain ⟨wr,_,loc,v⟩ := ok.value h
  exact ⟨w,⟨writers w wr loc,h,acq⟩,v,fun _ hv => ok.unique hv h,
    fun _ before newer => ok.coherent before (.one (.inr (.inr ⟨w,h,newer⟩)))⟩

-- An ife edge supplies a complete atomic window, not one edge per byte.
-- icache orders completed maintenance before synchronized instruction reads.
structure FetchOrder : Prop where
  source : ∀ {r}, g.kind r = .fetch → ∃ w, g.ife w r
  window : ∀ {w r}, g.ife w r → store g w ∧ g.loc w = g.loc r ∧ g.val r = g.val w
  fresh : ∀ {w v r}, g.ife w r → g.co w v → ¬g.icache v r
  forward : ∀ {x y z}, g.icache x y → g.ife y z → g.icache x z
  pipeline : ∀ {x y z}, g.icache x y → g.po y z → g.icache x z
  maintain : ∀ {w d b i c s}, g.po w d → g.kind d = .dcCvau → g.loc d = g.loc w →
    g.po d b → g.kind b = .dsbIsh → g.po b i → g.kind i = .icIvau → g.loc i = g.loc w →
    g.po i c → g.kind c = .dsbIsh → g.po c s → g.kind s = .isb → g.icache w s

def Window (old new r : E) :=
  g.kind r = .fetch ∧ g.co old new ∧
  ∀ w, store g w → g.loc w = g.loc r → w = old ∨ w = new

theorem live (ok : FetchOrder g) {old new r : E} (win : Window g old new r) :
    (g.ife old r ∧ g.val r = g.val old ∧ ¬g.icache new r) ∨
    (g.ife new r ∧ g.val r = g.val new) := by
  obtain ⟨w,h⟩ := ok.source win.1
  obtain ⟨wr,loc,v⟩ := ok.window h
  rcases win.2.2 w wr loc with rfl | rfl
  · exact .inl ⟨h,v,ok.fresh h win.2.1⟩
  · exact .inr ⟨h,v⟩

theorem live_target (ok : FetchOrder g) {old branch r stale code f : E}
    (target : Window g old branch r) (body : Window g stale code f)
    (prepared : g.icache code branch) (follow : g.po r f) :
    g.val r = g.val old ∨ (g.val r = g.val branch ∧ g.val f = g.val code) := by
  rcases live g ok target with h | ⟨seen,val⟩
  · exact .inl h.2.1
  rcases live g ok body with h | h
  · exact False.elim (h.2.2 (ok.pipeline (ok.forward prepared seen) follow))
  · exact .inr ⟨val,h.2⟩

open Retention
theorem drain (i : Index) (ops : List Control) (t : Table) (fs : Frames) (link : Nat)
    (pin : 0 < (t i).active) :
    let u := ops.foldl control t
    resume u ((i,link)::fs) = some (link,(t i).owner,(u i).leave,fs,
      update u i {u i with active := (t i).active - 1}) := by
  obtain ⟨owner,count⟩ := return_sites_pinned i ops t pin
  simp only [resume,pop,Option.map,owner,count]

theorem overflow_safe (t : Table) (i : Index) (fs : Frames) (link stub : Nat)
    (full : 64 ≤ fs.length) : enter t i fs link stub = (link,fs,t) := by
  unfold enter
  rw [overflow _ _ full]
  cases (t i).leave <;> rfl

open Interleaving
theorem nested {t u : Thread} (trace : AsyncSignal t u) (i j : Nat) (a : i < j) (b : j < 64) :
    protects t u ∧ 16 + 9*i + 9 ≤ 16 + 9*j ∧ 16 + 9*j + 9 ≤ 592 := by
  exact ⟨signal_safe trace,by omega,by omega⟩


-- The maintenance addresses designate the same line. A second instance is
-- needed for each additional line of the emitted trampoline.
theorem maintained_target (ok : FetchOrder g) {old branch r stale code f d b i c s : E}
    (target : Window g old branch r) (body : Window g stale code f)
    (clean : g.po code d) (dc : g.kind d = .dcCvau) (dcLine : g.loc d = g.loc code)
    (first : g.po d b) (dsb : g.kind b = .dsbIsh)
    (invalidate : g.po b i) (ic : g.kind i = .icIvau) (icLine : g.loc i = g.loc code)
    (second : g.po i c) (dsb' : g.kind c = .dsbIsh)
    (sync : g.po c s) (isb : g.kind s = .isb) (publish : g.po s branch)
    (follow : g.po r f) :
    g.val r = g.val old ∨ (g.val r = g.val branch ∧ g.val f = g.val code) := by
  have ready := ok.maintain clean dc dcLine first dsb invalidate ic icLine second dsb' sync isb
  exact live_target g ok target body (ok.pipeline ready publish) follow

-- In a coherent RMW chain no third modification can separate a read
-- from the update that consumes it. Count arithmetic assumes no wrap.
theorem adjacent (ok : Coherence g) {a b c : E} (rmw : g.kind b = .rmw)
    (source : g.rf a b) (later : g.co a c) : c = b ∨ g.co b c := by
  have loc := (ok.value source).2.2.1
  have modif := ok.writes later
  rcases ok.total modif.2.1 (.inr (.inr rmw)) (modif.2.2.symm.trans loc) with h | h | h
  · exact .inl h
  · exact False.elim (ok.indivisible rmw source later h)
  · exact .inr h

def callback (v : Word) : Callback := if v = 0 then none else some v.toNat

theorem observed_return (ok : RC11 g) (r : E) (acq : g.kind r = .ldar)
    (writers : ∀ w, store g w → g.loc w = g.loc r → g.kind w = .stlr)
    (i : Index) (ops : List Control) (t : Table) (fs : Frames) (link : Nat)
    (pin : 0 < (t i).active) :
    ∃ w, sw g w r ∧
      let u := setLeave (ops.foldl control t) i (callback (g.val r))
      resume u ((i,link)::fs) = some (link,(t i).owner,callback (g.val w),fs,
        update u i {u i with active := (t i).active - 1}) ∧
      (g.val w = 0 → (u i).leave = none) := by
  obtain ⟨w,seen,v,_⟩ := switch_value g ok r acq writers
  obtain ⟨owner,count⟩ := return_sites_pinned i ops t pin
  refine ⟨w,seen,?_⟩
  simp [resume,pop,setLeave,update,owner,count,v,callback]
end WeakMemory
