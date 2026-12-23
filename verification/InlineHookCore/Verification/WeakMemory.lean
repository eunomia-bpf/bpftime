import InlineHookCore.Isa.PublicIsaRefinement
import InlineHookCore.Verification.Loaded
import InlineHookCore.Verification.Pages
import InlineHookCore.Verification.Interleaving
import InlineHookCore.Verification.Retention
import InlineHookCore.Verification.ArmMemoryModel

namespace WeakMemory
abbrev ThreadId := Nat
-- Logical cells of one retained slot. TLS cells are indexed by thread.
inductive Cell where
  | metadata | site | enabled | leave | active | text | code
  | guard (tid : Nat) | depth (tid : Nat)
  deriving DecidableEq
abbrev Rel (E : Type) := E → E → Prop
variable {E : Type}

inductive Plus (r : Rel E) : Rel E
  | one {x y} : r x y → Plus r x y
  | trans {x y z} : Plus r x y → Plus r y z → Plus r x z

inductive Kind where
  | read | write | stlr | ldar | rmw | dmbIsh | dcCvau | dsbIsh | icIvau | isb | fetch
  | mfence | cpuid | invalidate | idle | invoke | signal | fork
  deriving DecidableEq

structure Graph (E : Type) where
  thread : E → ThreadId
  kind : E → Kind
  loc : E → Cell
  val : E → Nat
  input : E → Nat
  po : Rel E
  rf : Rel E
  co : Rel E
  ife : Rel E
  icache : Rel E

variable (g : Graph E)
def load (x : E) := g.kind x = .read ∨ g.kind x = .ldar ∨ g.kind x = .rmw
def store (x : E) := g.kind x = .write ∨ g.kind x = .stlr ∨ g.kind x = .rmw
-- Every RMW in the log releases, including the final active decrement.
-- Only explicit acquire loads are needed as synchronization sinks.
def Releases (k : Kind) := k = .stlr ∨ k = .rmw
def sw (x y : E) := Releases (g.kind x) ∧ g.rf x y ∧ g.kind y = .ldar
def hb := Plus fun x y => g.po x y ∨ sw g x y
def fr (x y : E) := ∃ w, g.rf w x ∧ g.co w y
def eco := Plus fun x y => g.rf x y ∨ g.co x y ∨ fr g x y
def external (r : Rel E) (x y : E) := r x y ∧ g.thread x ≠ g.thread y
def barrier (x y : E) := g.po x y ∧
  (g.kind x = .ldar ∨ Releases (g.kind y) ∨ ∃ b, g.po x b ∧ g.kind b = .dmbIsh ∧ g.po b y)
def ob := Plus fun x y => barrier g x y ∨ external g g.rf x y ∨
  external g g.co x y ∨ external g (fr g) x y

-- Only the coherence, atomicity and order restrictions used below. No SC
-- total-order witness is required of arbitrary extra events in the graph.
structure Coherence : Prop where
  localOrder : ∀ {x y}, g.po x y → g.thread x = g.thread y
  poTrans : ∀ {x y z}, g.po x y → g.po y z → g.po x z
  reads : ∀ {r}, load g r → ∃ w, g.rf w r
  unique : ∀ {w v r}, g.rf w r → g.rf v r → w = v
  value : ∀ {w r}, g.rf w r → store g w ∧ load g r ∧ g.loc w = g.loc r ∧ g.input r = g.val w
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
    hb g init r ∧ g.rf init r ∧ g.input r = g.val init := by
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
    (writers : ∀ w, store g w → g.loc w = g.loc r → Releases (g.kind w)) :
    ∃ w, sw g w r ∧ g.input r = g.val w ∧ (∀ v, g.rf v r → v = w) ∧
      ∀ v, hb g v r → ¬g.co w v := by
  obtain ⟨w,h⟩ := ok.reads (.inr (.inl acq))
  obtain ⟨wr,_,loc,v⟩ := ok.value h
  exact ⟨w,⟨writers w wr loc,h,acq⟩,v,fun _ hv => ok.unique hv h,
    fun _ before newer => ok.coherent before (.one (.inr (.inr ⟨w,h,newer⟩)))⟩

-- Time zero contains one initialization per cell. Each subsequent tick
-- selects a single event. Idle coordinates do not participate in po.
structure Event where
  tid : ThreadId
  kind : Kind
  loc : Cell
  data : Nat := 0

abbrev Node := Nat × Cell
abbrev Log := List Event

-- Each loop starts at the line containing the first byte. Its measure
-- decreases even if the final increment crosses the exclusive end.
def walk (p stop stride : Nat) (pos : 0 < stride) : List Nat :=
  if p < stop then p :: walk (p + stride) stop stride pos else []
termination_by stop - p

theorem covers (p stop stride : Nat) (pos : 0 < stride) (x : Nat)
    (lo : p ≤ x) (hi : x < stop) (aligned : p % stride = 0) :
    ∃ q ∈ walk p stop stride pos, q % stride = 0 ∧ q ≤ x ∧ x < q + stride := by
  rw [walk,ite_eq_left (by omega : p < stop)]
  by_cases here : x < p + stride
  · exact ⟨p,List.mem_cons_self,aligned,lo,here⟩
  obtain ⟨q,hq,h⟩ := covers (p+stride) stop stride pos x (by omega) hi
    (by rw [Nat.add_mod_right,aligned])
  exact ⟨q,List.mem_cons_of_mem _ hq,h⟩
termination_by stop - p

def lines (a b d : Nat) (pos : 0 < d) := walk (a / d * d) b d pos

theorem lines_cover (a b d : Nat) (pos : 0 < d) (x : Nat) (lo : a ≤ x) (hi : x < b) :
    ∃ q ∈ lines a b d pos, q % d = 0 ∧ q ≤ x ∧ x < q + d :=
  covers _ _ _ pos x ((Nat.div_mul_le_self a d).trans lo) hi (Nat.mul_mod_left _ _)

open inline_hook_core Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM

inductive Platform where
  | linuxArm (ctr d i : Usize) (stride : abi.cache_lines ctr = ok (d,i))
      (dp : 0 < d.val) (ip : 0 < i.val)
  | linuxIntel
  | darwin

def flush (t : Nat) (c : Cell) (a b : Nat) : Platform → Log
  | .linuxIntel => [⟨t,.mfence,c,0⟩,⟨t,.cpuid,c,0⟩]
  | .darwin => [⟨t,.invalidate,c,b-a⟩]
  | .linuxArm _ d i _ dp ip =>
    (lines a b d.val dp).map (fun q => ⟨t,.dcCvau,c,q⟩) ++ [⟨t,.dsbIsh,c,0⟩] ++
    (lines a b i.val ip).map (fun q => ⟨t,.icIvau,c,q⟩) ++ [⟨t,.dsbIsh,c,0⟩,⟨t,.isb,c,0⟩]

def Maintained (t : Nat) (c : Cell) (a b : Nat) (l : Log) : Platform → Prop
  | .linuxIntel => l = [⟨t,.mfence,c,0⟩,⟨t,.cpuid,c,0⟩]
  | .darwin => l = [⟨t,.invalidate,c,b-a⟩]
  | .linuxArm _ d i _ _ _ =>
    ∃ dc ic : List Nat,
      l = dc.map (fun q => Event.mk t .dcCvau c q) ++ [⟨t,.dsbIsh,c,0⟩] ++
        ic.map (fun q => Event.mk t .icIvau c q) ++ [⟨t,.dsbIsh,c,0⟩,⟨t,.isb,c,0⟩] ∧
      ∀ x, a ≤ x → x < b →
        (∃ q ∈ dc, q % d.val = 0 ∧ q ≤ x ∧ x < q+d.val) ∧
        (∃ q ∈ ic, q % i.val = 0 ∧ q ≤ x ∧ x < q+i.val)

theorem flush_all (t : Nat) (c : Cell) (a b : Nat) (p : Platform) :
    Maintained t c a b (flush t c a b p) p := by
  cases p with
  | linuxIntel | darwin => rfl
  | linuxArm _ d i _ dp ip =>
    exact ⟨_,_,rfl,fun x lo hi => ⟨lines_cover a b _ dp x lo hi,lines_cover a b _ ip x lo hi⟩⟩

-- An ife edge supplies a complete atomic window, not one edge per byte.
-- icache orders completed maintenance before synchronized instruction reads.
structure FetchOrder : Prop where
  coverage : ∀ t c a b p, Maintained t c a b (flush t c a b p) p
  source : ∀ {r}, g.kind r = .fetch → ∃ w, g.ife w r
  window : ∀ {w r}, g.ife w r → store g w ∧ g.loc w = g.loc r ∧ g.input r = g.val w
  fresh : ∀ {w v r}, g.ife w r → g.co w v → ¬g.icache v r
  forward : ∀ {x y z}, g.icache x y → g.ife y z → g.icache x z
  pipeline : ∀ {x y z}, g.icache x y → g.po y z → g.icache x z
  serialize : ∀ {w f c}, g.po w f → g.kind f = .mfence → g.po f c →
    g.kind c = .cpuid → g.icache w c
  darwin : ∀ {w c}, g.po w c → g.kind c = .invalidate → g.icache w c
  maintain : ∀ {w d b i c s}, g.po w d → g.kind d = .dcCvau → g.loc d = g.loc w →
    g.po d b → g.kind b = .dsbIsh → g.po b i → g.kind i = .icIvau → g.loc i = g.loc w →
    g.po i c → g.kind c = .dsbIsh → g.po c s → g.kind s = .isb → g.icache w s

def Window (old new r : E) :=
  g.kind r = .fetch ∧ g.co old new ∧
  ∀ w, store g w → g.loc w = g.loc r → w = old ∨ w = new

theorem live (ok : FetchOrder g) {old new r : E} (win : Window g old new r) :
    (g.ife old r ∧ g.input r = g.val old ∧ ¬g.icache new r) ∨
    (g.ife new r ∧ g.input r = g.val new) := by
  obtain ⟨w,h⟩ := ok.source win.1
  obtain ⟨wr,loc,v⟩ := ok.window h
  rcases win.2.2 w wr loc with rfl | rfl
  · exact .inl ⟨h,v,ok.fresh h win.2.1⟩
  · exact .inr ⟨h,v⟩

theorem live_target (ok : FetchOrder g) {old branch r stale code f : E}
    (target : Window g old branch r) (body : Window g stale code f)
    (prepared : g.icache code branch) (follow : g.po r f) :
    g.input r = g.val old ∨ (g.input r = g.val branch ∧ g.input f = g.val code) := by
  rcases live g ok target with h | ⟨seen,val⟩
  · exact .inl h.2.1
  rcases live g ok body with h | h
  · exact False.elim (h.2.2 (ok.pipeline (ok.forward prepared seen) follow))
  · exact .inr ⟨val,h.2⟩

open Interleaving
theorem nested {t u : Thread} (trace : AsyncSignal t u) (i j : Nat) (a : i < j) (b : j < 22) :
    protects t u ∧ 16 + 9*i + 9 ≤ 16 + 9*j ∧ 16 + 9*j + 9 ≤ 223 := by
  exact ⟨signal_safe trace,by omega,by omega⟩


theorem maintained_target (ok : FetchOrder g) {old branch r stale code f d b i c s : E}
    (target : Window g old branch r) (body : Window g stale code f)
    (clean : g.po code d) (dc : g.kind d = .dcCvau) (dcLine : g.loc d = g.loc code)
    (first : g.po d b) (dsb : g.kind b = .dsbIsh)
    (invalidate : g.po b i) (ic : g.kind i = .icIvau) (icLine : g.loc i = g.loc code)
    (second : g.po i c) (dsb' : g.kind c = .dsbIsh)
    (sync : g.po c s) (isb : g.kind s = .isb) (publish : g.po s branch)
    (follow : g.po r f) :
    g.input r = g.val old ∨ (g.input r = g.val branch ∧ g.input f = g.val code) := by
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

def event (l : Log) : Node → Event
  | (0,c) => ⟨0,.stlr,c,0⟩
  | (n+1,c) =>
    let e := l[n]?.getD ⟨0,.idle,c,0⟩
    if e.loc = c then e else ⟨0,.idle,c,0⟩

def Writes (k : Kind) := k = .write ∨ k = .stlr ∨ k = .rmw
instance (k : Kind) : Decidable (Writes k) := by unfold Writes; infer_instance
def Reads (k : Kind) := k = .read ∨ k = .ldar ∨ k = .rmw

-- The linearization of each successful CAS has a distinct input and output.
def latest (l : Log) (c : Cell) : Nat → Nat
  | 0 => 0
  | n+1 => if Writes (event l (n+1,c)).kind then n+1 else latest l c n

def src (l : Log) (r : Node) : Node := (latest l r.2 (r.1-1),r.2)
def current (l : Log) (c : Cell) := (event l (latest l c l.length,c)).data

theorem maximal (l : Log) (c : Cell) (n : Nat) :
    latest l c n ≤ n ∧ Writes (event l (latest l c n,c)).kind ∧
    ∀ i, i ≤ n → Writes (event l (i,c)).kind → i ≤ latest l c n := by
  induction n with
  | zero => exact ⟨le_rfl,.inr (.inl rfl),fun _ h _ => h⟩
  | succ n ih =>
    rw [latest]
    split
    · rename_i h
      exact ⟨le_rfl,h,fun _ h _ => h⟩
    · rename_i h
      refine ⟨Nat.le_succ_of_le ih.1,ih.2.1,?_⟩
      intro i bound wr
      by_cases eq : i = n+1
      · subst i
        exact False.elim (h wr)
      exact ih.2.2 i (by omega) wr

def Before (l : Log) (x y : Node) :=
  x.1 < y.1 ∧ (event l x).tid = (event l y).tid ∧
  (event l x).kind ≠ .idle ∧ (event l y).kind ≠ .idle

def graph (l : Log) : Graph Node where
  thread x := (event l x).tid
  kind x := (event l x).kind
  loc := Prod.snd
  val x := (event l x).data
  input x := (event l (src l x)).data
  po := Before l
  rf w r := Reads (event l r).kind ∧ w = src l r
  co w v := Writes (event l w).kind ∧ Writes (event l v).kind ∧ w.2 = v.2 ∧ w.1 < v.1
  ife w r := (event l r).kind = .fetch ∧ w = src l r
  icache x y := x.1 < y.1 ∧ ∃ s : Node, x.1 < s.1 ∧ s.1 ≤ y.1 ∧
    ((event l s).kind = .isb ∨ (event l s).kind = .cpuid ∨ (event l s).kind = .invalidate)

variable {l : Log} {x y z : Node}

theorem read_lt (h : (graph l).rf x y ∨ (graph l).ife x y) : x.1 < y.1 := by
  have pos : 0 < y.1 := by
    rcases y with ⟨_|n,c⟩
    · simp [graph,Reads,event] at h
    · exact Nat.zero_lt_succ _
  have e : x = src l y := h.elim (·.2) (·.2)
  rw [e]
  exact lt_of_le_of_lt (maximal l _ _).1 (by omega)

theorem next_write (h : x = src l y) (later : (graph l).co x z) : y.1 ≤ z.1 := by
  subst x
  obtain ⟨_,w,same,lt⟩ := later
  change y.2 = z.2 at same
  change latest l y.2 (y.1-1) < z.1 at lt
  by_contra! bad
  apply Nat.not_le_of_gt lt
  apply (maximal l _ _).2.2 _ (by omega)
  rw [same]
  exact w

theorem coherent_graph (l : Log) : Coherence (graph l) where
  localOrder h := h.2.1
  poTrans a b := ⟨a.1.trans b.1,a.2.1.trans b.2.1,a.2.2.1,b.2.2.2⟩
  reads h := ⟨_,h,rfl⟩
  unique a b := a.2.trans b.2.symm
  value := by
    rintro w r ⟨h,rfl⟩
    exact ⟨(maximal l _ _).2.1,h,rfl,rfl⟩
  writes h := ⟨h.1,h.2.1,h.2.2.1⟩
  strict _ h := (Nat.lt_irrefl _) h.2.2.2
  trans a b := ⟨a.1,b.2.1,a.2.2.1.trans b.2.2.1,a.2.2.2.trans b.2.2.2⟩
  total := by
    intro x y a b e
    rcases lt_trichotomy x.1 y.1 with h|h|h
    · exact .inr (.inl ⟨a,b,e,h⟩)
    · exact .inl (Prod.ext h e)
    · exact .inr (.inr ⟨b,a,e.symm,h⟩)
  indivisible _ a b c := Nat.not_lt_of_ge (next_write a.2 b) c.2.2.2

theorem chain {r : Rel Node} {p : Nat → Nat → Prop}
    (trans : ∀ {a b c}, p a b → p b c → p a c)
    (edge : ∀ {a b}, r a b → p a.1 b.1) (h : Plus r x y) : p x.1 y.1 := by
  induction h with
  | one h => exact edge h
  | trans _ _ a b => exact trans a b

theorem rc_graph (l : Log) : RC11 (graph l) where
  toCoherence := coherent_graph l
  noThinAir x h := Nat.lt_irrefl x.1 (chain Nat.lt_trans
    (fun a => a.elim (·.1) (fun r => read_lt (.inl r))) h)
  irreflexive x h := Nat.lt_irrefl x.1 (chain Nat.lt_trans
    (fun a => a.elim (·.1) (fun r => read_lt (.inl r.2.1))) h)
  coherent := by
    intro x y h e
    have lt : x.1 < y.1 := chain Nat.lt_trans (fun a => a.elim (·.1) (fun r => read_lt (.inl r.2.1))) h
    apply Nat.not_le_of_gt lt
    refine chain Nat.le_trans ?_ e
    rintro _ _ (a|b|⟨w,r,c⟩)
    · exact (read_lt (.inl a)).le
    · exact b.2.2.2.le
    · exact next_write r.2 c

theorem arm_graph (l : Log) : ArmOrder (graph l) where
  toCoherence := coherent_graph l
  externalOrder := by
    intro x h
    apply Nat.lt_irrefl x.1
    refine chain Nat.lt_trans ?_ h
    rintro a b (p|r|c|⟨⟨w,r,c⟩,remote⟩)
    · exact p.1.1
    · exact read_lt (.inl r.1)
    · exact c.1.2.2.2
    · apply lt_of_le_of_ne (next_write r.2 c)
      intro e
      have same : a.2 = b.2 := (coherent_graph l).value r |>.2.2.1.symm.trans c.2.2.1
      exact remote (congrArg (graph l).thread (Prod.ext e same))

theorem propagate (h : (graph l).icache x y) (lt : y.1 < z.1) : (graph l).icache x z := by
  obtain ⟨a,s,b,c,d⟩ := h
  exact ⟨a.trans lt,s,b,c.trans lt.le,d⟩

theorem fetch_graph (l : Log) : FetchOrder (graph l) where
  coverage := flush_all
  source h := ⟨_,h,rfl⟩
  window := by
    rintro w r ⟨_,rfl⟩
    exact ⟨(maximal l _ _).2.1,rfl,rfl⟩
  fresh a b h := Nat.not_lt_of_ge (next_write a.2 b) h.1
  forward a b := propagate a (read_lt (.inr b))
  pipeline a b := propagate a b.1
  serialize a _ b k := ⟨a.1.trans b.1,_,a.1.trans b.1,le_rfl,.inr (.inl k)⟩
  darwin a k := ⟨a.1,_,a.1,le_rfl,.inr (.inr k)⟩
  maintain a _ _ b _ c _ _ d _ e k :=
    let lt := a.1.trans (b.1.trans (c.1.trans (d.1.trans e.1)))
    ⟨lt,_,lt,le_rfl,.inl k⟩

theorem event_prefix (l t : Log) (c : Cell) (i : Nat) (bound : i ≤ l.length) :
    event (l ++ t) (i,c) = event l (i,c) := by
  cases i with
  | zero => rfl
  | succ n => simp [event,List.getElem?_append_left (show n < l.length by omega)]

theorem latest_prefix (l t : Log) (c : Cell) (i : Nat) (bound : i ≤ l.length) :
    latest (l ++ t) c i = latest l c i := by
  induction i with
  | zero => rfl
  | succ n ih => rw [latest,latest,event_prefix _ _ _ _ bound,ih (by omega)]

theorem observed (l t : Log) (e : Event) :
    (graph (l ++ e :: t)).input (l.length+1,e.loc) = current l e.loc := by
  change (event _ (latest _ e.loc l.length,e.loc)).data = _
  rw [latest_prefix _ _ _ _ le_rfl,event_prefix _ _ _ _ (maximal l e.loc _).1]
  rfl

theorem commit (l : Log) (e : Event) (c : Cell) :
    current (l ++ [e]) c = if e.loc = c ∧ Writes e.kind then e.data else current l c := by
  unfold current
  simp only [List.length_append,List.length_cons,List.length_nil,Nat.zero_add]
  rw [latest,latest_prefix _ _ _ _ le_rfl]
  have now : event (l ++ [e]) (l.length+1,c) =
      if e.loc = c then e else ⟨0,.idle,c,0⟩ := by simp [event]
  rw [now]
  split_ifs <;> simp_all [Writes,event_prefix _ _ _ _ (maximal l c _).1]

-- The log is the operational atomic store. Replaying a suffix agrees with
-- reading the last modification in the constructed graph.
def replay (c : Cell) (v : Nat) (l : Log) : Nat :=
  l.foldl (fun n e => if e.loc = c ∧ Writes e.kind then e.data else n) v

theorem append_current (l t : Log) (c : Cell) :
    current (l ++ t) c = replay c (current l c) t := by
  induction t generalizing l with
  | nil => simp [replay]
  | cons e t ih =>
    rw [show l ++ e :: t = (l ++ [e]) ++ t by simp,ih,commit]
    rfl

theorem flush_preserves (t a b : Nat) (p : Platform) (c k : Cell) (v : Nat) :
    replay c v (flush t k a b p) = v := by
  have clean (qs : List Nat) (j : Kind) (h : ¬Writes j) (n : Nat) :
      replay c n (qs.map (fun q => ⟨t,j,k,q⟩)) = n := by
    induction qs with
    | nil => rfl
    | cons q qs ih => simpa [replay,h] using ih
  cases p with
  | linuxArm _ _ _ _ _ _ =>
    simp only [flush,replay,List.foldl_append,List.foldl_cons,List.foldl_nil]
    simp only [replay] at clean
    rw [clean _ .dcCvau (by simp [Writes]),clean _ .icIvau (by simp [Writes])]
    simp [Writes]
  | _ => simp [flush,replay,Writes]

open Isa

structure PatchWindow where
  start : Addr
  len : Nat
  bytes : BitVec (len*8)
  saved : BitVec (len*8)
  fits : start.toNat + len ≤ 2^64

structure Hook where
  ptr : Usize
  id : Usize
  idx : Usize
  target : Usize
  got : Usize
  flags : U64
  arm : Bool
  plan : lifecycle.Plan
  quiescentLive : Bool := false
  singleThread : Bool := false
  signalsMasked : Bool := false
  allParked : Bool := false
  savedPCs : List (ThreadId × Usize) := []
  window : PatchWindow
  code : Usize
  page : Nat
  platform : Platform

structure SystemAssumptions where
  -- External observations at the ABI boundary, indexed by thread or generation.
  liveThread : Nat → ThreadId → Prop
  parkedPC : Nat → ThreadId → Option Usize
  execLo : Usize
  execHi : Usize
  synchronized : ThreadId → Nat → Prop
  cpuFetch : ThreadId → Nat → Memory → Memory
  cpu : ∀ t id m, synchronized t id → cpuFetch t id m = m
  query : Nat → Isize × Usize
  shadow : Nat → Prop
  kernel : ∀ id, shadow id → (query id).1 = 0#isize ∧ (query id).2 &&& 1#usize ≠ 0#usize
  callback : ThreadId → Nat → Memory → Memory
  permitted : ThreadId → Nat → Prop
  abi : ∀ t cb m, permitted t cb → callback t cb m = m
  quiet : Nat → Prop
  outsideCount : Nat → Nat
  -- Caller obligations for Linux quiescent live publication:
  -- no foreign task (e.g. CLONE_VM without CLONE_THREAD) executes in the
  -- address space during publication, and no already-suspended signal or
  -- userspace fiber/coroutine context holds a saved PC inside the patch window.
  noForeignExecutor : Hook → Prop
  noSuspendedPatchPC : Hook → Prop
  caller : ∀ id, quiet id → outsideCount id = 0

-- The writer is logical thread 0, as in publish and change. The OS reports
-- live threads independently of the handler records for this generation.
def CompleteSnapshot (sys : SystemAssumptions) (h : Hook) : Prop :=
  (h.savedPCs.map Prod.fst).Nodup ∧
  (h.singleThread = true → h.savedPCs = []) ∧
  (h.allParked = true → h.savedPCs ≠ []) ∧
  (∀ t, t ∈ h.savedPCs.map Prod.fst ↔ sys.liveThread h.id.val t ∧ t ≠ 0) ∧
  ∀ t pc, (t,pc) ∈ h.savedPCs → sys.parkedPC h.id.val t = some pc

def QuietWindow (sys : SystemAssumptions) (h : Hook) :=
  h.quiescentLive = true →
    lifecycle.live_quiescent h.plan.live (h.singleThread || h.allParked) h.signalsMasked = ok true ∧
    CompleteSnapshot sys h ∧
    ∀ t pc, (t,pc) ∈ h.savedPCs → ∃ lo hi : Usize,
      lo.val = h.window.start.toNat ∧ hi.val = h.window.start.toNat + h.window.len ∧
      lifecycle.pc_disjoint pc lo hi = ok true

-- The adapter projects the emitted patch or the exchanged pointer into
-- the pre-existing host address space.
inductive Built (sys : SystemAssumptions) (h : Hook) : Prop
  | intel (input pad body out p) (arch : h.arm = false) (text : h.got = 0#usize)
      (emit : patch.intel input pad h.target (h.plan.live && !h.quiescentLive) h.code body =
        ok (.Ok p,out)) (atPC : h.window.start.toNat = p.at.val) (len : h.window.len = p.len.val)
      (quiet : QuietWindow sys h)
      (padding : pad.length = if h.plan.hotpatch then 5 else 0)
  | arm (words body out p) (arch : h.arm = true) (text : h.got = 0#usize)
      (emit : patch.arm64 words h.target (h.plan.live && !h.quiescentLive) h.code body =
        ok (.Ok p,out)) (atPC : h.window.start.toNat = p.at.val) (len : h.window.len = p.len.val)
      (quiet : QuietWindow sys h)
  | slot (slot : h.got ≠ 0#usize) (atPC : h.window.start.toNat = h.got.val)
      (len : h.window.len = 8)

-- A published window must pass the same non-executable preflight as
-- reclamation, even when a live install temporarily retains execute access.
def WindowGate (sys : SystemAssumptions) (h : Hook) :=
  ∃ x n page : Usize, x.val = h.window.start.toNat ∧ n.val = h.window.len ∧
    page.val = h.page ∧ abi.page_disjoint x n sys.execLo sys.execHi page = ok true

def Allowed (sys : SystemAssumptions) (h : Hook) (cb : Nat) :=
  cb = 0 ∨ abi.check_leave (sys.query h.id.val).1 (sys.query h.id.val).2 = ok (.Ok ())

-- Only the reserved lane of this snapshot is read at return.
structure Saved (pc : Usize) where
  n : Usize
  d : Usize
  before : return_stack.Frames
  after : return_stack.Frames
  site : U16
  sp : Usize
  carrier : Usize
  bias : Usize
  push : return_stack.reserve_step n = ok (.Some d)
  saved : before.save n site sp pc carrier bias = ok (true,after)

structure Ticket where
  tid : ThreadId
  ptr : Usize
  link : Usize
  slot : Option (Saved link)

structure World where
  log : Log
  reg : registry.Registry
  live : Option Hook
  pins : List Ticket
  mem : Memory

def World.emit (s : World) (es : Log) := {s with log := s.log ++ es}

def change (h : Hook) (restore : Bool) : Log :=
  let w := h.window
  let bytes := if restore then w.saved else w.bytes
  [⟨0,.write,.text,bytes.toNat⟩] ++
    if h.got = 0#usize then flush 0 .text w.start.toNat (w.start.toNat+w.len) h.platform else []

def publish (h : Hook) (cb : Nat) (restored : Bool) : Log :=
  [⟨0,.write,.metadata,h.target.val⟩,⟨0,.stlr,.leave,cb⟩,⟨0,.stlr,.active,0⟩,
   ⟨0,.write,.code,h.code.val⟩] ++ flush 0 .code h.code.val (h.code.val+h.page) h.platform ++
  [⟨0,.stlr,.site,h.ptr.val⟩] ++
  (if h.got = 0#usize then [] else [⟨0,.stlr,.enabled,1⟩]) ++ change h false ++
  [⟨0,.stlr,.enabled,if restored then 1 else 2⟩]

inductive Action where
  | install (h : Hook) (cb : Nat) (restored : Bool)
  | rejected (written restored : Bool)
  | toggle (h : Hook) (cb : Nat)
  | disable | enable
  | enter (t : Nat) (state guard : Usize)
  | callback (t cb : Nat)
  | reserve (pc : Usize) (q : Saved pc)
  | overflow (n : Usize)
  | leave (p : Ticket) (q : Saved p.link)
  | finish
  | reclaim (h : Hook) (count : Usize)
  | signal (a b : Interleaving.Thread)
  | fork (a : Interleaving.Thread)
  | intel (s u : X86_64.State) (n : Nat)
  | arm (s u : AArch64.State) (n : Nat)
  | lookup {N : Usize} (m : elf.Image N) (dynamic sought : Slice U8)

-- One retained slot, arbitrarily many callers. Control operations serialize.
-- The list of tickets records each increment until its matching decrement.
inductive Step (sys : SystemAssumptions) (s : World) : Action → World → Prop
  | attach (h : Hook) (cb : Nat) (restored : Bool) (r : registry.Registry)
      (free : s.live = none) (ptr : h.ptr ≠ 0#usize)
      (plan : lifecycle.plan h.target h.flags (decide (h.got ≠ 0#usize)) h.arm = ok (.Ok h.plan))
      (build : Built sys h) (check : Allowed sys h cb)
      (quietCaller : h.quiescentLive = true → sys.noForeignExecutor h ∧ sys.noSuspendedPatchPC h)
      (slot : s.reg.plan h.target h.got = ok (.Ok (h.idx,h.id)))
      (reserve : s.reg.reserve h.ptr h.target h.got = ok (.Ok h.id,r))
      (backup : Isa.read s.mem h.window.start h.window.len = h.window.saved)
      (gate : WindowGate sys h) :
      Step sys s (.install h cb restored)
        {s.emit (publish h cb restored) with
          reg := r, live := some h
          mem := write s.mem h.window.start h.window.len h.window.bytes}
  | reject (w : PatchWindow) (written restored : Bool)
      (result : lifecycle.published written restored = ok .None) :
      Step sys s (.rejected written restored)
        {s with mem := if written then write s.mem w.start w.len w.bytes else s.mem}
  | toggle_enable (v n : Usize) (en : v.val = current s.log .enabled)
      (count : n.val = current s.log .active)
      (enable : lifecycle.toggle v (.Some .Enable) n = ok (.Ok .Enabled)) :
      Step sys s .enable (s.emit [⟨0,.ldar,.enabled,0⟩,⟨0,.ldar,.active,0⟩,⟨0,.stlr,.enabled,1⟩])
  | toggle_disable (v n : Usize) (en : v.val = current s.log .enabled)
      (count : n.val = current s.log .active)
      (disable : lifecycle.toggle v (.Some .Disable) n = ok (.Ok .Disabled)) :
      Step sys s .disable (s.emit [⟨0,.ldar,.enabled,0⟩,⟨0,.ldar,.active,0⟩,⟨0,.stlr,.enabled,2⟩])
  | switch (h cb) (live : s.live = some h) (check : Allowed sys h cb) :
      Step sys s (.toggle h cb) (s.emit [⟨0,.stlr,.leave,cb⟩])
  | dispatch_enter (p : Ticket) (h : Hook) (v g : Usize)
      (live : s.live = some h) (owner : p.ptr = h.ptr) (fresh : p.slot = none)
      (en : v.val = current s.log .enabled) (guard : g.val = current s.log (.guard p.tid))
      (restart : sys.synchronized p.tid h.id.val)
      (accept : return_stack.enter v g = ok true) (room : s.pins.length < Usize.max) :
      Step sys s (.enter p.tid v g)
        {s.emit [⟨p.tid,.fetch,.text,0⟩,⟨p.tid,.fetch,.code,0⟩,⟨p.tid,.rmw,.guard p.tid,1⟩,
          ⟨p.tid,.ldar,.enabled,0⟩,⟨p.tid,.ldar,.depth p.tid,0⟩,
          ⟨p.tid,.rmw,.active,current s.log .active+1⟩] with pins := p::s.pins}
  | invoke_callback (p : Ticket) (cb : Nat) (held : p ∈ s.pins)
      (entry : p.slot = none) (guard : current s.log (.guard p.tid) = 1)
      (contract : sys.permitted p.tid cb) :
      Step sys s (.callback p.tid cb)
        {s.emit [⟨p.tid,.invoke,.metadata,cb⟩] with mem := sys.callback p.tid cb s.mem}
  | save (p : Ticket) (xs ys : List Ticket) (q : Saved p.link) (pending : p.slot = none)
      (held : s.pins = xs ++ p::ys) (guard : current s.log (.guard p.tid) = 1)
      (depth : q.n.val = current s.log (.depth p.tid)) (cb : current s.log .leave ≠ 0)
      (h : Hook) (live : s.live = some h) (index : q.site.val = h.idx.val) :
      Step sys s (.reserve p.link q)
        {s.emit [⟨p.tid,.ldar,.leave,0⟩,⟨p.tid,.rmw,.depth p.tid,q.d.val⟩,
          ⟨p.tid,.stlr,.guard p.tid,0⟩] with pins := xs ++ {p with slot := some q}::ys}
  | overflow (p : Ticket) (n : Usize) (held : p ∈ s.pins)
      (depth : n.val = current s.log (.depth p.tid)) (full : 22 ≤ n.val) :
      Step sys s (.overflow n) (s.emit [⟨p.tid,.ldar,.depth p.tid,0⟩])
  | finish (p : Ticket) (xs ys : List Ticket) (held : s.pins = xs ++ p::ys)
      (entry : p.slot = none) :
      Step sys s .finish
        {s.emit [⟨p.tid,.rmw,.active,current s.log .active-1⟩,
          ⟨p.tid,.stlr,.guard p.tid,0⟩] with pins := xs ++ ys}
  | dispatch_leave (p : Ticket) (xs ys : List Ticket) (q : Saved p.link)
      (held : s.pins = xs ++ p::ys) (slot : p.slot = some q)
      (depth : q.d.val = current s.log (.depth p.tid))
      (free : current s.log (.guard p.tid) = 0)
      (contract : current s.log .leave ≠ 0 → sys.permitted p.tid (current s.log .leave))
      (pop : return_stack.release_step q.d = ok (.Some q.n)) :
      Step sys s (.leave p q)
        {s.emit [⟨p.tid,.rmw,.guard p.tid,1⟩,⟨p.tid,.ldar,.depth p.tid,0⟩,
          ⟨p.tid,.ldar,.site,0⟩,⟨p.tid,.read,.metadata,0⟩,⟨p.tid,.ldar,.leave,0⟩,
          ⟨p.tid,.invoke,.leave,current s.log .leave⟩,
          ⟨p.tid,.rmw,.depth p.tid,q.n.val⟩,⟨p.tid,.rmw,.active,current s.log .active-1⟩,
          ⟨p.tid,.stlr,.guard p.tid,0⟩] with
          pins := xs ++ ys
          mem := if current s.log .leave = 0 then s.mem
                 else sys.callback p.tid (current s.log .leave) s.mem}
  | reclaim_quiescent (h : Hook) (n : Usize) (r : registry.Registry) (live : s.live = some h) (quiet : sys.quiet h.id.val)
      (disabled : current s.log .enabled = 2) (count : n.val = current s.log .active)
      (check : lifecycle.toggle 2#usize .None n = ok (.Ok .Reclaimed))
      (take : s.reg.take h.id = ok (.Ok h.ptr,r))
      (gate : WindowGate sys h) :
      Step sys s (.reclaim h n)
        {s.emit ([⟨0,.ldar,.enabled,0⟩,⟨0,.ldar,.active,0⟩] ++ change h true ++
          [⟨0,.stlr,.enabled,3⟩]) with
          live := none, reg := r
          mem := write s.mem h.window.start h.window.len h.window.saved}
  | async_signal (t : Nat) (a b : Interleaving.Thread)
      (guard : a.guard = decide (current s.log (.guard t) ≠ 0))
      (depth : a.depth = current s.log (.depth t)) (nested : Interleaving.AsyncSignal a b) :
      Step sys s (.signal a b) (s.emit [⟨t,.signal,.guard t,0⟩])
  | fork_clone (t : Nat) (a : Interleaving.Thread)
      (guard : a.guard = decide (current s.log (.guard t) ≠ 0))
      (depth : a.depth = current s.log (.depth t)) : Step sys s (.fork a) (s.emit [⟨t,.fork,.depth t,0⟩])
  | intel (h : Hook) (t n) (x u : X86_64.State) (live : s.live = some h) (arch : h.arm = false)
      (sync : sys.synchronized t h.id.val) (mem : x.mem = sys.cpuFetch t h.id.val s.mem)
      (run : PublicIsa.Intel.run x n = some u) :
      Step sys s (.intel x u n) (s.emit [⟨t,.fetch,.text,0⟩])
  | arm (h : Hook) (t n) (x u : AArch64.State) (live : s.live = some h) (arch : h.arm = true)
      (sync : sys.synchronized t h.id.val) (mem : x.mem = sys.cpuFetch t h.id.val s.mem)
      (run : PublicIsa.Arm.run x n = some u) :
      Step sys s (.arm x u n) (s.emit [⟨t,.fetch,.text,0⟩])
  | lookup {N : Usize} (m : elf.Image N) (dynamic sought) :
      Step sys s (.lookup m dynamic sought) s

abbrev History := List (World × Action × World)

inductive Trace (sys : SystemAssumptions) : History → World → Prop
  | start (r m) (init : registry.INITIAL = ok r) : Trace sys [] ⟨[],r,none,[],m⟩
  | next {xs s a u} (past : Trace sys xs s) (step : Step sys s a u) :
      Trace sys ((s,a,u)::xs) u

theorem replay_append (c v a b) : replay c v (a ++ b) = replay c (replay c v a) b :=
  List.foldl_append

theorem replay_cons (c v e es) : replay c v (e::es) =
    replay c (if e.loc = c ∧ Writes e.kind then e.data else v) es := rfl

theorem replay_nil (c v) : replay c v [] = v := rfl

def Pinned (s : World) : Prop :=
  current s.log .active = s.pins.length ∧
  (∀ h, s.live = some h → current s.log .site = h.ptr.val ∧
    current s.log .metadata = h.target.val ∧ h.ptr ≠ 0#usize) ∧
  ∀ p ∈ s.pins, p.ptr.val = current s.log .site ∧ s.live ≠ none

theorem Pinned.empty {s : World} (inv : Pinned s) (free : s.live = none) : s.pins = [] := by
  apply List.eq_nil_iff_forall_not_mem.mpr
  exact fun p hp => (inv.2.2 p hp).2 free

theorem Pinned.drained {s : World} (inv : Pinned s) {n : Usize}
    (count : n.val = current s.log .active)
    (check : lifecycle.toggle 2#usize .None n = ok (.Ok .Reclaimed)) : s.pins = [] := by
  exact List.length_eq_zero_iff.mp (inv.1.symm.trans (count.symm.trans (Retention.reclaim_zero n check)))

set_option maxHeartbeats 3000000 in
theorem step_pinned {sys s a u} (inv : Pinned s) (step : Step sys s a u) : Pinned u := by
  obtain ⟨cnt,pub,held⟩ := inv
  cases step with
  | attach h cb restored r free ptr =>
    have nil := Pinned.empty ⟨cnt,pub,held⟩ free
    by_cases got : h.got = 0#usize <;>
      simp [Pinned,World.emit,append_current,publish,change,got,replay_append,replay_cons,
        replay_nil,flush_preserves,Writes,nil] <;> scalar_tac
  | reclaim_quiescent h n r live quiet disabled count check =>
    have nil := Pinned.drained ⟨cnt,pub,held⟩ count check
    by_cases got : h.got = 0#usize <;>
      simp [Pinned,World.emit,append_current,change,got,replay_append,replay_cons,
        replay_nil,flush_preserves,Writes,cnt,nil]
  | dispatch_enter p h v g live owner =>
    simp only [Pinned,World.emit,append_current,replay_cons,replay_nil]
    refine ⟨?_,pub,?_⟩
    · simp [Writes,cnt]
    intro q hq
    rcases List.mem_cons.mp hq with rfl|hq
    · exact ⟨by rw [owner]; exact (pub h live).1.symm,by simp [live]⟩
    exact held q hq
  | save p xs ys recd pending pins =>
    rw [pins] at cnt held
    simp only [Pinned,World.emit,append_current,replay_cons,replay_nil]
    refine ⟨?_,pub,?_⟩
    · simp [Writes,cnt]
    intro q hq
    simp only [List.mem_append,List.mem_cons] at hq held
    rcases hq with h|rfl|h
    · exact held q (.inl h)
    · exact held p (.inr (.inl rfl))
    · exact held q (.inr (.inr h))
  | finish p xs ys pins | dispatch_leave p xs ys _ pins =>
    rw [pins] at cnt held
    simp only [Pinned,World.emit,append_current,replay_cons,replay_nil]
    refine ⟨?_,pub,?_⟩
    · simp [Writes,cnt]
    intro q hq
    apply held
    simp only [List.mem_append,List.mem_cons] at hq ⊢
    exact hq.imp_right Or.inr
  | _ =>
    simp only [Pinned,World.emit,append_current,replay_cons,replay_nil]
    exact ⟨cnt,pub,held⟩

theorem return_sites_pinned {sys xs s} (run : Trace sys xs s) : Pinned s := by
  induction run with
  | start => exact ⟨rfl,by simp,by simp⟩
  | next _ st ih => exact step_pinned ih st


def SwitchCell (c : Cell) := c = .site ∨ c = .enabled ∨ c = .leave ∨ c = .active

def Released (l : Log) := ∀ e ∈ l, SwitchCell e.loc → Writes e.kind → Releases e.kind

theorem released_append (a b : Log) : Released (a++b) ↔ Released a ∧ Released b := by
  unfold Released
  simp only [List.forall_mem_append]

theorem released_cons (e : Event) (l : Log) :
    Released (e::l) ↔ (SwitchCell e.loc → Writes e.kind → Releases e.kind) ∧ Released l := by
  simp [Released]

theorem released_flush (t k a b p) : Released (flush t k a b p) := by
  cases p <;> simp [flush,Released,Writes,Releases]
  rintro e (⟨_,_,rfl⟩|rfl|⟨_,_,rfl⟩|rfl|rfl) <;> simp

set_option maxHeartbeats 1500000 in
theorem released_trace {sys xs s} (run : Trace sys xs s) : Released s.log := by
  induction run with
  | start => simp [Released]
  | next _ st ih =>
    have empty : Released [] := by simp [Released]
    cases st with
    | attach h | reclaim_quiescent h =>
      by_cases got : h.got = 0#usize <;>
        simp [World.emit,publish,change,got,released_append,released_cons,released_flush,
          SwitchCell,Writes,Releases,ih,empty]
    | _ => simp [World.emit,released_append,released_cons,SwitchCell,Writes,Releases,ih,empty]

theorem release_store {l : Log} (ok : Released l) (x : Node)
    (wr : store (graph l) x) (swc : SwitchCell x.2) : Releases ((graph l).kind x) := by
  rcases x with ⟨_|n,c⟩
  · exact .inl rfl
  change SwitchCell c at swc
  change Writes (event l (n+1,c)).kind at wr
  change Releases (event l (n+1,c)).kind
  cases e : l[n]? with
  | none => simp [event,e,Writes] at wr
  | some v =>
    by_cases h : v.loc = c
    · simp [event,e,h] at wr ⊢
      exact ok v (List.mem_of_getElem? e) (h.symm ▸ swc) wr
    · simp [event,e,h,Writes] at wr

def Visible (l : Log) := ∀ r : Node, SwitchCell r.2 → (graph l).kind r = .ldar →
  ∃ w, sw (graph l) w r ∧ (graph l).input r = (graph l).val w ∧
    (∀ v, (graph l).rf v r → v = w) ∧ ∀ v, hb (graph l) v r → ¬(graph l).co w v

theorem switch_visibility {sys xs s} (run : Trace sys xs s) : Visible s.log := by
  intro r c read
  apply switch_value _ (rc_graph s.log) r read
  intro w wr same
  apply release_store (released_trace run) w wr
  change w.2 = r.2 at same
  rwa [same]

theorem trace_to_graph {sys xs s} (run : Trace sys xs s) :
    Pinned s ∧ Visible s.log ∧ Coherence (graph s.log) ∧ RC11 (graph s.log) ∧
    ArmOrder (graph s.log) ∧ FetchOrder (graph s.log) :=
  ⟨return_sites_pinned run,switch_visibility run,coherent_graph _,rc_graph _,arm_graph _,fetch_graph _⟩

end WeakMemory
