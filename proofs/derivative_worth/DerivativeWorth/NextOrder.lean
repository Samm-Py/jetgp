import DerivativeWorth.Ceiling
import Mathlib.Analysis.Calculus.Taylor
import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Topology.Algebra.Module.FiniteDimension
import Mathlib.LinearAlgebra.Dimension.StrongRankCondition
import Mathlib.Algebra.Order.Antidiag.Pi

/-! The next order: with every derivative of order below `p` known, the new derivatives of order `p` are together worth at most
as many plain points. -/

open Metric Filter Topology Set

local notation:10000 n "!" => Nat.factorial n

namespace DerivativeWorth

variable {E H : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup H] [NormedSpace ℝ H]

/-! ### Derivatives along lists of directions -/

lemma lineDeriv_eq (l : List E) {n : ℕ} {f : E → H} (hf : ContDiff ℝ n f) (hl : l.length + 1 ≤ n) (v : E) :
    listDeriv (v :: l) f = fun x => fderiv ℝ (listDeriv l f) x v := by
  have hd : Differentiable ℝ (listDeriv l f) :=
    (listDeriv_contDiff (n := 1) l (hf.of_le (by exact_mod_cast (by omega : 1 + l.length ≤ n)))).differentiable (by simp)
  funext x
  exact (hd x).lineDeriv_eq_fderiv

lemma listDeriv_swap (a b : E) (l : List E) {f : E → H} (hf : ContDiff ℝ ((l.length + 2 : ℕ)) f) :
    listDeriv (a :: b :: l) f = listDeriv (b :: a :: l) f := by
  have h2 : ContDiff ℝ ((2 : ℕ)) (listDeriv l f) := listDeriv_contDiff (n := 2) l (by rwa [add_comm])
  have hD : Differentiable ℝ (fderiv ℝ (listDeriv l f)) :=
    (h2.fderiv_right (m := 1) (by norm_num)).differentiable (by simp)
  have key : ∀ u v : E, listDeriv (u :: v :: l) f = fun x => fderiv ℝ (fderiv ℝ (listDeriv l f)) x u v := by
    intro u v
    rw [lineDeriv_eq (v :: l) hf (by simp), lineDeriv_eq l hf (by omega)]
    funext x
    have := ((hD x).hasFDerivAt.clm_apply (hasFDerivAt_const v x)).fderiv
    rw [this]; simp
  rw [key, key]
  funext x
  exact (h2.contDiffAt.isSymmSndFDerivAt (by simp)).eq a b

lemma listDeriv_perm {l l' : List E} (h : l.Perm l') : ∀ {f : E → H}, ContDiff ℝ l.length f →
    listDeriv l f = listDeriv l' f := by
  induction h with
  | nil => intro f _; rfl
  | cons v _ ih =>
    intro f hf
    funext x
    simp only [listDeriv]
    rw [ih (hf.of_le (by simp))]
  | swap a b l => intro f hf; exact listDeriv_swap b a l hf
  | trans h1 _ ih1 ih2 => intro f hf; rw [ih1 hf, ih2 (by rwa [← h1.length_eq])]

lemma count_idx {m : ℕ} (α : Fin m → ℕ) (i : Fin m) :
    ((List.finRange m).flatMap fun j => List.replicate (α j) j).count i = α i := by
  rw [List.count_flatMap, ← Fin.sum_univ_def]
  simp [List.count_replicate]

/-- Any list of the directions `V i` gives one of the mixed derivatives. -/
lemma listDeriv_map_eq {m : ℕ} (V : Fin m → E) (r : List (Fin m)) {f : E → H} (hf : ContDiff ℝ r.length f) :
    ∑ i, r.count i = r.length ∧ listDeriv (r.map V) f = mixedDeriv V (fun i => r.count i) f := by
  have hp : r.Perm ((List.finRange m).flatMap fun j => List.replicate (r.count j) j) :=
    List.perm_iff_count.2 fun i => (count_idx (fun j => r.count j) i).symm
  have hq : (r.map V).Perm (dirs V fun i => r.count i) := hp.map V
  refine ⟨?_, listDeriv_perm hq (by simpa using hf)⟩
  rw [← length_dirs V, ← hq.length_eq, List.length_map]

/-- The `k`-th derivative along a combination `s` of the directions is a combination of the mixed derivatives of order `k`. -/
lemma replicate_mem {m p : ℕ} (V : Fin m → E) {f : E → H} (hf : ContDiff ℝ p f) (k : ℕ) (hk : k ≤ p) {s : E}
    (hs : s ∈ Submodule.span ℝ (range V)) :
    listDeriv (List.replicate k s) f ∈
      Submodule.span ℝ {g : E → H | ∃ r : List (Fin m), r.length = k ∧ g = listDeriv (r.map V) f} := by
  induction k with
  | zero => exact Submodule.subset_span ⟨[], rfl, rfl⟩
  | succ k ih =>
    have hG := ih (by omega)
    rw [List.replicate_succ, lineDeriv_eq _ hf (by simpa using hk)]
    have : ∀ G ∈ Submodule.span ℝ {g : E → H | ∃ r : List (Fin m), r.length = k ∧ g = listDeriv (r.map V) f},
        Differentiable ℝ G ∧ ∀ s' ∈ Submodule.span ℝ (range V), (fun x => fderiv ℝ G x s') ∈
          Submodule.span ℝ {g : E → H | ∃ r : List (Fin m), r.length = k + 1 ∧ g = listDeriv (r.map V) f} := by
      intro G hG
      induction hG using Submodule.span_induction with
      | mem G hG =>
        obtain ⟨r, hr, rfl⟩ := hG
        refine ⟨(listDeriv_contDiff (n := 1) _ (hf.of_le (by
          rw [List.length_map, hr]; exact_mod_cast (by omega : 1 + k ≤ p)))).differentiable (by simp), ?_⟩
        intro s' hs'
        induction hs' using Submodule.span_induction with
        | mem s' hs' =>
          obtain ⟨i, rfl⟩ := hs'
          refine Submodule.subset_span ⟨i :: r, by simp [hr], ?_⟩
          rw [List.map_cons, lineDeriv_eq _ hf (by rw [List.length_map, hr]; exact hk)]
        | zero => simp only [map_zero]; exact Submodule.zero_mem _
        | add a b _ _ ha hb => simp only [map_add]; exact Submodule.add_mem _ ha hb
        | smul c a _ ha => simp only [map_smul]; exact Submodule.smul_mem _ c ha
      | zero =>
        refine ⟨differentiable_const 0, fun s' _ => ?_⟩
        have : (fun x => fderiv ℝ (0 : E → H) x s') = 0 := by funext x; simp
        rw [this]; exact Submodule.zero_mem _
      | add a b _ _ ha hb =>
        refine ⟨ha.1.add hb.1, fun s' hs' => ?_⟩
        convert Submodule.add_mem _ (ha.2 s' hs') (hb.2 s' hs') using 1
        funext x; rw [fderiv_add (ha.1 x) (hb.1 x)]; rfl
      | smul c a _ ha =>
        refine ⟨ha.1.const_smul c, fun s' hs' => ?_⟩
        convert Submodule.smul_mem _ c (ha.2 s' hs') using 1
        funext x; rw [fderiv_const_smul (ha.1 x)]; rfl
    exact (this _ hG).2 s hs

lemma replicate_mem_at {m p : ℕ} (V : Fin m → E) {f : E → H} (hf : ContDiff ℝ p f) (k : ℕ) (hk : k ≤ p) {s : E}
    (hs : s ∈ Submodule.span ℝ (range V)) (y : E) :
    listDeriv (List.replicate k s) f y ∈
      Submodule.span ℝ {w : H | ∃ α : Fin m → ℕ, ∑ i, α i = k ∧ w = mixedDeriv V α f y} := by
  have h := Submodule.mem_map_of_mem (f := (LinearMap.proj y : (E → H) →ₗ[ℝ] H)) (replicate_mem V hf k hk hs)
  rw [Submodule.map_span] at h
  refine Submodule.span_mono ?_ h
  rintro _ ⟨g, ⟨r, hr, rfl⟩, rfl⟩
  have := listDeriv_map_eq V r (f := f) (hf.of_le (by rw [hr]; exact_mod_cast hk))
  exact ⟨fun i => r.count i, by rw [this.1, hr], by simp [this.2]⟩

/-! ### Taylor expansion along a direction -/

lemma iteratedDeriv_line (f : E → H) (y s : E) (k : ℕ) :
    iteratedDeriv k (fun t : ℝ => f (y + t • s)) = fun t => listDeriv (List.replicate k s) f (y + t • s) := by
  induction k with
  | zero => simp [listDeriv]
  | succ k ih =>
    rw [iteratedDeriv_succ, ih, List.replicate_succ]
    funext t
    simp only [listDeriv, lineDeriv]
    have : (fun r : ℝ => listDeriv (List.replicate k s) f (y + t • s + r • s)) =
        fun r => (fun q : ℝ => listDeriv (List.replicate k s) f (y + q • s)) (t + r) := by
      funext r; simp only [add_smul, add_assoc]
    rw [this]
    exact ((deriv_comp_const_add (fun q : ℝ => listDeriv (List.replicate k s) f (y + q • s)) t 0).trans
      (by rw [add_zero])).symm

/-- The Taylor polynomial of order `p` along `s`. -/
noncomputable def tay (p : ℕ) (f : E → H) (y s : E) (h : ℝ) : H :=
  ∑ k ∈ Finset.range (p + 1), ((k ! : ℝ)⁻¹ * h ^ k) • listDeriv (List.replicate k s) f y

lemma tay_tendsto {p : ℕ} {f : E → H} (hf : ContDiff ℝ p f) (y s : E) :
    Tendsto (fun h : ℝ => (h⁻¹) ^ p • (f (y + h • s) - tay p f y s h)) (𝓝[>] 0) (𝓝 0) := by
  have hψ : ContDiff ℝ p (fun t : ℝ => f (y + t • s)) :=
    hf.comp (contDiff_const.add (contDiff_id.smul contDiff_const))
  have h := (taylor_isLittleO_univ (x₀ := 0) hψ).tendsto_inv_smul_nhds_zero
  refine (h.mono_left nhdsWithin_le_nhds).congr fun t => ?_
  simp only [taylor_within_apply, sub_zero, iteratedDerivWithin_univ, iteratedDeriv_line, zero_smul, add_zero, tay, inv_pow]

/-! ### An iterated difference quotient as a fixed combination of values -/

/-- Weights and offsets of the iterated difference. -/
def terms : List E → List (ℝ × E)
  | [] => [(1, 0)]
  | v :: l => (terms l).map (fun q => (q.1, q.2 + v)) ++ (terms l).map (fun q => (-q.1, q.2))

lemma terms_mem (S : Submodule ℝ E) (l : List E) (hl : ∀ v ∈ l, v ∈ S) : ∀ q ∈ terms l, q.2 ∈ S := by
  induction l with
  | nil => intro q hq; simp only [terms, List.mem_singleton] at hq; rw [hq]; exact S.zero_mem
  | cons v l ih =>
    have ih' := ih fun w hw => hl w (List.mem_cons_of_mem _ hw)
    intro q hq
    simp only [terms, List.mem_append, List.mem_map] at hq
    rcases hq with ⟨a, ha, rfl⟩ | ⟨a, ha, rfl⟩
    · exact S.add_mem (ih' a ha) (hl v List.mem_cons_self)
    · exact ih' a ha

lemma listQuot_eq (h : ℝ) (l : List E) : ∀ (f : E → H) (y : E),
    listQuot h l f y = (h⁻¹) ^ l.length • ((terms l).map fun q => q.1 • f (y + h • q.2)).sum := by
  induction l with
  | nil => intro f y; simp [listQuot, terms]
  | cons v l ih =>
    intro f y
    have aux : ∀ L : List (ℝ × E), (L.map fun q => q.1 • quot h v f (y + h • q.2)).sum =
        h⁻¹ • ((L.map fun q => q.1 • f (y + h • (q.2 + v))).sum + (L.map fun q => (-q.1) • f (y + h • q.2)).sum) := by
      intro L
      induction L with
      | nil => simp
      | cons q L ihL =>
        rw [List.map_cons, List.sum_cons, ihL]
        simp only [List.map_cons, List.sum_cons, quot, smul_add h, ← add_assoc]
        module
    rw [listQuot, ih, aux, terms, List.map_append, List.sum_append, List.map_map, List.map_map, smul_smul,
      List.length_cons, pow_succ]
    rfl

/-- The new derivatives lie in the span of the old ones and of the `p`-th derivatives along single directions. -/
lemma mem_of_closed {p : ℕ} {f : E → H} (hf : ContDiff ℝ p f) (y : E) (S : Submodule ℝ E) (T : Submodule ℝ H)
    (hT : IsClosed (T : Set H)) (hS : ∀ s ∈ S, ∀ k ≤ p, listDeriv (List.replicate k s) f y ∈ T) (l : List E)
    (hl : l.length = p) (hlS : ∀ v ∈ l, v ∈ S) : listDeriv l f y ∈ T := by
  have htay : ∀ s ∈ S, ∀ h, tay p f y s h ∈ T := fun s hs h =>
    T.sum_mem fun k hk => T.smul_mem _ (hS s hs k (by simpa [Nat.lt_succ_iff] using hk))
  have aux : ∀ L : List (ℝ × E), (∀ q ∈ L, q.2 ∈ S) → ∃ t : ℝ → H, (∀ h, t h ∈ T) ∧
      Tendsto (fun h : ℝ => (h⁻¹) ^ p • (L.map fun q => q.1 • f (y + h • q.2)).sum - t h) (𝓝[>] 0) (𝓝 0) := by
    intro L hL
    induction L with
    | nil => exact ⟨fun _ => 0, fun _ => T.zero_mem, by simp⟩
    | cons q L ih =>
      obtain ⟨t, ht, hlim⟩ := ih fun a ha => hL a (List.mem_cons_of_mem _ ha)
      refine ⟨fun h => (h⁻¹) ^ p • q.1 • tay p f y q.2 h + t h, fun h =>
        T.add_mem (T.smul_mem _ (T.smul_mem _ (htay _ (hL q List.mem_cons_self) h))) (ht h), ?_⟩
      have := ((tay_tendsto hf y q.2).const_smul q.1).add hlim
      simp only [smul_zero, add_zero] at this
      refine this.congr fun h => ?_
      simp only [List.map_cons, List.sum_cons]
      module
  obtain ⟨t, ht, hlim⟩ := aux (terms l) (terms_mem S l hlS)
  have h1 := listQuot_tendsto l (f := f) (by rw [hl]; exact hf) y
  have h2 : Tendsto t (𝓝[>] 0) (𝓝 (listDeriv l f y)) := by
    have := h1.sub hlim
    simp only [sub_zero] at this
    refine this.congr fun h => ?_
    rw [listQuot_eq, hl]; abel
  exact hT.mem_of_tendsto h2 (Eventually.of_forall ht)

/-! ### The theorem -/

/-- What is known: every mixed derivative of order below `p`, at every point. -/
def lower {m n : ℕ} (φ : E → H) (V : Fin m → E) (p : ℕ) (x : Fin n → E) : Set H :=
  {w | ∃ j, ∃ α : Fin m → ℕ, ∑ i, α i < p ∧ w = mixedDeriv V α φ (x j)}

/-- What is for sale: every mixed derivative of order exactly `p`, at every point. -/
def new {m n : ℕ} (φ : E → H) (V : Fin m → E) (p : ℕ) (x : Fin n → E) : Set H :=
  {w | ∃ j, ∃ α : Fin m → ℕ, ∑ i, α i = p ∧ w = mixedDeriv V α φ (x j)}

/-- The number of new derivatives per point. -/
def numNew (m p : ℕ) : ℕ := (Finset.piAntidiag (Finset.univ : Finset (Fin m)) p).card

/-- At one point: at most `numNew m p` directions whose `p`-th derivatives, with the lower ones, give all the new ones. -/
lemma exists_directions {m p : ℕ} (V : Fin m → E) {f : E → H} (hf : ContDiff ℝ p f) (y : E) :
    ∃ b : Finset E, b.card ≤ numNew m p ∧ (∀ s ∈ b, s ∈ Submodule.span ℝ (range V)) ∧
      ∀ α : Fin m → ℕ, ∑ i, α i = p → mixedDeriv V α f y ∈
        Submodule.span ℝ ({w | ∃ α : Fin m → ℕ, ∑ i, α i < p ∧ w = mixedDeriv V α f y} ∪
          (fun s => listDeriv (List.replicate p s) f y) '' (b : Set E)) := by
  classical
  set w : E → H := fun s => listDeriv (List.replicate p s) f y with hw
  set D : Set E := (Submodule.span ℝ (range V) : Set E) with hD
  set N : Finset H := (Finset.piAntidiag (Finset.univ : Finset (Fin m)) p).image fun α => mixedDeriv V α f y with hN
  have hNset : ∀ {k : ℕ}, {z : H | ∃ α : Fin m → ℕ, ∑ i, α i = k ∧ z = mixedDeriv V α f y} =
      ((Finset.piAntidiag (Finset.univ : Finset (Fin m)) k).image fun α => mixedDeriv V α f y : Finset H) := by
    intro k; ext z; simp [Finset.mem_piAntidiag, eq_comm]
  obtain ⟨B, hBsub, hBspan, hBind⟩ := exists_linearIndependent ℝ (w '' D)
  have hBle : B ⊆ Submodule.span ℝ (N : Set H) := by
    intro z hz
    obtain ⟨s, hs, rfl⟩ := hBsub hz
    have := replicate_mem_at V hf p le_rfl hs y
    rwa [hNset] at this
  have hcard := linearIndependent_le_span' ((↑) : B → H) hBind (N : Set H) (by simpa using hBle)
  have hBfin : B.Finite := Cardinal.lt_aleph0_iff_set_finite.1 (hcard.trans_lt (Cardinal.natCast_lt_aleph0))
  have hBcard : hBfin.toFinset.card ≤ numNew m p := by
    have h1 : (hBfin.toFinset.card : Cardinal) ≤ Fintype.card (N : Set H) := by
      rw [← Cardinal.mk_coe_finset]; simpa using hcard
    have h2 : hBfin.toFinset.card ≤ Fintype.card (N : Set H) := by exact_mod_cast h1
    refine h2.trans ?_
    rw [show Fintype.card (N : Set H) = N.card by simp]
    exact Finset.card_image_le
  choose! g hgD hgw using fun z (hz : z ∈ B) => hBsub hz
  refine ⟨hBfin.toFinset.image g, Finset.card_image_le.trans hBcard, ?_, ?_⟩
  · intro s hs
    obtain ⟨z, hz, rfl⟩ := Finset.mem_image.1 hs
    exact hgD z (by simpa using hz)
  · intro α hα
    set L : Set H := {w | ∃ α : Fin m → ℕ, ∑ i, α i < p ∧ w = mixedDeriv V α f y} with hL
    set T := Submodule.span ℝ (L ∪ w '' (hBfin.toFinset.image g : Finset E)) with hT
    have hLfin : L.Finite := by
      have : L ⊆ ⋃ k ∈ Finset.range p, {z : H | ∃ α : Fin m → ℕ, ∑ i, α i = k ∧ z = mixedDeriv V α f y} := by
        rintro z ⟨β, hβ, rfl⟩
        exact mem_iUnion₂.2 ⟨_, Finset.mem_range.2 hβ, β, rfl, rfl⟩
      refine Set.Finite.subset (Set.Finite.biUnion (Finset.finite_toSet _) fun k _ => ?_) this
      rw [hNset]; exact Finset.finite_toSet _
    have : FiniteDimensional ℝ T :=
      FiniteDimensional.span_of_finite ℝ (hLfin.union ((Finset.finite_toSet _).image _))
    refine mem_of_closed hf y (Submodule.span ℝ (range V)) T T.closed_of_finiteDimensional ?_ (dirs V α)
      (by rw [length_dirs, hα]) ?_
    · intro s hs k hk
      rcases lt_or_eq_of_le hk with hlt | rfl
      · refine Submodule.span_mono ?_ (replicate_mem_at V hf k hk hs y)
        rintro z ⟨β, hβ, rfl⟩
        exact Or.inl ⟨β, by omega, rfl⟩
      · have h1 : w s ∈ Submodule.span ℝ B := by rw [hBspan]; exact Submodule.subset_span ⟨s, hs, rfl⟩
        refine Submodule.span_mono ?_ h1
        intro z hz
        exact Or.inr ⟨g z, by simpa using ⟨z, hz, rfl⟩, hgw z hz⟩
    · intro v hv
      simp only [dirs, List.mem_map] at hv
      obtain ⟨i, _, rfl⟩ := hv
      exact Submodule.subset_span ⟨i, rfl⟩

/-- **The next-order rule.** Keep every derivative of order below `p` at `n` points. The new derivatives of order `p`, in the
directions `V`, are together worth at most as many plain points: some `n * numNew m p` plain points added to the lower derivatives do
as well as all the new derivatives, up to any `ε > 0`, for every target in a compact set at once. -/
theorem next_order_aux {m n p : ℕ} {φ : E → H} (hφ : ContDiff ℝ p φ) (V : Fin m → E) (x : Fin n → E)
    {K : Set H} (hK : IsCompact K) {ε : ℝ} (hε : 0 < ε) :
    ∃ P : Finset E, P.card ≤ n * numNew m p ∧ ∀ u ∈ K,
      infDist u (Submodule.span ℝ (lower φ V p x ∪ φ '' (P : Set E)) : Set H) ≤
        infDist u (Submodule.span ℝ (lower φ V p x ∪ new φ V p x) : Set H) + ε := by
  classical
  choose b hbcard hbD hbspan using fun j => exists_directions V hφ (x j)
  set P : ℝ → Finset E := fun h => Finset.univ.biUnion fun j => (b j).image fun s => x j + h • s with hP
  have hPcard : ∀ h, (P h).card ≤ n * numNew m p := fun h => by
    refine Finset.card_biUnion_le.trans ?_
    refine (Finset.sum_le_card_nsmul _ _ (numNew m p) fun j _ => Finset.card_image_le.trans (hbcard j)).trans ?_
    simp
  have hdir : ∀ j, ∀ s ∈ b j, ∃ W : ℝ → H,
      (∀ h, W h ∈ Submodule.span ℝ (lower φ V p x ∪ φ '' (P h : Set E))) ∧
        Tendsto W (𝓝[>] 0) (𝓝 (listDeriv (List.replicate p s) φ (x j))) := by
    intro j s hs
    refine ⟨fun h => (p ! : ℝ) • ((h⁻¹) ^ p • (φ (x j + h • s) -
      ∑ k ∈ Finset.range p, ((k ! : ℝ)⁻¹ * h ^ k) • listDeriv (List.replicate k s) φ (x j))), fun h => ?_, ?_⟩
    · refine Submodule.smul_mem _ _ (Submodule.smul_mem _ _ (Submodule.sub_mem _ ?_ (Submodule.sum_mem _ fun k hk => ?_)))
      · refine Submodule.subset_span (Or.inr ⟨_, ?_, rfl⟩)
        simp only [hP, Finset.coe_biUnion, mem_iUnion]
        exact ⟨j, by simp, Finset.mem_coe.2 (Finset.mem_image.2 ⟨s, hs, rfl⟩)⟩
      · have hk' := Finset.mem_range.1 hk
        refine Submodule.smul_mem _ _ (Submodule.span_mono ?_ (replicate_mem_at V hφ k hk'.le (hbD j s hs) (x j)))
        rintro z ⟨β, hβ, rfl⟩
        exact Or.inl ⟨j, β, by omega, rfl⟩
    · have h0 := ((tay_tendsto hφ (x j) s).const_smul (p ! : ℝ)).add_const (listDeriv (List.replicate p s) φ (x j))
      simp only [smul_zero, zero_add] at h0
      refine h0.congr' ?_
      filter_upwards [self_mem_nhdsWithin] with h hh
      have hh' : h ≠ 0 := ne_of_gt hh
      have hp : (p ! : ℝ) ≠ 0 := by exact_mod_cast Nat.factorial_ne_zero p
      have e : (p ! : ℝ) * ((h⁻¹) ^ p * ((p ! : ℝ)⁻¹ * h ^ p)) = 1 := by
        rw [inv_pow]; field_simp
      simp only [tay, Finset.sum_range_succ, ← sub_sub, smul_sub, smul_smul, e, one_smul]
      abel
  have hall : ∀ w ∈ Submodule.span ℝ (lower φ V p x ∪ new φ V p x), ∃ W : ℝ → H,
      (∀ h, W h ∈ Submodule.span ℝ (lower φ V p x ∪ φ '' (P h : Set E))) ∧ Tendsto W (𝓝[>] 0) (𝓝 w) := by
    set Good : Set H := {w | ∃ W : ℝ → H, (∀ h, W h ∈ Submodule.span ℝ (lower φ V p x ∪ φ '' (P h : Set E))) ∧
      Tendsto W (𝓝[>] 0) (𝓝 w)} with hGood
    have hspan : ∀ S : Set H, S ⊆ Good → ∀ w ∈ Submodule.span ℝ S, w ∈ Good := by
      intro S hS w hw
      induction hw using Submodule.span_induction with
      | mem w hw => exact hS hw
      | zero => exact ⟨fun _ => 0, fun _ => Submodule.zero_mem _, tendsto_const_nhds⟩
      | add a b _ _ iha ihb =>
        obtain ⟨Wa, ha, ta⟩ := iha
        obtain ⟨Wb, hb, tb⟩ := ihb
        exact ⟨fun h => Wa h + Wb h, fun h => Submodule.add_mem _ (ha h) (hb h), ta.add tb⟩
      | smul c a _ iha =>
        obtain ⟨Wa, ha, ta⟩ := iha
        exact ⟨fun h => c • Wa h, fun h => Submodule.smul_mem _ c (ha h), ta.const_smul c⟩
    have hlow : lower φ V p x ⊆ Good := fun w hw =>
      ⟨fun _ => w, fun _ => Submodule.subset_span (Or.inl hw), tendsto_const_nhds⟩
    refine hspan _ (union_subset hlow ?_)
    rintro w ⟨j, α, hα, rfl⟩
    refine hspan _ (union_subset ?_ ?_) _ (hbspan j α hα)
    · rintro w ⟨β, hβ, rfl⟩; exact hlow ⟨j, β, hβ, rfl⟩
    · rintro w ⟨s, hs, rfl⟩; exact hdir j s hs
  have hpt : ∀ u : H, ∀ᶠ h in 𝓝[>] (0:ℝ),
      infDist u (Submodule.span ℝ (lower φ V p x ∪ φ '' (P h : Set E)) : Set H) <
        infDist u (Submodule.span ℝ (lower φ V p x ∪ new φ V p x) : Set H) + ε / 3 := by
    intro u
    obtain ⟨w, hw, hd⟩ := (infDist_lt_iff (Submodule.nonempty (Submodule.span ℝ (lower φ V p x ∪ new φ V p x)))).1
      (show infDist u (Submodule.span ℝ (lower φ V p x ∪ new φ V p x) : Set H) <
        infDist u (Submodule.span ℝ (lower φ V p x ∪ new φ V p x) : Set H) + ε / 3 by linarith)
    obtain ⟨W, hW, ht⟩ := hall w hw
    filter_upwards [(tendsto_const_nhds.dist ht).eventually_lt_const hd] with h hh
    exact (infDist_le_dist_of_mem (hW h)).trans_lt hh
  obtain ⟨t, _, htf, hcov⟩ := hK.finite_cover_balls (show 0 < ε / 3 by positivity)
  obtain ⟨h, hh⟩ := ((eventually_all_finite htf).2 fun u _ => hpt u).exists
  refine ⟨P h, hPcard h, fun u hu => ?_⟩
  obtain ⟨u₀, hu₀, hball⟩ := mem_iUnion₂.1 (hcov hu)
  have h1 := infDist_le_infDist_add_dist (x := u) (y := u₀)
    (s := (Submodule.span ℝ (lower φ V p x ∪ φ '' (P h : Set E)) : Set H))
  have h2 := infDist_le_infDist_add_dist (x := u₀) (y := u)
    (s := (Submodule.span ℝ (lower φ V p x ∪ new φ V p x) : Set H))
  have h3 := hh u₀ hu₀
  rw [mem_ball] at hball
  rw [dist_comm u₀ u] at h2
  linarith

end DerivativeWorth
