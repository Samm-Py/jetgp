import DerivativeWorth.Defs
import Mathlib.Analysis.Calculus.ContDiff.Operations
import Mathlib.Analysis.Calculus.Deriv.Shift
import Mathlib.Analysis.Calculus.LineDeriv.Basic
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Topology.MetricSpace.HausdorffDistance
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic

open Metric Filter Topology Set

namespace DerivativeWorth

variable {E H : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup H] [NormedSpace ℝ H]

/-- The list in which direction `V i` appears `α i` times. -/
def dirs {m : ℕ} (V : Fin m → E) (α : Fin m → ℕ) : List E :=
  ((List.finRange m).flatMap fun i => List.replicate (α i) i).map V

/-- The mixed derivative of `f` of order `α i` along each direction `V i`. -/
noncomputable def mixedDeriv {m : ℕ} (V : Fin m → E) (α : Fin m → ℕ) (f : E → H) : E → H :=
  listDeriv (dirs V α) f

/-- One forward difference quotient. -/
noncomputable def quot (h : ℝ) (v : E) (f : E → H) : E → H := fun x => h⁻¹ • (f (x + h • v) - f x)

/-- Iterated forward difference quotients. -/
noncomputable def listQuot (h : ℝ) : List E → (E → H) → E → H
  | [], f => f
  | v :: l, f => listQuot h l (quot h v f)

lemma quot_contDiff {n : ℕ} {f : E → H} (hf : ContDiff ℝ n f) (h : ℝ) (v : E) :
    ContDiff ℝ n (quot h v f) := by
  unfold quot
  exact contDiff_const.smul ((hf.comp (contDiff_id.add contDiff_const)).sub hf)

lemma listDeriv_contDiff (l : List E) : ∀ {n : ℕ} {f : E → H}, ContDiff ℝ ((n + l.length : ℕ)) f →
    ContDiff ℝ n (listDeriv l f) := by
  induction l with
  | nil => intro n f hf; simpa [listDeriv] using hf
  | cons v l ih =>
    intro n f hf
    have h1 : ContDiff ℝ ((n + 1 : ℕ)) (listDeriv l f) := ih (by
      convert hf using 2; simp only [List.length_cons]; push_cast; ring)
    have hd : Differentiable ℝ (listDeriv l f) := h1.differentiable (by simp)
    have : listDeriv (v :: l) f = fun x => fderiv ℝ (listDeriv l f) x v := by
      funext x; exact (hd x).lineDeriv_eq_fderiv
    rw [this]
    exact (h1.fderiv_right (m := n) (by norm_cast)).clm_apply contDiff_const

/-- Differentiation commutes with a difference quotient. -/
lemma listDeriv_quot (l : List E) (h : ℝ) (v : E) : ∀ {f : E → H}, ContDiff ℝ l.length f →
    listDeriv l (quot h v f) = quot h v (listDeriv l f) := by
  induction l with
  | nil => intro f _; rfl
  | cons w l ih =>
    intro f hf
    have hf' : ContDiff ℝ ((1 + l.length : ℕ)) f := by
      convert hf using 2; simp [List.length_cons]; ring
    have hd : Differentiable ℝ (listDeriv l f) := (listDeriv_contDiff l hf').differentiable (by simp)
    funext x
    simp only [listDeriv]
    rw [ih (hf.of_le (by simp))]
    have h1 : HasLineDerivAt ℝ (listDeriv l f) (lineDeriv ℝ (listDeriv l f) x w) x w :=
      (hd x).lineDifferentiableAt.hasLineDerivAt
    have h2 : HasLineDerivAt ℝ (fun y => listDeriv l f (y + h • v))
        (lineDeriv ℝ (listDeriv l f) (x + h • v) w) x w := by
      have := (hd (x + h • v)).lineDifferentiableAt (v := w) |>.hasLineDerivAt
      unfold HasLineDerivAt at this ⊢
      have e : (fun t : ℝ => listDeriv l f (x + t • w + h • v)) =
          fun t : ℝ => listDeriv l f (x + h • v + t • w) := by
        funext t; congr 1; abel
      rw [e]; exact this
    have h3 : HasLineDerivAt ℝ (quot h v (listDeriv l f))
        (h⁻¹ • (lineDeriv ℝ (listDeriv l f) (x + h • v) w - lineDeriv ℝ (listDeriv l f) x w)) x w := by
      unfold HasLineDerivAt at h1 h2 ⊢
      exact (h2.sub h1).const_smul h⁻¹
    exact h3.lineDeriv

/-- Mean value step: a difference quotient is as close to `c` as the derivative on the segment is. -/
lemma quot_close {G : E → H} (hG : Differentiable ℝ G) {h : ℝ} (hh : 0 < h) (v z : E) (c : H) (δ : ℝ)
    (hc : ∀ s ∈ Icc (0:ℝ) h, ‖lineDeriv ℝ G (z + s • v) v - c‖ ≤ δ) : ‖quot h v G z - c‖ ≤ δ := by
  have key := norm_image_sub_le_of_norm_deriv_le_segment' (f := fun s : ℝ => G (z + s • v) - s • c)
    (f' := fun s => lineDeriv ℝ G (z + s • v) v - c) (C := δ) (a := 0) (b := h) (by
      intro s _
      have h1 : HasDerivAt (fun s : ℝ => G (z + s • v)) (lineDeriv ℝ G (z + s • v) v) s := by
        have h0 := (hG (z + s • v)).lineDifferentiableAt (v := v) |>.hasLineDerivAt
        unfold HasLineDerivAt at h0
        have h0' : HasDerivAt (fun t : ℝ => G (z + s • v + t • v)) (lineDeriv ℝ G (z + s • v) v) (s - s) := by
          simpa using h0
        have := h0'.comp_sub_const s s
        convert this using 2 with t
        rw [add_assoc, ← add_smul]; congr 2; ring_nf
      have h2 : HasDerivAt (fun s : ℝ => s • c) c s := by simpa using (hasDerivAt_id s).smul_const c
      exact (h1.sub h2).hasDerivWithinAt) (fun s hs => hc s ⟨hs.1, hs.2.le⟩) h ⟨hh.le, le_rfl⟩
  have e : quot h v G z - c = h⁻¹ • ((G (z + h • v) - h • c) - (G (z + (0:ℝ) • v) - (0:ℝ) • c)) := by
    simp only [quot, zero_smul, add_zero, sub_zero]
    rw [show G (z + h • v) - h • c - G z = (G (z + h • v) - G z) - h • c by abel,
      smul_sub h⁻¹ (G (z + h • v) - G z) (h • c), smul_smul,
      inv_mul_cancel₀ hh.ne', one_smul]
  rw [e, norm_smul, Real.norm_of_nonneg (inv_nonneg.2 hh.le)]
  calc h⁻¹ * _ ≤ h⁻¹ * (δ * (h - 0)) := mul_le_mul_of_nonneg_left key (inv_nonneg.2 hh.le)
    _ = δ := by field_simp; ring_nf

/-- Step 2 of the proof: an iterated difference quotient is an average of the derivative nearby. -/
lemma listQuot_close (l : List E) {h : ℝ} (hh : 0 < h) (c : H) (δ : ℝ) : ∀ {f : E → H} (y : E),
    ContDiff ℝ l.length f →
    (∀ z, ‖z - y‖ ≤ h * (l.map norm).sum → ‖listDeriv l f z - c‖ ≤ δ) → ‖listQuot h l f y - c‖ ≤ δ := by
  induction l with
  | nil => intro f y _ hc; simpa [listQuot, listDeriv] using hc y (by simp)
  | cons v l ih =>
    intro f y hf hc
    have hf1 : ContDiff ℝ ((1 + l.length : ℕ)) f := by
      convert hf using 2; simp [List.length_cons]; ring
    have hf0 : ContDiff ℝ l.length f := hf.of_le (by simp)
    refine ih y (quot_contDiff hf0 h v) fun z hz => ?_
    rw [listDeriv_quot l h v hf0]
    refine quot_close ((listDeriv_contDiff l hf1).differentiable (by simp)) hh v z c δ fun s hs => ?_
    refine hc (z + s • v) ?_
    calc ‖z + s • v - y‖ = ‖(z - y) + s • v‖ := by congr 1; abel
      _ ≤ ‖z - y‖ + ‖s • v‖ := norm_add_le _ _
      _ ≤ h * (l.map norm).sum + h * ‖v‖ := by
        rw [norm_smul, Real.norm_of_nonneg hs.1]
        exact add_le_add hz (mul_le_mul_of_nonneg_right hs.2 (norm_nonneg v))
      _ = h * ((v :: l).map norm).sum := by simp; ring

lemma listQuot_tendsto (l : List E) {f : E → H} (hf : ContDiff ℝ l.length f) (y : E) :
    Tendsto (fun h : ℝ => listQuot h l f y) (𝓝[>] 0) (𝓝 (listDeriv l f y)) := by
  have hcont : Continuous (listDeriv l f) := (listDeriv_contDiff (n := 0) l (by simpa using hf)).continuous
  rw [Metric.tendsto_nhds]
  intro ε hε
  obtain ⟨r, hr, hball⟩ := Metric.continuous_iff.1 hcont y (ε / 2) (by positivity)
  have hS : 0 ≤ (l.map norm).sum := List.sum_nonneg (by simp)
  have hpos : 0 < r / ((l.map norm).sum + 1) := by positivity
  filter_upwards [Ioo_mem_nhdsGT hpos] with h hh
  rw [dist_eq_norm]
  refine lt_of_le_of_lt (listQuot_close l hh.1 _ (ε / 2) y hf fun z hz => ?_) (by linarith)
  rw [← dist_eq_norm]
  refine (hball z ?_).le
  rw [dist_eq_norm]
  have : h * ((l.map norm).sum + 1) < r := (lt_div_iff₀ (by positivity)).1 hh.2
  nlinarith [hh.1]

/-- Step 3 of the proof: the points an iterated difference quotient uses. -/
lemma listQuot_mem_span (h : ℝ) (l : List E) : ∀ (f : E → H) (y : E) (S : Set E),
    (∀ l' : List E, l'.Sublist l → y + h • l'.sum ∈ S) →
    listQuot h l f y ∈ Submodule.span ℝ (f '' S) := by
  induction l with
  | nil =>
    intro f y S hS
    exact Submodule.subset_span ⟨y, by simpa using hS [] (List.Sublist.refl _), rfl⟩
  | cons v l ih =>
    intro f y S hS
    have h1 := ih (quot h v f) y {z | z ∈ S ∧ z + h • v ∈ S} fun l' hl' =>
      ⟨hS l' (hl'.cons v), by
        have := hS (v :: l') (hl'.cons_cons v)
        rw [List.sum_cons, smul_add] at this
        convert this using 1; abel⟩
    refine (Submodule.span_le.2 ?_) h1
    rintro _ ⟨z, ⟨hz1, hz2⟩, rfl⟩
    exact Submodule.smul_mem _ _ (Submodule.sub_mem _ (Submodule.subset_span ⟨_, hz2, rfl⟩)
      (Submodule.subset_span ⟨_, hz1, rfl⟩))

lemma length_dirs {m : ℕ} (V : Fin m → E) (α : Fin m → ℕ) : (dirs V α).length = ∑ i, α i := by
  simp [dirs, List.length_flatMap, Fin.sum_univ_def]

lemma sum_map_eq {m : ℕ} (V : Fin m → E) (k : List (Fin m)) : (k.map V).sum = ∑ i, k.count i • V i := by
  induction k with
  | nil => simp
  | cons a k ih =>
    simp only [List.map_cons, List.sum_cons, ih, List.count_cons, add_smul, Finset.sum_add_distrib]
    rw [add_comm]
    congr 1
    simp

/-- Part of the directions of `α` add up to a grid point `β ≤ α`. -/
lemma sublist_dirs {m : ℕ} (V : Fin m → E) (α : Fin m → ℕ) {l' : List E} (h : l'.Sublist (dirs V α)) :
    ∃ β : Fin m → ℕ, β ≤ α ∧ l'.sum = ∑ i, β i • V i := by
  obtain ⟨k, hk, rfl⟩ := List.sublist_map_iff.1 h
  refine ⟨fun i => k.count i, fun i => ?_, sum_map_eq V k⟩
  refine (hk.count_le i).trans (le_of_eq ?_)
  rw [List.count_flatMap, ← Fin.sum_univ_def]
  simp [List.count_replicate]

/-- The plain points: a small grid `x j + h β`, `β ∈ A`, at every `x j`. -/
noncomputable def clumps {m n : ℕ} (V : Fin n → Fin m → E) (A : Fin n → Finset (Fin m → ℕ)) (x : Fin n → E) (h : ℝ) : Finset E := by
  classical exact Finset.univ.biUnion fun j => (A j).image fun β => x j + h • ∑ i, β i • V j i

lemma card_clumps {m n : ℕ} (V : Fin n → Fin m → E) (A : Fin n → Finset (Fin m → ℕ)) (x : Fin n → E) (h : ℝ) :
    (clumps V A x h).card ≤ ∑ j, (A j).card := by
  classical
  unfold clumps
  exact Finset.card_biUnion_le.trans (Finset.sum_le_sum fun j _ => Finset.card_image_le)

/-- What a design observes: the derivatives `α ∈ A` at every point `x j`. -/
def jets {m n : ℕ} (φ : E → H) (V : Fin n → Fin m → E) (A : Fin n → Finset (Fin m → ℕ)) (x : Fin n → E) : Set H :=
  {w | ∃ j, ∃ α ∈ A j, w = mixedDeriv (V j) α φ (x j)}

/-- Step 1 of the proof: every combination of derivatives is a limit of combinations of plain observations. -/
lemma exists_tendsto {m n p : ℕ} {φ : E → H} (hφ : ContDiff ℝ p φ) (V : Fin n → Fin m → E) (A : Fin n → Finset (Fin m → ℕ))
    (hA : ∀ j, IsLowerSet (A j : Set (Fin m → ℕ))) (hp : ∀ j, ∀ α ∈ A j, ∑ i, α i ≤ p) (x : Fin n → E) {w : H}
    (hw : w ∈ Submodule.span ℝ (jets φ V A x)) :
    ∃ W : ℝ → H, (∀ h, W h ∈ Submodule.span ℝ (φ '' (clumps V A x h : Set E))) ∧
      Tendsto W (𝓝[>] 0) (𝓝 w) := by
  classical
  induction hw using Submodule.span_induction with
  | mem w hw =>
    obtain ⟨j, α, hα, rfl⟩ := hw
    refine ⟨fun h => listQuot h (dirs (V j) α) φ (x j), fun h => ?_, ?_⟩
    · refine listQuot_mem_span h _ φ (x j) _ fun l' hl' => ?_
      obtain ⟨β, hβ, hs⟩ := sublist_dirs (V j) α hl'
      rw [hs]
      exact Finset.mem_coe.2 (Finset.mem_biUnion.2 ⟨j, Finset.mem_univ j, Finset.mem_image_of_mem _ (hA j hβ hα)⟩)
    · refine listQuot_tendsto _ (hφ.of_le ?_) _
      rw [length_dirs]
      exact_mod_cast hp j α hα
  | zero => exact ⟨fun _ => 0, fun _ => Submodule.zero_mem _, tendsto_const_nhds⟩
  | add a b _ _ iha ihb =>
    obtain ⟨Wa, ha, ta⟩ := iha
    obtain ⟨Wb, hb, tb⟩ := ihb
    exact ⟨fun h => Wa h + Wb h, fun h => Submodule.add_mem _ (ha h) (hb h), ta.add tb⟩
  | smul c a _ iha =>
    obtain ⟨Wa, ha, ta⟩ := iha
    exact ⟨fun h => c • Wa h, fun h => Submodule.smul_mem _ c (ha h), ta.const_smul c⟩

/-- **The ceiling.** `n` points that each carry a set `A` of derivatives (with every derivative, all lower ones,
hence the value) are worth at most `n * |A|` plain points: some design of that many plain points does as well, up to
any `ε > 0`, for every target in a compact set at once. -/
theorem ceiling_aux {m n p : ℕ} {φ : E → H} (hφ : ContDiff ℝ p φ) (V : Fin n → Fin m → E) (A : Fin n → Finset (Fin m → ℕ))
    (hA : ∀ j, IsLowerSet (A j : Set (Fin m → ℕ))) (hp : ∀ j, ∀ α ∈ A j, ∑ i, α i ≤ p) (x : Fin n → E)
    {K : Set H} (hK : IsCompact K) {ε : ℝ} (hε : 0 < ε) :
    ∃ P : Finset E, P.card ≤ ∑ j, (A j).card ∧ ∀ u ∈ K,
      infDist u (Submodule.span ℝ (φ '' (P : Set E)) : Set H) ≤
        infDist u (Submodule.span ℝ (jets φ V A x) : Set H) + ε := by
  have hpt : ∀ u : H, ∀ᶠ h in 𝓝[>] (0:ℝ),
      infDist u (Submodule.span ℝ (φ '' (clumps V A x h : Set E)) : Set H) <
        infDist u (Submodule.span ℝ (jets φ V A x) : Set H) + ε / 3 := by
    intro u
    obtain ⟨w, hw, hd⟩ := (infDist_lt_iff (Submodule.nonempty (Submodule.span ℝ (jets φ V A x)))).1
      (show infDist u (Submodule.span ℝ (jets φ V A x) : Set H) <
        infDist u (Submodule.span ℝ (jets φ V A x) : Set H) + ε / 3 by linarith)
    obtain ⟨W, hW, ht⟩ := exists_tendsto hφ V A hA hp x hw
    filter_upwards [(tendsto_const_nhds.dist ht).eventually_lt_const hd] with h hh
    exact (infDist_le_dist_of_mem (hW h)).trans_lt hh
  obtain ⟨t, _, htf, hcov⟩ := hK.finite_cover_balls (show 0 < ε / 3 by positivity)
  obtain ⟨h, hh⟩ := ((eventually_all_finite htf).2 fun u _ => hpt u).exists
  refine ⟨clumps V A x h, card_clumps V A x h, fun u hu => ?_⟩
  obtain ⟨u₀, hu₀, hball⟩ := mem_iUnion₂.1 (hcov hu)
  have h1 := infDist_le_infDist_add_dist (x := u) (y := u₀)
    (s := (Submodule.span ℝ (φ '' (clumps V A x h : Set E)) : Set H))
  have h2 := infDist_le_infDist_add_dist (x := u₀) (y := u) (s := (Submodule.span ℝ (jets φ V A x) : Set H))
  have h3 := hh u₀ hu₀
  rw [mem_ball] at hball
  rw [dist_comm u₀ u] at h2
  linarith

end DerivativeWorth
