import DerivativeWorth.Helpers

/-! Step 2 for any derivatives, and the general theorem: every number is worth one plain point. -/

open Metric Filter Topology Set Asymptotics Module

namespace DerivativeWorth

variable {d n : ℕ} {κ : Type*} [Fintype κ]

/-- Each point observes the derivatives along the coordinate lists `L a`, `a : κ`. Points `x` that determine every polynomial of degree at most `m`. -/
def SeesL (L : κ → List (Fin d)) (m : ℕ) (x : Fin n → Fin d → ℝ) : Prop :=
  ∀ P : MvPolynomial (Fin d) ℝ, P.totalDegree ≤ m →
    (∀ j a, listDeriv ((L a).map ax) (fun y : Fin d → ℝ => MvPolynomial.eval y P) (x j) = 0) → P = 0

/-- What the design observes. -/
def dataL {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H] (L : κ → List (Fin d)) (φ : (Fin d → ℝ) → H) (y : Fin n → Fin d → ℝ) : Set H :=
  {w | ∃ j a, w = listDeriv ((L a).map ax) φ (y j)}

lemma listDeriv_eval (P : MvPolynomial (Fin d) ℝ) (r : List (Fin d)) :
    listDeriv (r.map ax) (fun y : Fin d → ℝ => MvPolynomial.eval y P) = fun y => MvPolynomial.eval y (r.foldr (fun i q => MvPolynomial.pderiv i q) P) := by
  have := listDeriv_shapes (H := ℝ) (Finset.univ : Finset (Fin 1)) (fun _ => P) (fun _ => (1:ℝ)) r
  simpa using this

lemma foldr_linear (r : List (Fin d)) : ∃ T : MvPolynomial (Fin d) ℝ →ₗ[ℝ] MvPolynomial (Fin d) ℝ, ∀ P, T P = r.foldr (fun i q => MvPolynomial.pderiv i q) P := by
  induction r with
  | nil => exact ⟨LinearMap.id, fun P => rfl⟩
  | cons i r ih =>
    obtain ⟨T, hT⟩ := ih
    exact ⟨(MvPolynomial.pderiv i : Derivation ℝ _ _).toLinearMap ∘ₗ T, fun P => by simp [hT]⟩

lemma exists_weightsL {L : κ → List (Fin d)} {m : ℕ} {x : Fin n → Fin d → ℝ} (hx : SeesL L m x) :
    ∃ w : Fin n × κ → (Fin d → ℝ) → ℝ, (∀ a, Continuous (w a)) ∧
      ∀ P : MvPolynomial (Fin d) ℝ, P.totalDegree ≤ m → ∀ y, MvPolynomial.eval y P =
        ∑ q, listDeriv ((L q.2).map ax) (fun y : Fin d → ℝ => MvPolynomial.eval y P) (x q.1) * w q y := by
  classical
  choose T hT using fun a => foldr_linear (L a)
  let ev : Fin n × κ → MvPolynomial.restrictTotalDegree (Fin d) ℝ m →ₗ[ℝ] ℝ := fun q =>
    (MvPolynomial.aeval (x q.1)).toLinearMap ∘ₗ T q.2 ∘ₗ Submodule.subtype _
  have hev : ∀ q P, ev q P = listDeriv ((L q.2).map ax) (fun y : Fin d → ℝ => MvPolynomial.eval y P.1) (x q.1) := fun q P => by
    rw [listDeriv_eval]; simp [ev, hT, MvPolynomial.aeval_eq_eval]
  have hker : LinearMap.ker (LinearMap.pi ev) = ⊥ := by
    rw [LinearMap.ker_eq_bot']
    intro P hP
    refine Subtype.ext (hx P.1 ((MvPolynomial.mem_restrictTotalDegree _ _ _).1 P.2) fun j a => ?_)
    rw [← hev (j, a)]; exact congrFun hP (j, a)
  obtain ⟨S, hS⟩ := LinearMap.exists_leftInverse_of_injective _ hker
  refine ⟨fun a y => MvPolynomial.eval y (S fun b => if a = b then 1 else 0).1, fun a => MvPolynomial.continuous_eval _, ?_⟩
  intro P hP y
  set P' : MvPolynomial.restrictTotalDegree (Fin d) ℝ m := ⟨P, (MvPolynomial.mem_restrictTotalDegree _ _ _).2 hP⟩ with hP'
  have h1 : S (LinearMap.pi ev P') = P' := by simpa using congrArg (fun f => f P') hS
  have h2 := LinearMap.pi_apply_eq_sum_univ S (LinearMap.pi ev P')
  rw [h1] at h2
  have h3 := congrArg (fun Q : MvPolynomial.restrictTotalDegree (Fin d) ℝ m => MvPolynomial.eval y Q.1) h2
  push_cast at h3
  simp only [map_sum, MvPolynomial.smul_eval, LinearMap.pi_apply, hev] at h3
  exact h3

section
variable {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]

/-- Remainder of a derivative along `r`, scaled by `t ^ |r|`. -/
lemma remainderL {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ) (m : ℕ) (r : List (Fin d)) (z : Fin d → ℝ) :
    (fun t : ℝ => t ^ r.length • listDeriv (r.map ax) (fun y => φ y - tayPoly m φ y) (t • z)) =O[𝓝[>] 0] fun t : ℝ => t ^ (m + 1) := by
  have hg : ∀ k : ℕ, ContDiff ℝ k fun y => φ y - tayPoly m φ y := fun k => (hφ k).sub (contDiff_tayPoly m φ)
  have hgr : ∀ k : ℕ, ContDiff ℝ k (listDeriv (r.map ax) fun y => φ y - tayPoly m φ y) := fun k => listDeriv_contDiff _ (hg _)
  have htend : Tendsto (fun t : ℝ => t • z) (𝓝[>] 0) (𝓝 0) := by
    have : Tendsto (fun t : ℝ => t • z) (𝓝 0) (𝓝 ((0:ℝ) • z)) := (continuous_id.smul continuous_const).tendsto 0
    rw [zero_smul] at this; exact this.mono_left nhdsWithin_le_nhds
  have hpos : ∀ᶠ t : ℝ in 𝓝[>] 0, 0 < t ∧ t < 1 := by
    filter_upwards [Ioo_mem_nhdsGT (show (0:ℝ) < 1 by norm_num)] with t ht using ht
  have h1 := (isBigO_of_flat (m + 1 - r.length) (hgr _) fun s hs => by
    rw [← listDeriv_append, ← List.map_append]
    exact flat_remainder (hφ _) _ (by rw [List.length_append]; omega)).comp_tendsto htend
  obtain ⟨C, hC⟩ := h1.bound
  refine IsBigO.of_bound (|C| * ‖z‖ ^ (m + 1 - r.length)) ?_
  filter_upwards [hC, hpos] with t ht ⟨h0, hlt⟩
  have hz : ‖‖t • z‖ ^ (m + 1 - r.length)‖ = t ^ (m + 1 - r.length) * ‖z‖ ^ (m + 1 - r.length) := by
    rw [norm_pow, norm_norm, norm_smul, Real.norm_of_nonneg h0.le, mul_pow]
  simp only [Function.comp] at ht
  rw [hz] at ht
  rw [norm_smul, Real.norm_of_nonneg (by positivity : (0:ℝ) ≤ t ^ r.length), Real.norm_of_nonneg (by positivity : (0:ℝ) ≤ t ^ (m + 1))]
  calc t ^ r.length * _ ≤ t ^ r.length * (|C| * (t ^ (m + 1 - r.length) * ‖z‖ ^ (m + 1 - r.length))) :=
        mul_le_mul_of_nonneg_left (ht.trans (mul_le_mul_of_nonneg_right (le_abs_self C) (by positivity))) (by positivity)
    _ = |C| * ‖z‖ ^ (m + 1 - r.length) * t ^ (r.length + (m + 1 - r.length)) := by rw [pow_add]; ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (pow_le_pow_of_le_one h0.le hlt.le (by omega)) (by positivity)

/-- **Step 2 for any derivatives.** -/
theorem data_error_le {L : κ → List (Fin d)} {m : ℕ} {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ) {x : Fin n → Fin d → ℝ}
    (hx : SeesL L m x) {K : Set (Fin d → ℝ)} (hK : IsCompact K) : ∃ C t₀ : ℝ, 0 < t₀ ∧ ∀ t, 0 < t → t < t₀ → ∀ y ∈ K,
      infDist (φ (t • y)) (Submodule.span ℝ (dataL L φ fun j => t • x j) : Set H) ≤ C * t ^ (m + 1) := by
  classical
  obtain ⟨w, hwc, hw⟩ := exists_weightsL hx
  obtain ⟨C₀, ρ, hC₀, hρ, hval, -⟩ := remainder (m := m) (hφ (m + 1))
  obtain ⟨M0, hM0⟩ := hK.isBounded.exists_norm_le
  set M : ℝ := |M0| + 1 with hM
  have hMpos : 0 < M := by positivity
  choose W hW using fun a => hK.exists_bound_of_continuousOn (hwc a).continuousOn
  choose B hB using fun q : Fin n × κ => (remainderL hφ m (L q.2) (x q.1)).bound
  obtain ⟨t₁, ht₁, hball⟩ : ∃ t₁ : ℝ, 0 < t₁ ∧ ∀ t : ℝ, 0 < t → t < t₁ → ∀ q : Fin n × κ,
      ‖t ^ (L q.2).length • listDeriv ((L q.2).map ax) (fun y => φ y - tayPoly m φ y) (t • x q.1)‖ ≤ B q * ‖t ^ (m + 1)‖ := by
    have := mem_nhdsGT_iff_exists_Ioo_subset.1 (eventually_all.2 hB)
    obtain ⟨u, hu, hsub⟩ := this
    exact ⟨u, hu, fun t h0 h1 q => hsub ⟨h0, h1⟩ q⟩
  refine ⟨C₀ * M ^ (m + 1) + ∑ q, |W q| * |B q|, min t₁ (ρ / M), by positivity, fun t ht htt y hy => ?_⟩
  have htM : t * M < ρ := (lt_div_iff₀ hMpos).1 (htt.trans_le (min_le_right _ _))
  have hyM : ‖t • y‖ ≤ t * M := by
    rw [norm_smul, Real.norm_of_nonneg ht.le]
    exact mul_le_mul_of_nonneg_left (by linarith [hM0 y hy, le_abs_self M0]) ht.le
  have hv : ‖φ (t • y) - tayPoly m φ (t • y)‖ ≤ C₀ * M ^ (m + 1) * t ^ (m + 1) := by
    refine (hval _ (hyM.trans_lt htM)).trans ?_
    calc C₀ * ‖t • y‖ ^ (m + 1) ≤ C₀ * (t * M) ^ (m + 1) := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hyM _) hC₀
      _ = _ := by rw [mul_pow]; ring
  have hrep : tayPoly m φ (t • y) = ∑ q : Fin n × κ, w q y • (t ^ (L q.2).length • listDeriv ((L q.2).map ax) (tayPoly m φ) (t • x q.1)) := by
    have hl : ∀ (r : List (Fin d)) z, listDeriv (r.map ax) (tayPoly m φ) z =
        ∑ α ∈ shapes d m, listDeriv (r.map ax) (fun y : Fin d → ℝ => MvPolynomial.eval y (mono 1 α)) z • mixedDeriv ax α φ 0 := fun r z => by
      have := congrFun (listDeriv_shapes (shapes d m) (fun α => mono 1 α) (fun α => mixedDeriv ax α φ 0) r) z
      simp only [listDeriv_eval]
      exact this
    simp only [hl, Finset.smul_sum, smul_smul]
    rw [Finset.sum_comm]
    unfold tayPoly
    refine Finset.sum_congr rfl fun α hα => ?_
    rw [← Finset.sum_smul]
    congr 1
    rw [← eval_mono t, hw (mono t α) (totalDegree_mono t hα) y]
    refine Finset.sum_congr rfl fun q _ => ?_
    have h1 : (fun y : Fin d → ℝ => MvPolynomial.eval y (mono t α)) = fun y => (fun z : Fin d → ℝ => MvPolynomial.eval z (mono 1 α)) (t • y) := by
      funext y; exact eval_mono t α y
    have h2 := congrFun (listDeriv_comp_smul t ((L q.2).map ax) (fun z : Fin d → ℝ => MvPolynomial.eval z (mono 1 α)) ((contDiff_eval _).of_le le_top)) (x q.1)
    rw [h1, h2, List.length_map]; ring
  set v : H := ∑ q : Fin n × κ, w q y • (t ^ (L q.2).length • listDeriv ((L q.2).map ax) φ (t • x q.1)) with hvdef
  have hvmem : v ∈ Submodule.span ℝ (dataL L φ fun j => t • x j) :=
    Submodule.sum_mem _ fun q _ => Submodule.smul_mem _ _ (Submodule.smul_mem _ _ (Submodule.subset_span ⟨q.1, q.2, rfl⟩))
  refine (infDist_le_dist_of_mem hvmem).trans ?_
  have e : φ (t • y) - v = (φ (t • y) - tayPoly m φ (t • y)) -
      ∑ q : Fin n × κ, w q y • (t ^ (L q.2).length • listDeriv ((L q.2).map ax) (fun y => φ y - tayPoly m φ y) (t • x q.1)) := by
    have hsub : ∀ q : Fin n × κ, listDeriv ((L q.2).map ax) (fun y => φ y - tayPoly m φ y) (t • x q.1) =
        listDeriv ((L q.2).map ax) φ (t • x q.1) - listDeriv ((L q.2).map ax) (tayPoly m φ) (t • x q.1) := fun q =>
      congrFun (listDeriv_sub _ (hφ _) (contDiff_tayPoly m φ)) _
    simp only [hsub, smul_sub, Finset.sum_sub_distrib, ← hrep, ← hvdef]
    abel
  rw [dist_eq_norm, e]
  calc _ ≤ C₀ * M ^ (m + 1) * t ^ (m + 1) + ∑ q, |W q| * |B q| * t ^ (m + 1) := by
        refine (norm_sub_le _ _).trans (add_le_add hv ((norm_sum_le _ _).trans (Finset.sum_le_sum fun q _ => ?_)))
        rw [norm_smul, mul_assoc]
        refine mul_le_mul ((hW q y hy).trans (le_abs_self _)) ((hball t ht (htt.trans_le (min_le_left _ _)) q).trans ?_) (norm_nonneg _) (abs_nonneg _)
        rw [Real.norm_of_nonneg (by positivity)]
        exact mul_le_mul_of_nonneg_right (le_abs_self _) (by positivity)
    _ = _ := by rw [add_mul, Finset.sum_mul]

end

end DerivativeWorth
