import DerivativeWorth.Polynomials
import DerivativeWorth.Directions

/-! Derivatives along any lists of directions: as polynomials, as remainders, and the error of a design that decides every polynomial of degree at most `m`. -/

open Metric Filter Topology Set Asymptotics Module

namespace DerivativeWorth

variable {d : ℕ}

/-- `v · ∇P`. -/
noncomputable def slopeP (v : Fin d → ℝ) (P : MvPolynomial (Fin d) ℝ) : MvPolynomial (Fin d) ℝ := ∑ i, MvPolynomial.C (v i) * MvPolynomial.pderiv i P

/-- The derivative of a polynomial along a list of directions. -/
noncomputable def listP : List (Fin d → ℝ) → MvPolynomial (Fin d) ℝ → MvPolynomial (Fin d) ℝ
  | [], P => P
  | v :: l, P => slopeP v (listP l P)

lemma lineDeriv_expand {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H] {f : (Fin d → ℝ) → H} (hf : Differentiable ℝ f) (x v : Fin d → ℝ) :
    lineDeriv ℝ f x v = ∑ i, v i • lineDeriv ℝ f x (ax i) := by
  have hu : v = ∑ i, v i • ax i := by funext j; simp [ax, Finset.sum_apply, Pi.single_apply]
  rw [(hf x).lineDeriv_eq_fderiv]
  conv_lhs => rw [hu]
  simp only [map_sum, map_smul]
  exact Finset.sum_congr rfl fun i _ => by rw [(hf x).lineDeriv_eq_fderiv]

lemma listDeriv_listP (l : List (Fin d → ℝ)) (P : MvPolynomial (Fin d) ℝ) :
    listDeriv l (fun y : Fin d → ℝ => MvPolynomial.eval y P) = fun y => MvPolynomial.eval y (listP l P) := by
  induction l with
  | nil => rfl
  | cons v l ih =>
    funext y
    simp only [listDeriv, listP]
    rw [ih, lineDeriv_expand ((contDiff_eval _).differentiable (by simp))]
    simp only [slopeP, map_sum, map_mul, MvPolynomial.eval_C, smul_eq_mul]
    exact Finset.sum_congr rfl fun i _ => by rw [(hasLineDerivAt_eval _ y i).lineDeriv]

lemma listP_add (l : List (Fin d → ℝ)) (P Q : MvPolynomial (Fin d) ℝ) : listP l (P + Q) = listP l P + listP l Q := by
  induction l with
  | nil => rfl
  | cons v l ih => simp only [listP, ih, slopeP, map_add, mul_add, Finset.sum_add_distrib]

lemma listP_smul (l : List (Fin d → ℝ)) (c : ℝ) (P : MvPolynomial (Fin d) ℝ) : listP l (c • P) = c • listP l P := by
  induction l with
  | nil => rfl
  | cons v l ih => simp only [listP, ih, slopeP, Derivation.map_smul, Finset.smul_sum, mul_smul_comm]

/-- `listP l` as a linear map. -/
noncomputable def listPL (l : List (Fin d → ℝ)) : MvPolynomial (Fin d) ℝ →ₗ[ℝ] MvPolynomial (Fin d) ℝ where
  toFun := listP l
  map_add' := listP_add l
  map_smul' := listP_smul l

section
variable {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]

lemma listDeriv_sum_shapes {ι : Type*} (S : Finset ι) (p : ι → MvPolynomial (Fin d) ℝ) (u : ι → H) (l : List (Fin d → ℝ)) :
    listDeriv l (fun y : Fin d → ℝ => ∑ a ∈ S, MvPolynomial.eval y (p a) • u a) = fun y => ∑ a ∈ S, MvPolynomial.eval y (listP l (p a)) • u a := by
  induction l with
  | nil => rfl
  | cons v l ih =>
    funext y
    simp only [listDeriv, listP]
    rw [ih, lineDeriv_expand (Differentiable.fun_sum fun a _ => ((contDiff_eval _).differentiable (by simp)).smul_const _)]
    have : ∀ i, lineDeriv ℝ (fun y : Fin d → ℝ => ∑ a ∈ S, MvPolynomial.eval y (listP l (p a)) • u a) y (ax i) =
        ∑ a ∈ S, MvPolynomial.eval y (MvPolynomial.pderiv i (listP l (p a))) • u a := fun i => by
      have h : HasLineDerivAt ℝ (fun y : Fin d → ℝ => ∑ a ∈ S, MvPolynomial.eval y (listP l (p a)) • u a)
          (∑ a ∈ S, MvPolynomial.eval y (MvPolynomial.pderiv i (listP l (p a))) • u a) y (ax i) := by
        unfold HasLineDerivAt
        exact HasDerivAt.fun_sum fun a _ => (hasLineDerivAt_eval _ y i).smul_const (u a)
      exact h.lineDeriv
    simp only [this, Finset.smul_sum, smul_smul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => ?_
    simp only [slopeP, map_sum, map_mul, MvPolynomial.eval_C, Finset.sum_smul]

/-- If the derivatives along the inputs vanish at `x`, so do those along any directions. -/
lemma listDeriv_zero_of_ax {g : (Fin d → ℝ) → H} {x : Fin d → ℝ} {k : ℕ} (hg : ContDiff ℝ k g) :
    ∀ (l : List (Fin d → ℝ)) (r : List (Fin d)), r.length + l.length ≤ k →
      (∀ s : List (Fin d), s.length = r.length + l.length → listDeriv (s.map ax) g x = 0) → listDeriv (r.map ax ++ l) g x = 0 := by
  intro l
  induction l with
  | nil => intro r _ h; simpa using h r (by simp)
  | cons v l ih =>
    intro r hk h
    have hlen : (r.map (ax (d := d)) ++ v :: l).length = r.length + (l.length + 1) := by simp
    have hp : (r.map (ax (d := d)) ++ v :: l).Perm (v :: (r.map ax ++ l)) := List.perm_middle
    rw [listDeriv_perm hp (hg.of_le (by rw [hlen]; exact_mod_cast hk))]
    simp only [listDeriv]
    have hd : Differentiable ℝ (listDeriv (r.map (ax (d := d)) ++ l) g) :=
      (listDeriv_contDiff (n := 1) _ (hg.of_le (by
        have : 1 + (r.map (ax (d := d)) ++ l).length ≤ k := by simp only [List.length_append, List.length_map, List.length_cons] at hk ⊢; omega
        exact_mod_cast this))).differentiable (by simp)
    rw [lineDeriv_expand hd]
    refine Finset.sum_eq_zero fun i _ => ?_
    have := ih (i :: r) (by simp only [List.length_cons] at hk ⊢; omega) fun s hs => h s (by simp only [List.length_cons] at hs ⊢; omega)
    simp only [List.map_cons, List.cons_append, listDeriv] at this
    rw [this, smul_zero]

/-- Remainder of a derivative along any list, scaled by `t ^ |l|`. -/
lemma remainder_any {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ) (m : ℕ) (l : List (Fin d → ℝ)) (z : Fin d → ℝ) :
    (fun t : ℝ => t ^ l.length • listDeriv l (fun y => φ y - tayPoly m φ y) (t • z)) =O[𝓝[>] 0] fun t : ℝ => t ^ (m + 1) := by
  have hg : ∀ k : ℕ, ContDiff ℝ k fun y => φ y - tayPoly m φ y := fun k => (hφ k).sub (contDiff_tayPoly m φ)
  have hgr : ∀ k : ℕ, ContDiff ℝ k (listDeriv l fun y => φ y - tayPoly m φ y) := fun k => listDeriv_contDiff _ (hg _)
  have htend : Tendsto (fun t : ℝ => t • z) (𝓝[>] 0) (𝓝 0) := by
    have : Tendsto (fun t : ℝ => t • z) (𝓝 0) (𝓝 ((0:ℝ) • z)) := (continuous_id.smul continuous_const).tendsto 0
    rw [zero_smul] at this; exact this.mono_left nhdsWithin_le_nhds
  have hpos : ∀ᶠ t : ℝ in 𝓝[>] 0, 0 < t ∧ t < 1 := by
    filter_upwards [Ioo_mem_nhdsGT (show (0:ℝ) < 1 by norm_num)] with t ht using ht
  have h1 := (isBigO_of_flat (m + 1 - l.length) (hgr _) fun s hs => by
    rw [← listDeriv_append]
    exact listDeriv_zero_of_ax (hg (s.length + l.length)) l s le_rfl fun u hu => flat_remainder (hφ _) _ (by omega)).comp_tendsto htend
  obtain ⟨C, hC⟩ := h1.bound
  refine IsBigO.of_bound (|C| * ‖z‖ ^ (m + 1 - l.length)) ?_
  filter_upwards [hC, hpos] with t ht ⟨h0, hlt⟩
  have hz : ‖‖t • z‖ ^ (m + 1 - l.length)‖ = t ^ (m + 1 - l.length) * ‖z‖ ^ (m + 1 - l.length) := by
    rw [norm_pow, norm_norm, norm_smul, Real.norm_of_nonneg h0.le, mul_pow]
  simp only [Function.comp] at ht
  rw [hz] at ht
  rw [norm_smul, Real.norm_of_nonneg (by positivity : (0:ℝ) ≤ t ^ l.length), Real.norm_of_nonneg (by positivity : (0:ℝ) ≤ t ^ (m + 1))]
  calc t ^ l.length * _ ≤ t ^ l.length * (|C| * (t ^ (m + 1 - l.length) * ‖z‖ ^ (m + 1 - l.length))) :=
        mul_le_mul_of_nonneg_left (ht.trans (mul_le_mul_of_nonneg_right (le_abs_self C) (by positivity))) (by positivity)
    _ = |C| * ‖z‖ ^ (m + 1 - l.length) * t ^ (l.length + (m + 1 - l.length)) := by rw [pow_add]; ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (pow_le_pow_of_le_one h0.le hlt.le (by omega)) (by positivity)

/-- Numbers `q : ι`, each a derivative along its own list `l q` at its own place `z q`, that together decide every polynomial of degree at most `m`. -/
def Decides {ι : Type*} (l : ι → List (Fin d → ℝ)) (m : ℕ) (z : ι → Fin d → ℝ) : Prop :=
  ∀ P : MvPolynomial (Fin d) ℝ, P.totalDegree ≤ m → (∀ q, MvPolynomial.eval (z q) (listP (l q) P) = 0) → P = 0

/-- What they observe. -/
def dataAny {ι : Type*} (l : ι → List (Fin d → ℝ)) (φ : (Fin d → ℝ) → H) (z : ι → Fin d → ℝ) : Set H := {w | ∃ q, w = listDeriv (l q) φ (z q)}

lemma exists_weights_any {ι : Type*} [Fintype ι] {l : ι → List (Fin d → ℝ)} {m : ℕ} {z : ι → Fin d → ℝ} (hx : Decides l m z) :
    ∃ w : ι → (Fin d → ℝ) → ℝ, (∀ a, Continuous (w a)) ∧ ∀ P : MvPolynomial (Fin d) ℝ, P.totalDegree ≤ m → ∀ y, MvPolynomial.eval y P =
      ∑ q, MvPolynomial.eval (z q) (listP (l q) P) * w q y := by
  classical
  let ev : ι → MvPolynomial.restrictTotalDegree (Fin d) ℝ m →ₗ[ℝ] ℝ := fun q => (MvPolynomial.aeval (z q)).toLinearMap ∘ₗ listPL (l q) ∘ₗ Submodule.subtype _
  have hev : ∀ q P, ev q P = MvPolynomial.eval (z q) (listP (l q) P.1) := fun q P => by simp [ev, listPL, MvPolynomial.aeval_eq_eval]
  have hker : LinearMap.ker (LinearMap.pi ev) = ⊥ := by
    rw [LinearMap.ker_eq_bot']
    intro P hP
    refine Subtype.ext (hx P.1 ((MvPolynomial.mem_restrictTotalDegree _ _ _).1 P.2) fun q => ?_)
    rw [← hev q]; exact congrFun hP q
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

/-- **The error of a design that decides every polynomial of degree at most `m`**, whatever derivatives it observes. -/
theorem error_any_le {ι : Type*} [Fintype ι] {l : ι → List (Fin d → ℝ)} {m : ℕ} {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ) {x : ι → Fin d → ℝ}
    (hx : Decides l m x) {K : Set (Fin d → ℝ)} (hK : IsCompact K) : ∃ C t₀ : ℝ, 0 < t₀ ∧ ∀ t, 0 < t → t < t₀ → ∀ y ∈ K,
      infDist (φ (t • y)) (Submodule.span ℝ (dataAny l φ fun q => t • x q) : Set H) ≤ C * t ^ (m + 1) := by
  classical
  obtain ⟨w, hwc, hw⟩ := exists_weights_any hx
  obtain ⟨C₀, ρ, hC₀, hρ, hval, -⟩ := remainder (m := m) (hφ (m + 1))
  obtain ⟨M0, hM0⟩ := hK.isBounded.exists_norm_le
  set M : ℝ := |M0| + 1 with hM
  have hMpos : 0 < M := by positivity
  choose W hW using fun a => hK.exists_bound_of_continuousOn (hwc a).continuousOn
  choose B hB using fun q : ι => (remainder_any hφ m (l q) (x q)).bound
  obtain ⟨t₁, ht₁, hball⟩ : ∃ t₁ : ℝ, 0 < t₁ ∧ ∀ t : ℝ, 0 < t → t < t₁ → ∀ q : ι,
      ‖t ^ (l q).length • listDeriv (l q) (fun y => φ y - tayPoly m φ y) (t • x q)‖ ≤ B q * ‖t ^ (m + 1)‖ := by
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
  have hrep : tayPoly m φ (t • y) = ∑ q : ι, w q y • (t ^ (l q).length • listDeriv (l q) (tayPoly m φ) (t • x q)) := by
    have hl : ∀ (r : List (Fin d → ℝ)) z, listDeriv r (tayPoly m φ) z =
        ∑ α ∈ shapes d m, MvPolynomial.eval z (listP r (mono 1 α)) • mixedDeriv ax α φ 0 := fun r z =>
      congrFun (listDeriv_sum_shapes (shapes d m) (fun α => mono 1 α) (fun α => mixedDeriv ax α φ 0) r) z
    simp only [hl, Finset.smul_sum, smul_smul]
    rw [Finset.sum_comm]
    unfold tayPoly
    refine Finset.sum_congr rfl fun α hα => ?_
    rw [← Finset.sum_smul]
    congr 1
    rw [← eval_mono t, hw (mono t α) (totalDegree_mono t hα) y]
    refine Finset.sum_congr rfl fun q _ => ?_
    have h0 := congrFun (listDeriv_listP (l q) (mono t α)) (x q)
    have h1 : (fun y : Fin d → ℝ => MvPolynomial.eval y (mono t α)) = fun y => (fun z : Fin d → ℝ => MvPolynomial.eval z (mono 1 α)) (t • y) := by
      funext y; exact eval_mono t α y
    have h2 := congrFun (listDeriv_comp_smul t (l q) (fun z : Fin d → ℝ => MvPolynomial.eval z (mono 1 α)) ((contDiff_eval _).of_le le_top)) (x q)
    have h3 := congrFun (listDeriv_listP (l q) (mono 1 α)) (t • x q)
    beta_reduce at h0 h2 h3
    rw [← h0, h1, h2, h3]; ring
  set v : H := ∑ q : ι, w q y • (t ^ (l q).length • listDeriv (l q) φ (t • x q)) with hvdef
  have hvmem : v ∈ Submodule.span ℝ (dataAny l φ fun q => t • x q) :=
    Submodule.sum_mem _ fun q _ => Submodule.smul_mem _ _ (Submodule.smul_mem _ _ (Submodule.subset_span ⟨q, rfl⟩))
  refine (infDist_le_dist_of_mem hvmem).trans ?_
  have e : φ (t • y) - v = (φ (t • y) - tayPoly m φ (t • y)) -
      ∑ q : ι, w q y • (t ^ (l q).length • listDeriv (l q) (fun y => φ y - tayPoly m φ y) (t • x q)) := by
    have hsub : ∀ q : ι, listDeriv (l q) (fun y => φ y - tayPoly m φ y) (t • x q) =
        listDeriv (l q) φ (t • x q) - listDeriv (l q) (tayPoly m φ) (t • x q) := fun q =>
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
