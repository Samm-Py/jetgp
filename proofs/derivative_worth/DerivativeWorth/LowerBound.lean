import DerivativeWorth.Taylor
import Mathlib.Analysis.InnerProductSpace.Projection.Basic
import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.Topology.ContinuousMap.Compact
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas

/-! Long length scales, the lower bound: fewer numbers than there are polynomials of degree at most `m`, of any kind, leave an error of order `t ^ m`.
The kernel at length scale `L` is the feature map `φ (t • y)` with `t = 1 / L`. -/

open Metric Filter Topology Set Asymptotics Module

namespace DerivativeWorth

variable {d n : ℕ}

/-- The polynomial shapes of degree at most `m` in `d` inputs. -/
def shapes (d m : ℕ) : Finset (Fin d →₀ ℕ) := (Finset.range (m + 1)).biUnion fun k => Finset.univ.finsuppAntidiag k

lemma mem_shapes {m : ℕ} {α : Fin d →₀ ℕ} : α ∈ shapes d m ↔ ∑ i, α i ≤ m := by
  simp [shapes, Finset.mem_finsuppAntidiag, Nat.lt_succ_iff]

/-- Monomial `α` divided by `α!`, scaled by `t`. -/
noncomputable def mono (t : ℝ) (α : Fin d →₀ ℕ) : MvPolynomial (Fin d) ℝ :=
  MvPolynomial.monomial α ((mfac α : ℝ)⁻¹ * t ^ ∑ i, α i)

lemma eval_mono (t : ℝ) (α : Fin d →₀ ℕ) (y : Fin d → ℝ) :
    MvPolynomial.eval y (mono t α) = MvPolynomial.eval (t • y) (mono 1 α) := by
  simp only [mono, MvPolynomial.eval_monomial, one_pow, mul_one, mul_assoc]
  rw [Finsupp.prod_fintype _ _ (by simp), Finsupp.prod_fintype _ _ (by simp)]
  simp only [Pi.smul_apply, smul_eq_mul, mul_pow, Finset.prod_mul_distrib, Finset.prod_pow_eq_pow_sum]

lemma eval_pderiv_mono (t : ℝ) (α : Fin d →₀ ℕ) (y : Fin d → ℝ) (i : Fin d) :
    MvPolynomial.eval y (MvPolynomial.pderiv i (mono t α)) =
      t * MvPolynomial.eval (t • y) (MvPolynomial.pderiv i (mono 1 α)) := by
  have h1 := hasLineDerivAt_eval (mono t α) y i
  have h2 := hasLineDerivAt_eval (mono 1 α) (t • y) i
  unfold HasLineDerivAt at h1 h2
  have h3 : HasDerivAt (fun s : ℝ => MvPolynomial.eval (t • y + (t * s) • ax i) (mono 1 α))
      (t * MvPolynomial.eval (t • y) (MvPolynomial.pderiv i (mono 1 α))) 0 := by
    have hm : HasDerivAt (fun s : ℝ => t * s) t 0 := by simpa using (hasDerivAt_id (0:ℝ)).const_mul t
    have h2' : HasDerivAt (fun s : ℝ => MvPolynomial.eval (t • y + s • ax i) (mono 1 α))
      (MvPolynomial.eval (t • y) (MvPolynomial.pderiv i (mono 1 α))) (t * 0) := by simpa using h2
    have := h2'.scomp (0:ℝ) hm
    simpa [Function.comp_def] using this
  refine h1.unique (h3.congr_of_eventuallyEq (Eventually.of_forall fun s => ?_))
  simp only [eval_mono t, smul_add, smul_smul]

lemma totalDegree_mono {m : ℕ} (t : ℝ) {α : Fin d →₀ ℕ} (hα : α ∈ shapes d m) : (mono t α).totalDegree ≤ m := by
  refine (MvPolynomial.totalDegree_monomial_le _ _).trans ?_
  rw [Finsupp.sum_fintype _ _ (by simp)]
  exact mem_shapes.1 hα

section
variable {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]

/-- The Taylor polynomial of degree `m` at `0`. -/
noncomputable def tayPoly (m : ℕ) (φ : (Fin d → ℝ) → H) (z : Fin d → ℝ) : H :=
  ∑ α ∈ shapes d m, MvPolynomial.eval z (mono 1 α) • mixedDeriv ax α φ 0

lemma contDiff_tayPoly (m : ℕ) (φ : (Fin d → ℝ) → H) {k : WithTop ℕ∞} : ContDiff ℝ k (tayPoly m φ) := by
  unfold tayPoly
  exact ContDiff.sum fun α _ => ((contDiff_eval _).of_le le_top).smul contDiff_const

lemma flat_remainder {m : ℕ} {φ : (Fin d → ℝ) → H} (hφ : ContDiff ℝ ((m + 1 : ℕ)) φ) (r : List (Fin d)) (hr : r.length < m + 1) :
    listDeriv (r.map ax) (fun z => φ z - tayPoly m φ z) 0 = 0 := by
  classical
  have hφ' : ContDiff ℝ (r.map (ax (d := d))).length φ := hφ.of_le (by rw [List.length_map]; exact_mod_cast hr.le)
  rw [listDeriv_sub _ hφ' (contDiff_tayPoly m φ)]
  have h1 := listDeriv_shapes (shapes d m) (fun α => mono 1 α) (fun α => mixedDeriv ax α φ 0) r
  have h2 : listDeriv (r.map ax) (tayPoly m φ) 0 = mixedDeriv ax (cnt r) φ 0 := by
    unfold tayPoly
    rw [h1]
    simp only [mono, one_pow, mul_one, eval_zero_foldr, ite_smul, one_smul, zero_smul]
    rw [Finset.sum_ite_eq', ite_eq_left]
    rw [mem_shapes]
    have := (listDeriv_map_eq (ax (d := d)) r (f := φ) (by simpa using hφ')).1
    simp only [cnt, Finsupp.equivFunOnFinite_symm_apply_apply]
    omega
  have h3 := (listDeriv_map_eq (ax (d := d)) r (f := φ) (by simpa using hφ')).2
  simp only [h2, h3]
  exact sub_self _

/-- Remainders of the value and of the slopes. -/
lemma remainder {m : ℕ} {φ : (Fin d → ℝ) → H} (hφ : ContDiff ℝ ((m + 1 : ℕ)) φ) : ∃ C ρ : ℝ, 0 ≤ C ∧ 0 < ρ ∧
    (∀ z : Fin d → ℝ, ‖z‖ < ρ → ‖φ z - tayPoly m φ z‖ ≤ C * ‖z‖ ^ (m + 1)) ∧
    ∀ z : Fin d → ℝ, ‖z‖ < ρ → ∀ i, ‖lineDeriv ℝ φ z (ax i) - lineDeriv ℝ (tayPoly m φ) z (ax i)‖ ≤ C * ‖z‖ ^ m := by
  set g : (Fin d → ℝ) → H := fun z => φ z - tayPoly m φ z with hg
  have hgc : ContDiff ℝ ((m + 1 : ℕ)) g := hφ.sub (contDiff_tayPoly m φ)
  have h1 := isBigO_of_flat (m + 1) hgc fun r hr => flat_remainder hφ r hr
  have h2 : ∀ i, (fun z => listDeriv [ax i] g z) =O[𝓝 0] fun z => ‖z‖ ^ m := fun i =>
    isBigO_of_flat m (listDeriv_contDiff (n := m) [ax i] (by simpa using hgc)) fun r hr => by
      have := flat_remainder hφ (r ++ [i]) (by simpa using hr)
      rwa [List.map_append, listDeriv_append] at this
  obtain ⟨C1, hC1⟩ := h1.bound
  choose C2 hC2 using fun i => (h2 i).bound
  obtain ⟨ρ, hρ, hb⟩ := Metric.eventually_nhds_iff_ball.1 (hC1.and (eventually_all.2 hC2))
  have hsum : ∀ i, C2 i ≤ ∑ i, |C2 i| := fun i =>
    (le_abs_self _).trans (Finset.single_le_sum (f := fun i => |C2 i|) (fun i _ => abs_nonneg _) (Finset.mem_univ i))
  refine ⟨|C1| + ∑ i, |C2 i|, ρ, by positivity, hρ, fun z hz => ?_, fun z hz i => ?_⟩
  · have := (hb z (by simpa using hz)).1
    rw [norm_pow, norm_norm] at this
    refine this.trans (mul_le_mul_of_nonneg_right ?_ (by positivity))
    have : 0 ≤ ∑ i, |C2 i| := Finset.sum_nonneg fun i _ => abs_nonneg _
    linarith [le_abs_self C1]
  · have := (hb z (by simpa using hz)).2 i
    rw [norm_pow, norm_norm] at this
    have e : listDeriv [ax i] g z = lineDeriv ℝ φ z (ax i) - lineDeriv ℝ (tayPoly m φ) z (ax i) := by
      have := congrFun (listDeriv_sub [ax i] (f := φ) (g := tayPoly m φ) (hφ.of_le (by simp)) (contDiff_tayPoly m φ)) z
      simpa [listDeriv] using this
    rw [← e]
    exact this.trans (mul_le_mul_of_nonneg_right (by linarith [hsum i, abs_nonneg C1]) (by positivity))

end

section
variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

local notation "⟪" x ", " y "⟫" => inner ℝ x y

/-- A polynomial shape with given coefficients, as a continuous function on `K`. -/
noncomputable def shapeMap (m : ℕ) (K : Set (Fin d → ℝ)) : (shapes d m → ℝ) →ₗ[ℝ] C(K, ℝ) where
  toFun b := ⟨fun y => ∑ α, b α * MvPolynomial.eval y.1 (mono 1 α.1),
    continuous_finsetSum _ fun α _ => continuous_const.mul ((MvPolynomial.continuous_eval _).comp continuous_subtype_val)⟩
  map_add' b c := by ext y; simp [add_mul, Finset.sum_add_distrib]
  map_smul' r b := by ext y; simp [mul_assoc, Finset.mul_sum]

lemma shapeMap_ker (m : ℕ) {K : Set (Fin d → ℝ)} (hK : (interior K).Nonempty) : LinearMap.ker (shapeMap m K) = ⊥ := by
  classical
  rw [LinearMap.ker_eq_bot']
  intro b hb
  obtain ⟨c, hc⟩ := hK
  obtain ⟨ρ, hρ, hball⟩ := Metric.isOpen_iff.1 isOpen_interior c hc
  set P : MvPolynomial (Fin d) ℝ := ∑ α : shapes d m, b α • mono 1 α.1 with hP
  have hzero : P = 0 := by
    refine MvPolynomial.funext_set (fun i => ball (c i) ρ) (fun i => ?_) fun y hy => ?_
    · rw [Real.ball_eq_Ioo]; exact Ioo_infinite (by linarith)
    · have hyK : y ∈ K := interior_subset (hball (by
        rw [mem_ball, dist_pi_lt_iff hρ]; exact fun i => hy i (mem_univ i)))
      have := congrArg (fun f : C(K, ℝ) => f ⟨y, hyK⟩) hb
      simp only [hP, map_sum, MvPolynomial.smul_eval, map_zero]
      simpa [shapeMap] using this
  funext α
  have h1 := congrArg (MvPolynomial.lcoeff (R := ℝ) α.1) hzero
  simp only [hP, map_sum, map_smul, map_zero, mono, MvPolynomial.lcoeff_apply, MvPolynomial.coeff_monomial, one_pow, mul_one,
    smul_eq_mul, mul_ite, mul_zero] at h1
  rw [Finset.sum_eq_single α (fun β _ hβ => if_neg fun h => hβ (Subtype.ext h)) (by simp)] at h1
  simp only [if_true] at h1
  exact (mul_eq_zero.1 h1).resolve_right (inv_ne_zero (mfac_ne _))

/-- **Step 1.** Fewer numbers than shapes of degree at most `m`, of any kind and however chosen, leave an error of at least `c t ^ m`
somewhere in `K`. -/
theorem any_error_ge {m : ℕ} {φ : (Fin d → ℝ) → H} (hφ : ContDiff ℝ ((m + 1 : ℕ)) φ)
    (hind : LinearIndependent ℝ fun α : shapes d m => mixedDeriv ax (α.1 : Fin d → ℕ) φ 0)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K) (hKi : (interior K).Nonempty) : ∃ c t₀ : ℝ, 0 < c ∧ 0 < t₀ ∧
      ∀ t, 0 < t → t < t₀ → ∀ (V : Submodule ℝ H) [FiniteDimensional ℝ V], finrank ℝ V < (shapes d m).card →
        ∃ y ∈ K, c * t ^ m ≤ infDist (φ (t • y)) (V : Set H) := by
  classical
  have : CompactSpace K := isCompact_iff_compactSpace.1 hK
  set u : shapes d m → H := fun α => mixedDeriv ax (α.1 : Fin d → ℕ) φ 0 with hu
  set U : Submodule ℝ H := Submodule.span ℝ (range u) with hU
  have : FiniteDimensional ℝ U := FiniteDimensional.span_of_finite ℝ (finite_range u)
  have hUrank : finrank ℝ U = (shapes d m).card := by
    rw [hU, finrank_span_eq_card hind, Fintype.card_coe]
  -- the coefficients of `h`
  let B : U →ₗ[ℝ] (shapes d m → ℝ) := LinearMap.pi fun α => (innerSL ℝ (u α)).toLinearMap ∘ₗ U.subtype
  have hBapp : ∀ (h : U) α, B h α = ⟪u α, h.1⟫ := fun h α => rfl
  have hB : LinearMap.ker B = ⊥ := by
    rw [LinearMap.ker_eq_bot']
    intro h hh
    have h0 : ∀ z ∈ U, ⟪z, h.1⟫ = 0 := by
      intro z hz
      induction hz using Submodule.span_induction with
      | mem z hz => obtain ⟨α, rfl⟩ := hz; exact congrFun hh α
      | zero => simp
      | add a b _ _ ha hb => rw [inner_add_left, ha, hb, add_zero]
      | smul r a _ ha => rw [real_inner_smul_left, ha, mul_zero]
    exact Subtype.ext (inner_self_eq_zero.1 (h0 h.1 h.2))
  obtain ⟨k1, hk1, hanti1⟩ := B.exists_antilipschitzWith hB
  obtain ⟨k2, hk2, hanti2⟩ := (shapeMap m K).exists_antilipschitzWith (shapeMap_ker m hKi)
  have hk1' : (0:ℝ) < k1 := hk1
  have hk2' : (0:ℝ) < k2 := hk2
  obtain ⟨C, ρ, hC, hρ, hval, -⟩ := remainder hφ
  obtain ⟨M0, hM0⟩ := hK.isBounded.exists_norm_le
  set M : ℝ := |M0| + 1 with hM
  have hMpos : 0 < M := by positivity
  set c : ℝ := (4 * (k1 * k2 : ℝ))⁻¹ with hc
  have hcpos : 0 < c := by positivity
  refine ⟨c, min 1 (min (ρ / M) (c / (C * M ^ (m + 1) + 1))), hcpos, by positivity, fun t ht htt V _ hV => ?_⟩
  have ht1 : t < 1 := htt.trans_le (min_le_left _ _)
  have ht2 : t * M < ρ := (lt_div_iff₀ hMpos).1 (htt.trans_le ((min_le_right _ _).trans (min_le_left _ _)))
  have ht3 : t * (C * M ^ (m + 1) + 1) < c :=
    (lt_div_iff₀ (by positivity)).1 (htt.trans_le ((min_le_right _ _).trans (min_le_right _ _)))
  -- a unit vector of `U` that `V` cannot see
  obtain ⟨h, hh1, hhV⟩ : ∃ h : U, ‖h‖ = 1 ∧ ∀ v ∈ V, ⟪v, h.1⟫ = 0 := by
    have hker : LinearMap.ker ((V.orthogonalProjectionOnto : H →L[ℝ] V).toLinearMap ∘ₗ U.subtype) ≠ ⊥ :=
      LinearMap.ker_ne_bot_of_finrank_lt (by rw [hUrank]; exact hV)
    obtain ⟨h, hh, hne⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hker
    refine ⟨(‖h‖)⁻¹ • h, by rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (norm_ne_zero_iff.2 hne)], fun v hv => ?_⟩
    have h0 : V.orthogonalProjectionOnto h.1 = 0 := hh
    have h1 : h.1 ∈ Vᗮ := (Submodule.orthogonalProjectionOnto_eq_zero_iff).1 h0
    rw [Submodule.coe_smul, real_inner_smul_right, (Submodule.mem_orthogonal V h.1).1 h1 v hv, mul_zero]
  -- its shape at scale `t`
  set b : shapes d m → ℝ := fun α => t ^ (∑ i, α.1 i) * B h α with hbdef
  have hBh : 1 ≤ k1 * ‖B h‖ := by
    have := hanti1.le_mul_dist h 0
    simpa [dist_eq_norm, hh1] using this
  have hbn : t ^ m * ‖B h‖ ≤ ‖b‖ := by
    rw [← le_div_iff₀' (by positivity)]
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun α => ?_
    rw [le_div_iff₀' (by positivity)]
    calc t ^ m * ‖B h α‖ ≤ t ^ (∑ i, α.1 i) * ‖B h α‖ :=
          mul_le_mul_of_nonneg_right (pow_le_pow_of_le_one ht.le ht1.le (mem_shapes.1 α.2)) (norm_nonneg _)
      _ = ‖b α‖ := by rw [hbdef, norm_mul, norm_pow, Real.norm_of_nonneg ht.le]
      _ ≤ ‖b‖ := norm_le_pi_norm b α
  have hSb : ‖b‖ ≤ k2 * ‖shapeMap m K b‖ := by
    have := hanti2.le_mul_dist b 0
    simpa [dist_eq_norm] using this
  have hbig : 2 * c * t ^ m < ‖shapeMap m K b‖ := by
    have h1 : t ^ m ≤ k1 * k2 * ‖shapeMap m K b‖ := by
      calc t ^ m = t ^ m * 1 := (mul_one _).symm
        _ ≤ t ^ m * (k1 * ‖B h‖) := mul_le_mul_of_nonneg_left hBh (by positivity)
        _ = k1 * (t ^ m * ‖B h‖) := by ring
        _ ≤ k1 * (k2 * ‖shapeMap m K b‖) := mul_le_mul_of_nonneg_left (hbn.trans hSb) hk1'.le
        _ = _ := by ring
    have hkk : (0:ℝ) < k1 * k2 := by positivity
    have h2 : c * (4 * (k1 * k2 : ℝ)) = 1 := inv_mul_cancel₀ (by positivity)
    have h3 : 0 < t ^ m := by positivity
    nlinarith [mul_le_mul_of_nonneg_left h1 hcpos.le]
  obtain ⟨y, hy⟩ : ∃ y : K, 2 * c * t ^ m < ‖shapeMap m K b y‖ := by
    by_contra hcon
    push Not at hcon
    exact absurd ((ContinuousMap.norm_le _ (by positivity)).2 hcon) (not_le.2 hbig)
  refine ⟨y.1, y.2, ?_⟩
  have hyM : ‖y.1‖ ≤ M := by linarith [hM0 y.1 y.2, le_abs_self M0]
  have hsm : ‖t • y.1‖ ≤ t * M := by
    rw [norm_smul, Real.norm_of_nonneg ht.le]; exact mul_le_mul_of_nonneg_left hyM ht.le
  have hshape : ⟪tayPoly m φ (t • y.1), h.1⟫ = shapeMap m K b y := by
    have : shapeMap m K b y = ∑ α : shapes d m, b α * MvPolynomial.eval y.1 (mono 1 α.1) := rfl
    rw [this, tayPoly, sum_inner, ← Finset.sum_coe_sort (shapes d m)]
    refine Finset.sum_congr rfl fun α _ => ?_
    rw [real_inner_smul_left, ← eval_mono t, hbdef]
    simp only [hBapp, hu, mono, MvPolynomial.eval_monomial, one_pow, mul_one]
    ring
  have hrem : |⟪φ (t • y.1) - tayPoly m φ (t • y.1), h.1⟫| ≤ c * t ^ m := by
    refine (abs_real_inner_le_norm _ _).trans ?_
    rw [show ‖h.1‖ = 1 from hh1, mul_one]
    refine (hval _ (hsm.trans_lt ht2)).trans ?_
    calc C * ‖t • y.1‖ ^ (m + 1) ≤ C * (t * M) ^ (m + 1) :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hsm _) hC
      _ = (t * (C * M ^ (m + 1))) * t ^ m := by rw [mul_pow]; ring
      _ ≤ c * t ^ m := mul_le_mul_of_nonneg_right (by nlinarith) (by positivity)
  have hin : c * t ^ m ≤ |⟪φ (t • y.1), h.1⟫| := by
    have e : ⟪φ (t • y.1), h.1⟫ = ⟪φ (t • y.1) - tayPoly m φ (t • y.1), h.1⟫ + shapeMap m K b y := by
      rw [inner_sub_left, hshape]; ring
    rw [Real.norm_eq_abs] at hy
    rw [e]
    have := abs_sub_abs_le_abs_sub (shapeMap m K b y) (-⟪φ (t • y.1) - tayPoly m φ (t • y.1), h.1⟫)
    rw [abs_neg, sub_neg_eq_add, add_comm (shapeMap m K b y)] at this
    linarith
  refine hin.trans ((le_infDist (Submodule.nonempty V)).2 fun v hv => ?_)
  rw [dist_eq_norm]
  have e : ⟪φ (t • y.1), h.1⟫ = ⟪φ (t • y.1) - v, h.1⟫ := by rw [inner_sub_left, hhV v hv, sub_zero]
  rw [e]
  refine (abs_real_inner_le_norm _ _).trans ?_
  rw [show ‖h.1‖ = 1 from hh1, mul_one]

end

end DerivativeWorth
