import DerivativeWorth.Batch
import Mathlib.Data.Set.Finite.List

/-! Taylor's formula, uniformly over all derivatives of bounded order, along all directions of length at most one, at all places of a compact region. -/

open Metric Filter Topology Set Asymptotics

namespace DerivativeWorth

variable {d : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- Bounds along the inputs give bounds along all directions of length at most one. -/
lemma listDeriv_bound {g : (Fin d → ℝ) → H} (hg : ∀ k : ℕ, ContDiff ℝ k g) {x : Fin d → ℝ} {C : ℝ} {p : ℕ}
    (h : ∀ r : List (Fin d), r.length ≤ p → ‖listDeriv (r.map ax) g x‖ ≤ C) :
    ∀ (l : List (Fin d → ℝ)) (r : List (Fin d)), r.length + l.length ≤ p → (∀ v ∈ l, ‖v‖ ≤ 1) → ‖listDeriv (r.map ax ++ l) g x‖ ≤ (d : ℝ) ^ l.length * C := by
  intro l
  induction l with
  | nil => intro r hr _; simpa using h r (by simpa using hr)
  | cons v l ih =>
    intro r hr hv
    have hC : 0 ≤ C := (norm_nonneg _).trans (h [] (by simp))
    have hp : (r.map (ax (d := d)) ++ v :: l).Perm (v :: (r.map ax ++ l)) := List.perm_middle
    rw [listDeriv_perm hp (hg _)]
    simp only [listDeriv]
    have hd : Differentiable ℝ (listDeriv (r.map (ax (d := d)) ++ l) g) := (listDeriv_contDiff (n := 1) _ (hg _)).differentiable (by simp)
    rw [lineDeriv_expand hd]
    refine (norm_sum_le _ _).trans ?_
    have hi : ∀ i ∈ (Finset.univ : Finset (Fin d)), ‖v i • lineDeriv ℝ (listDeriv (r.map (ax (d := d)) ++ l) g) x (ax i)‖ ≤ (d : ℝ) ^ l.length * C := fun i _ => by
      have h1 := ih (i :: r) (by simp only [List.length_cons] at hr ⊢; omega) fun w hw => hv w (List.mem_cons_of_mem _ hw)
      simp only [List.map_cons, List.cons_append, listDeriv] at h1
      rw [norm_smul]
      calc _ ≤ 1 * ((d : ℝ) ^ l.length * C) := mul_le_mul ((norm_le_pi_norm v i).trans (hv v List.mem_cons_self)) h1 (norm_nonneg _) (by norm_num)
        _ = _ := one_mul _
    refine (Finset.sum_le_card_nsmul _ _ _ hi).trans (le_of_eq ?_)
    rw [Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, List.length_cons, pow_succ]; ring

/-- One list of inputs: the remainder, uniformly over the region. -/
lemma remainder_coord {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ) (m : ℕ) (r : List (Fin d)) {K : Set (Fin d → ℝ)} (hK : IsCompact K) :
    ∀ᶠ C : ℝ in atTop, ∀ t, 0 < t → t < C⁻¹ → ∀ x ∈ K, ‖listDeriv (r.map ax) (fun y => φ (t • y) - tayPoly m φ (t • y)) x‖ ≤ C * t ^ (m + 1) := by
  set G : (Fin d → ℝ) → H := fun y => φ y - tayPoly m φ y with hG
  have hg : ∀ k : ℕ, ContDiff ℝ k G := fun k => (hφ k).sub (contDiff_tayPoly m φ)
  have h1 := isBigO_of_flat (m + 1 - r.length) (listDeriv_contDiff (r.map (ax (d := d))) (hg _)) fun s hs => by
    rw [← listDeriv_append, ← List.map_append]
    exact flat_remainder (hφ _) _ (by rw [List.length_append]; omega)
  obtain ⟨C, hC⟩ := h1.bound
  obtain ⟨ρ, hρ, hball⟩ := Metric.eventually_nhds_iff_ball.1 hC
  obtain ⟨M0, hM0⟩ := hK.isBounded.exists_norm_le
  set M : ℝ := |M0| + 1
  have hM : 0 < M := by positivity
  filter_upwards [eventually_ge_atTop (max 1 (M / ρ)), eventually_ge_atTop (|C| * M ^ (m + 1 - r.length))] with C' h1' h2' t ht htC x hx
  have hC' : 1 ≤ C' := (le_max_left _ _).trans h1'
  have ht1 : t ≤ 1 := htC.le.trans (inv_le_one_of_one_le₀ hC')
  have hxM : ‖x‖ ≤ M := (hM0 x hx).trans (by simp only [M]; linarith [le_abs_self M0])
  have hz : ‖t • x‖ ≤ t * M := by rw [norm_smul, Real.norm_of_nonneg ht.le]; exact mul_le_mul_of_nonneg_left hxM ht.le
  have hzρ : ‖t • x‖ < ρ := by
    refine hz.trans_lt ?_
    have h3 : t * C' < 1 := by rwa [lt_inv_comm₀ ht (by positivity), ← one_div, lt_div_iff₀ ht, mul_comm] at htC
    have h4 : M ≤ C' * ρ := (div_le_iff₀ hρ).1 ((le_max_right _ _).trans h1')
    nlinarith
  have h5 := hball (t • x) (by simpa using hzρ)
  have h6 := listDeriv_scale hg t⁻¹ (r.map ax) x
  have e : stretch t⁻¹ G = fun y => φ (t • y) - tayPoly m φ (t • y) := by funext y; simp [stretch, hG]
  rw [e, inv_inv, List.length_map] at h6
  rw [h6, norm_smul, norm_pow, Real.norm_of_nonneg ht.le]
  rw [norm_pow, norm_norm] at h5
  calc t ^ r.length * _ ≤ t ^ r.length * (|C| * (t * M) ^ (m + 1 - r.length)) := by
        refine mul_le_mul_of_nonneg_left (h5.trans ?_) (by positivity)
        exact mul_le_mul (le_abs_self C) (pow_le_pow_left₀ (norm_nonneg _) hz _) (by positivity) (abs_nonneg _)
    _ = |C| * M ^ (m + 1 - r.length) * t ^ (r.length + (m + 1 - r.length)) := by rw [mul_pow, pow_add]; ring
    _ ≤ C' * t ^ (m + 1) := mul_le_mul h2' (pow_le_pow_of_le_one ht.le ht1 (by omega)) (by positivity) (by linarith)

/-- **Taylor, uniformly.** Every derivative of order at most `p`, along directions of length at most one, at a place in `K`, lies in the ellipsoid up to `R t ^ (m + 1)`. -/
theorem uniform_taylor {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ) (m p : ℕ) {K : Set (Fin d → ℝ)} (hK : IsCompact K) :
    ∃ R : ℝ, 1 ≤ R ∧ (∀ b : shapes d m, ‖mixedDeriv ax (b.1 : Fin d → ℕ) φ 0‖ ≤ R) ∧
      ∀ t, 0 < t → t < R⁻¹ → ∀ x ∈ K, ∀ l : List (Fin d → ℝ), l.length ≤ p → (∀ v ∈ l, ‖v‖ ≤ 1) → ∃ c : shapes d m → ℝ, (∀ b, |c b| ≤ R) ∧
        ‖listDeriv l (fun y => φ (t • y)) x - ∑ b : shapes d m, (t ^ (∑ i, b.1 i) * c b) • mixedDeriv ax (b.1 : Fin d → ℕ) φ 0‖ ≤ R * t ^ (m + 1) := by
  classical
  have hfin : {r : List (Fin d) | r.length ≤ p}.Finite := List.finite_length_le _ _
  have h1 : ∀ᶠ C : ℝ in atTop, ∀ r ∈ {r : List (Fin d) | r.length ≤ p}, ∀ t, 0 < t → t < C⁻¹ → ∀ x ∈ K,
      ‖listDeriv (r.map ax) (fun y => φ (t • y) - tayPoly m φ (t • y)) x‖ ≤ C * t ^ (m + 1) :=
    (eventually_all_finite hfin).2 fun r _ => remainder_coord hφ m r hK
  have h2 : ∀ᶠ C : ℝ in atTop, ∀ r ∈ {r : List (Fin d) | r.length ≤ p}, ∀ b : shapes d m, ∀ x ∈ K,
      ‖listDeriv (r.map ax) (fun y : Fin d → ℝ => MvPolynomial.eval y (mono 1 b.1)) x‖ ≤ C := by
    refine (eventually_all_finite hfin).2 fun r _ => eventually_all.2 fun b => ?_
    have hcont : Continuous (listDeriv (r.map ax) fun y : Fin d → ℝ => MvPolynomial.eval y (mono 1 b.1)) :=
      (listDeriv_contDiff (n := 0) _ ((contDiff_eval _).of_le le_top)).continuous
    obtain ⟨C, hC⟩ := hK.exists_bound_of_continuousOn hcont.continuousOn
    filter_upwards [eventually_ge_atTop C] with C' h x hx using (hC x hx).trans h
  have h3 : ∀ᶠ C : ℝ in atTop, ∀ b : shapes d m, ‖mixedDeriv ax (b.1 : Fin d → ℕ) φ 0‖ ≤ C := eventually_all.2 fun b => eventually_ge_atTop _
  obtain ⟨C, ⟨⟨h1, h2⟩, h3⟩, hC1⟩ := (((h1.and h2).and h3).and (eventually_ge_atTop 1)).exists
  set D : ℝ := ((d : ℝ) + 1) ^ p with hD
  have hD1 : 1 ≤ D := one_le_pow₀ (by linarith [(Nat.cast_nonneg d : (0:ℝ) ≤ d)])
  have hCR : C ≤ D * C := le_mul_of_one_le_left (by linarith) hD1
  have hpow : ∀ l : List (Fin d → ℝ), l.length ≤ p → (d : ℝ) ^ l.length ≤ D := fun l hl =>
    (pow_le_pow_left₀ (Nat.cast_nonneg d) (by linarith) _).trans (pow_le_pow_right₀ (by linarith [(Nat.cast_nonneg d : (0:ℝ) ≤ d)]) hl)
  refine ⟨D * C, hC1.trans hCR, fun b => (h3 b).trans hCR, fun t ht htR x hx l hl hv => ⟨fun b => MvPolynomial.eval x (listP l (mono 1 b.1)), fun b => ?_, ?_⟩⟩
  · have := listDeriv_bound (g := fun y : Fin d → ℝ => MvPolynomial.eval y (mono 1 b.1)) (fun k => (contDiff_eval _).of_le le_top) (x := x) (C := C) (p := p)
      (fun r hr => h2 r hr b x hx) l [] (by simpa using hl) hv
    rw [List.map_nil, List.nil_append, listDeriv_listP, Real.norm_eq_abs] at this
    exact this.trans (mul_le_mul_of_nonneg_right (hpow l hl) (by linarith))
  · have hs : ∀ k : ℕ, ContDiff ℝ k fun y : Fin d → ℝ => φ (t • y) := fun k => (hφ k).comp (contDiff_const_smul t)
    have hT : ∀ k : ℕ, ContDiff ℝ k fun y : Fin d → ℝ => tayPoly m φ (t • y) := fun k => (contDiff_tayPoly m φ).comp (contDiff_const_smul t)
    have e1 : listDeriv l (fun y => tayPoly m φ (t • y)) x =
        ∑ b : shapes d m, (t ^ (∑ i, b.1 i) * MvPolynomial.eval x (listP l (mono 1 b.1))) • mixedDeriv ax (b.1 : Fin d → ℕ) φ 0 := by
      have a1 : (fun y : Fin d → ℝ => tayPoly m φ (t • y)) = fun y => ∑ b ∈ shapes d m, MvPolynomial.eval y (mono t b) • mixedDeriv ax (b : Fin d → ℕ) φ 0 := by
        funext y; unfold tayPoly; exact Finset.sum_congr rfl fun b _ => by rw [eval_mono t]
      have a2 : ∀ b : Fin d →₀ ℕ, mono t b = t ^ (∑ i, b i) • mono 1 b := fun b => by
        simp only [mono, one_pow, mul_one, MvPolynomial.smul_monomial, smul_eq_mul, mul_comm]
      rw [a1, listDeriv_sum_shapes]
      beta_reduce
      rw [← Finset.sum_coe_sort (shapes d m)]
      refine Finset.sum_congr rfl fun b _ => ?_
      rw [a2, listP_smul, MvPolynomial.smul_eval]
    have e2 := congrFun (listDeriv_sub l (hs _) (hT _)) x
    rw [← e1, ← e2]
    have htC : t < C⁻¹ := htR.trans_le (inv_anti₀ (by linarith) hCR)
    have := listDeriv_bound (g := fun y => φ (t • y) - tayPoly m φ (t • y)) (fun k => (hs k).sub (hT k)) (x := x) (C := C * t ^ (m + 1)) (p := p)
      (fun r hr => h1 r hr t ht htC x hx) l [] (by simpa using hl) hv
    rw [List.map_nil, List.nil_append] at this
    refine this.trans ?_
    calc _ ≤ D * (C * t ^ (m + 1)) := mul_le_mul_of_nonneg_right (hpow l hl) (by positivity)
      _ = _ := by ring

end DerivativeWorth
