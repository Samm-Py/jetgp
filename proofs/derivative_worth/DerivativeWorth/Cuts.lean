import DerivativeWorth.Counting
import Mathlib.Analysis.SpecialFunctions.Exp

/-! Seeing polynomials piece by piece. A set `M` of exponents is covered by `n` points if data at those points determine every polynomial with
exponents in `M`. Pieces on opposite sides of a hyperplane can be covered separately. -/

open Finset

namespace DerivativeWorth

variable {d : ℕ} {κ : Type*} [Fintype κ]

/-- `x ^ α`. -/
def mon (x : Fin d → ℝ) (α : Fin d →₀ ℕ) : ℝ := ∏ i, x i ^ α i

/-- `lam · α`. -/
def dotE (lam : Fin d → ℝ) (α : Fin d →₀ ℕ) : ℝ := ∑ i, lam i * α i

/-- `n` positive points cover `M`: the weighted sums `∑ c α F a α x ^ α` determine the coefficients `c` on `M`. -/
def Cov (F : κ → (Fin d →₀ ℕ) → ℝ) (M : Finset (Fin d →₀ ℕ)) (n : ℕ) : Prop :=
  ∃ X : Fin n → Fin d → ℝ, (∀ j i, 0 < X j i) ∧
    ∀ c : (Fin d →₀ ℕ) → ℝ, (∀ j a, ∑ α ∈ M, c α * F a α * mon (X j) α = 0) → ∀ α ∈ M, c α = 0

variable {F : κ → (Fin d →₀ ℕ) → ℝ}

lemma mon_scale (s : ℝ) (lam x : Fin d → ℝ) (α : Fin d →₀ ℕ) :
    mon (fun i => Real.exp (s * lam i) * x i) α = Real.exp (s * dotE lam α) * mon x α := by
  unfold mon dotE
  simp only [mul_pow, prod_mul_distrib]
  congr 1
  rw [mul_sum, Real.exp_sum]
  exact prod_congr rfl fun i _ => by rw [← Real.exp_nat_mul]; congr 1; ring

lemma exists_gap (M : Finset (Fin d →₀ ℕ)) (f : (Fin d →₀ ℕ) → ℝ) (h : ∀ α ∈ M, 0 < f α) : ∃ δ > 0, ∀ α ∈ M, δ ≤ f α := by
  classical
  induction M using Finset.induction_on with
  | empty => exact ⟨1, one_pos, by simp⟩
  | insert a M _ ih =>
    obtain ⟨δ, hδ, h'⟩ := ih fun α hα => h α (mem_insert_of_mem hα)
    refine ⟨min δ (f a), lt_min hδ (h a (mem_insert_self _ _)), fun α hα => ?_⟩
    rcases mem_insert.1 hα with rfl | hα
    · exact min_le_right _ _
    · exact (min_le_left _ _).trans (h' α hα)

/-- The data of coefficients on `M` at the points `X`. -/
noncomputable def dataMap (F : κ → (Fin d →₀ ℕ) → ℝ) (M : Finset (Fin d →₀ ℕ)) {n : ℕ} (X : Fin n → Fin d → ℝ) :
    (M → ℝ) →ₗ[ℝ] (Fin n × κ → ℝ) where
  toFun c q := ∑ α : M, c α * F q.2 α.1 * mon (X q.1) α.1
  map_add' b c := by funext q; simp [add_mul, sum_add_distrib]
  map_smul' r c := by funext q; simp [mul_sum, mul_assoc]

/-- **The cut.** Two covered sets of exponents on opposite sides of a hyperplane are covered together, by all the points. -/
theorem cov_cut {M₁ M₂ : Finset (Fin d →₀ ℕ)} {n₁ n₂ : ℕ} (h₁ : Cov F M₁ n₁) (h₂ : Cov F M₂ n₂) (lam : Fin d → ℝ) (c₀ : ℝ)
    (hl : ∀ α ∈ M₁, dotE lam α < c₀) (hr : ∀ α ∈ M₂, c₀ < dotE lam α) [DecidableEq (Fin d →₀ ℕ)] : Cov F (M₁ ∪ M₂) (n₁ + n₂) := by
  obtain ⟨X₁, hX₁, H₁⟩ := h₁
  obtain ⟨X₂, hX₂, H₂⟩ := h₂
  have hdisj : Disjoint M₁ M₂ := disjoint_left.2 fun α h1 h2 => absurd (hl α h1) (not_lt.2 (hr α h2).le)
  have ker : ∀ {M : Finset (Fin d →₀ ℕ)} {n : ℕ} {X : Fin n → Fin d → ℝ},
      (∀ c : (Fin d →₀ ℕ) → ℝ, (∀ j a, ∑ α ∈ M, c α * F a α * mon (X j) α = 0) → ∀ α ∈ M, c α = 0) → LinearMap.ker (dataMap F M X) = ⊥ := by
    intro M n X H
    rw [LinearMap.ker_eq_bot']
    intro c hc
    funext α
    have := H (fun β => if hβ : β ∈ M then c ⟨β, hβ⟩ else 0) (fun j a => by
      rw [← sum_coe_sort M]
      simpa [dataMap] using congrFun hc (j, a)) α.1 α.2
    simpa using this
  obtain ⟨k1, hk1, a1⟩ := (dataMap F M₁ X₁).exists_antilipschitzWith (ker H₁)
  obtain ⟨k2, hk2, a2⟩ := (dataMap F M₂ X₂).exists_antilipschitzWith (ker H₂)
  set B1 := ‖(dataMap F M₂ X₁).toContinuousLinearMap‖
  set B2 := ‖(dataMap F M₁ X₂).toContinuousLinearMap‖
  obtain ⟨δ1, hδ1, g1⟩ := exists_gap M₁ (fun α => c₀ - dotE lam α) fun α hα => sub_pos.2 (hl α hα)
  obtain ⟨δ2, hδ2, g2⟩ := exists_gap M₂ (fun α => dotE lam α - c₀) fun α hα => sub_pos.2 (hr α hα)
  set K : ℝ := k2 * B2 * (k1 * B1) with hK
  have hK0 : 0 ≤ K := by positivity
  set s : ℝ := (K + 1) / δ2 with hs
  have hs0 : 0 < s := by positivity
  refine ⟨Fin.append X₁ fun j i => Real.exp (s * lam i) * X₂ j i, fun j i => ?_, fun c hc => ?_⟩
  · refine Fin.addCases (fun j => ?_) (fun j => ?_) j
    · simpa using hX₁ j i
    · simpa using mul_pos (Real.exp_pos _) (hX₂ j i)
  -- the two halves of the coefficients, and their rescaled versions
  set c1 : M₁ → ℝ := fun α => c α.1 with hc1
  set c2 : M₂ → ℝ := fun α => c α.1 with hc2
  set b1 : M₁ → ℝ := fun α => Real.exp (s * (dotE lam α.1 - c₀)) * c α.1 with hb1
  set b2 : M₂ → ℝ := fun α => Real.exp (s * (dotE lam α.1 - c₀)) * c α.1 with hb2
  have e1 : dataMap F M₁ X₁ c1 = -(dataMap F M₂ X₁ c2) := by
    funext q
    have := hc (Fin.castAdd n₂ q.1) q.2
    rw [Fin.append_left, sum_union hdisj, ← sum_coe_sort M₁, ← sum_coe_sort M₂] at this
    exact eq_neg_of_add_eq_zero_left this
  have e2 : dataMap F M₂ X₂ b2 = -(dataMap F M₁ X₂ b1) := by
    funext q
    have := hc (Fin.natAdd n₁ q.1) q.2
    rw [Fin.append_right, sum_union hdisj, ← sum_coe_sort M₁, ← sum_coe_sort M₂] at this
    simp only [mon_scale] at this
    have h' := congrArg (fun r => Real.exp (-(s * c₀)) * r) this
    simp only [mul_add, mul_zero, mul_sum] at h'
    have t : ∀ α : Fin d →₀ ℕ, Real.exp (-(s * c₀)) * (c α * F q.2 α * (Real.exp (s * dotE lam α) * mon (X₂ q.1) α)) =
        Real.exp (s * (dotE lam α - c₀)) * c α * F q.2 α * mon (X₂ q.1) α := fun α => by
      rw [show s * (dotE lam α - c₀) = -(s * c₀) + s * dotE lam α by ring, Real.exp_add]; ring
    simp only [t] at h'
    exact eq_neg_of_add_eq_zero_right h'
  have n1 : ‖c1‖ ≤ k1 * B1 * ‖c2‖ := by
    have h := a1.le_mul_dist c1 0
    rw [map_zero, dist_zero_right, dist_zero_right, e1, norm_neg] at h
    calc _ ≤ _ := h
      _ ≤ k1 * (B1 * ‖c2‖) := mul_le_mul_of_nonneg_left ((dataMap F M₂ X₁).toContinuousLinearMap.le_opNorm c2) k1.2
      _ = _ := by ring
  have n2 : ‖b2‖ ≤ k2 * B2 * ‖b1‖ := by
    have h := a2.le_mul_dist b2 0
    rw [map_zero, dist_zero_right, dist_zero_right, e2, norm_neg] at h
    calc _ ≤ _ := h
      _ ≤ k2 * (B2 * ‖b1‖) := mul_le_mul_of_nonneg_left ((dataMap F M₁ X₂).toContinuousLinearMap.le_opNorm b1) k2.2
      _ = _ := by ring
  have n3 : ‖b1‖ ≤ ‖c1‖ := by
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun α => ?_
    rw [hb1, norm_mul, Real.norm_of_nonneg (Real.exp_pos _).le]
    refine (mul_le_of_le_one_left (norm_nonneg _) (Real.exp_le_one_iff.2 ?_)).trans (norm_le_pi_norm c1 α)
    nlinarith [hl α.1 α.2]
  have n4 : Real.exp (K + 1) * ‖c2‖ ≤ ‖b2‖ := by
    rw [← le_div_iff₀' (Real.exp_pos _)]
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun α => ?_
    rw [le_div_iff₀' (Real.exp_pos _)]
    refine le_trans ?_ (norm_le_pi_norm b2 α)
    rw [hb2, norm_mul, Real.norm_of_nonneg (Real.exp_pos _).le]
    refine mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 ?_) (norm_nonneg _)
    have := g2 α.1 α.2
    calc K + 1 = s * δ2 := by rw [hs]; field_simp
      _ ≤ _ := mul_le_mul_of_nonneg_left this hs0.le
  have hz : ‖c2‖ = 0 := by
    have h1 : Real.exp (K + 1) * ‖c2‖ ≤ K * ‖c2‖ := by
      calc _ ≤ ‖b2‖ := n4
        _ ≤ k2 * B2 * ‖b1‖ := n2
        _ ≤ k2 * B2 * (k1 * B1 * ‖c2‖) := mul_le_mul_of_nonneg_left (n3.trans n1) (by positivity)
        _ = K * ‖c2‖ := by rw [hK]; ring
    have h2 := Real.add_one_le_exp (K + 1)
    nlinarith [norm_nonneg c2]
  have z2 : c2 = 0 := norm_eq_zero.1 hz
  have z1 : c1 = 0 := norm_le_zero_iff.1 (by rw [hz, mul_zero] at n1; exact n1)
  intro α hα
  rcases mem_union.1 hα with h | h
  · exact congrFun z1 ⟨α, h⟩
  · exact congrFun z2 ⟨α, h⟩

lemma cov_empty : Cov F ∅ 0 := ⟨fun j => j.elim0, fun j => j.elim0, by simp⟩

/-- One point covers a group whose data can take any values. -/
lemma cov_group {E : Finset (Fin d →₀ ℕ)} (h : ∀ μ : (Fin d →₀ ℕ) → ℝ, ∃ g : κ → ℝ, ∀ α ∈ E, ∑ a, g a * F a α = μ α) : Cov F E 1 := by
  classical
  refine ⟨fun _ _ => 1, fun _ _ => one_pos, fun c hc β hβ => ?_⟩
  obtain ⟨g, hg⟩ := h fun α => if α = β then 1 else 0
  have h0 : ∀ a, ∑ α ∈ E, c α * F a α = 0 := fun a => by simpa [mon] using hc 0 a
  calc c β = ∑ α ∈ E, c α * (if α = β then 1 else 0) := by simp [hβ]
    _ = ∑ α ∈ E, c α * ∑ a, g a * F a α := sum_congr rfl fun α hα => by rw [hg α hα]
    _ = ∑ a, g a * ∑ α ∈ E, c α * F a α := by
        simp only [mul_sum]; rw [sum_comm]; exact sum_congr rfl fun a _ => sum_congr rfl fun α _ => by ring
    _ = 0 := by simp [h0]

lemma cov_mono_points {M : Finset (Fin d →₀ ℕ)} {n n' : ℕ} (h : Cov F M n) (hn : n ≤ n') : Cov F M n' := by
  obtain ⟨X, hX, H⟩ := h
  refine ⟨fun j => if hj : j.1 < n then X ⟨j.1, hj⟩ else fun _ => 1, fun j i => ?_, fun c hc => H c fun j a => ?_⟩
  · by_cases hj : j.1 < n
    · simpa [hj] using hX _ i
    · simp [hj]
  · simpa using hc ⟨j.1, j.2.trans_le hn⟩ a

lemma cov_subset {M M' : Finset (Fin d →₀ ℕ)} {n : ℕ} (h : Cov F M n) (hs : M' ⊆ M) : Cov F M' n := by
  classical
  obtain ⟨X, hX, H⟩ := h
  refine ⟨X, hX, fun c hc α hα => ?_⟩
  have := H (fun β => if β ∈ M' then c β else 0) (fun j a => by
    rw [← sum_subset hs fun β _ hβ => by simp [hβ]]
    rw [← hc j a]
    exact sum_congr rfl fun β hβ => by simp [hβ]) α (hs hα)
  simpa [hα] using this

/-- Slices by one coordinate, in blocks of width `q`, are covered separately. -/
lemma cov_slices [DecidableEq (Fin d →₀ ℕ)] (i : Fin d) {q : ℕ} (hq : 0 < q) (f : ℕ → ℕ) (N : ℕ) : ∀ M : Finset (Fin d →₀ ℕ),
    (∀ v < N, Cov F (M.filter fun α => α i / q = v) (f v)) → Cov F (M.filter fun α => α i / q < N) (∑ v ∈ range N, f v) := by
  induction N with
  | zero => intro M _; simpa using cov_empty (F := F)
  | succ N ih =>
    intro M h
    have h1 := ih M fun v hv => h v (hv.trans (Nat.lt_succ_self N))
    have h2 := h N (Nat.lt_succ_self N)
    have hdot : ∀ α : Fin d →₀ ℕ, dotE (Pi.single i (1:ℝ)) α = α i := fun α => by simp [dotE, Pi.single_apply]
    have := cov_cut h1 h2 (Pi.single i 1) ((q * N : ℕ) - 1 / 2 : ℝ) (fun α hα => ?_) fun α hα => ?_
    · rw [sum_range_succ]
      convert this using 1
      ext α; simp only [mem_filter, mem_union, Nat.lt_succ_iff_lt_or_eq]; tauto
    · rw [hdot]
      have h3 : α i < q * N := by rw [mul_comm]; exact (Nat.div_lt_iff_lt_mul hq).1 (mem_filter.1 hα).2
      have : ((α i : ℕ) : ℝ) + 1 ≤ (q * N : ℕ) := by exact_mod_cast h3
      linarith
    · rw [hdot]
      have h3 : q * N ≤ α i := by rw [mul_comm]; exact (Nat.le_div_iff_mul_le hq).1 (mem_filter.1 hα).2.ge
      have : ((q * N : ℕ) : ℝ) ≤ α i := by exact_mod_cast h3
      linarith

end DerivativeWorth
