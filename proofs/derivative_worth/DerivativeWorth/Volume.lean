import DerivativeWorth.Batch
import DerivativeWorth.Defs
import Mathlib.LinearAlgebra.Matrix.AbsoluteValue
import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.Analysis.InnerProductSpace.Projection.Submodule
import Mathlib.Data.Fin.Tuple.Sort

/-! Volumes. Numbers observed one after another are vectors; the posterior standard deviations at the moment of purchase multiply up to the volume of the box they
span. If the vectors lie in a flat ellipsoid (few long axes, the others shorter and shorter), that volume is small (Samuel Roberts's picture). -/

open Metric Set Module Finset

namespace DerivativeWorth

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

local notation "⟪" x ", " y "⟫" => inner ℝ x y

instance {n : ℕ} (v : Fin n → H) (j : Fin n) : FiniteDimensional ℝ (Submodule.span ℝ (earlier v j)) :=
  FiniteDimensional.span_of_finite ℝ ((Set.toFinite _).image _)

/-- The product of the distances is a determinant. -/
lemma exists_det {n : ℕ} (v : Fin n → H) : ∃ q : Fin n → H, (∀ j, ‖q j‖ ≤ 1) ∧
    (Matrix.of fun i j => (⟪v i, q j⟫ : ℝ)).det = ∏ j, infDist (v j) (Submodule.span ℝ (earlier v j) : Set H) := by
  set r : Fin n → H := fun j => v j - (Submodule.span ℝ (earlier v j)).starProjection (v j) with hr
  have horth : ∀ j, r j ∈ (Submodule.span ℝ (earlier v j))ᗮ := fun j => Submodule.sub_starProjection_mem_orthogonal _
  refine ⟨fun j => ‖r j‖⁻¹ • r j, fun j => ?_, ?_⟩
  · rw [norm_smul, norm_inv, norm_norm]; exact inv_mul_le_one
  rw [Matrix.det_of_isLowerTriangular]
  · refine Finset.prod_congr rfl fun j _ => ?_
    have h1 : (⟪v j, r j⟫ : ℝ) = ‖r j‖ * ‖r j‖ := by
      have h2 : v j = r j + (Submodule.span ℝ (earlier v j)).starProjection (v j) := (sub_add_cancel _ _).symm
      conv_lhs => rw [h2]
      rw [inner_add_left, (Submodule.mem_orthogonal _ _).1 (horth j) _ (Submodule.starProjection_apply_mem _ _), add_zero, real_inner_self_eq_norm_mul_norm]
    rw [← Submodule.dist_starProjection_eq_infDist, dist_eq_norm, Matrix.of_apply, real_inner_smul_right, h1]
    change ‖r j‖⁻¹ * (‖r j‖ * ‖r j‖) = ‖r j‖
    rcases eq_or_ne ‖r j‖ 0 with h | h
    · simp [h]
    · rw [← mul_assoc, inv_mul_cancel₀ h, one_mul]
  · intro i j hij
    have hij' : i < j := hij
    rw [Matrix.of_apply, real_inner_smul_right, (Submodule.mem_orthogonal _ _).1 (horth j) _ (Submodule.subset_span ⟨i, hij', rfl⟩), mul_zero]

/-- A determinant whose rows lie in a flat ellipsoid: row `i` is `∑ b, t ^ k b • c i b • w b`. -/
lemma det_flat {n : ℕ} {β : Type*} [Fintype β] (k : β → ℕ) {t R : ℝ} (ht : 0 < t) (ht1 : t ≤ 1) (hR : 0 ≤ R) {s : ℕ}
    (hs : ∀ f : Fin n → β, Function.Injective f → s ≤ ∑ i, k (f i)) (c : Fin n → β → ℝ) (hc : ∀ i b, |c i b| ≤ R) (w : β → Fin n → ℝ)
    (hw : ∀ b j, |w b j| ≤ R) :
    |(Matrix.of fun i j => ∑ b, t ^ k b * c i b * w b j).det| ≤ (Fintype.card β) ^ n * (R ^ n * (n.factorial * R ^ n)) * t ^ s := by
  classical
  have e : (Matrix.of fun i j => ∑ b, t ^ k b * c i b * w b j).det =
      ∑ f : Fin n → β, (∏ i, t ^ k (f i) * c i (f i)) * (Matrix.of fun i => w (f i)).det := by
    have h1 := (Matrix.detRowAlternating (n := Fin n) (R := ℝ)).toMultilinearMap.map_sum (fun i b => (t ^ k b * c i b) • w b)
    have h2 : (Matrix.of fun i j => ∑ b, t ^ k b * c i b * w b j) = fun i => ∑ b, (t ^ k b * c i b) • w b := by
      funext i j; simp [Finset.sum_apply]
    rw [h2]
    refine h1.trans (Finset.sum_congr rfl fun f _ => ?_)
    exact (Matrix.detRowAlternating (n := Fin n) (R := ℝ)).toMultilinearMap.map_smul_univ (fun i => t ^ k (f i) * c i (f i)) fun i => w (f i)
  rw [e]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  have hb : ∀ f : Fin n → β, |(∏ i, t ^ k (f i) * c i (f i)) * (Matrix.of fun i => w (f i)).det| ≤ R ^ n * (n.factorial * R ^ n) * t ^ s := fun f => by
    by_cases hf : Function.Injective f
    · have h1 : |∏ i, t ^ k (f i) * c i (f i)| ≤ t ^ s * R ^ n := by
        rw [Finset.prod_mul_distrib, abs_mul, Finset.prod_pow_eq_pow_sum, abs_of_pos (by positivity)]
        refine mul_le_mul (pow_le_pow_of_le_one ht.le ht1 (hs f hf)) ?_ (abs_nonneg _) (by positivity)
        rw [Finset.abs_prod]
        calc ∏ i, |c i (f i)| ≤ ∏ _i : Fin n, R := by gcongr with i; exact hc i (f i)
          _ = R ^ n := by simp
      have h2 : |(Matrix.of fun i => w (f i)).det| ≤ n.factorial * R ^ n := by
        have := Matrix.det_le (A := Matrix.of fun i => w (f i)) (abv := AbsoluteValue.abs) (x := R) fun i j => hw (f i) j
        simpa [nsmul_eq_mul] using this
      rw [abs_mul]
      calc _ ≤ (t ^ s * R ^ n) * (n.factorial * R ^ n) := mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
        _ = _ := by ring
    · obtain ⟨i, j, hij, hne⟩ : ∃ i j, f i = f j ∧ i ≠ j := by simpa [Function.Injective] using hf
      rw [Matrix.det_zero_of_row_eq hne (by funext x; simp [hij]), mul_zero, abs_zero]
      positivity
  refine (Finset.sum_le_sum fun f _ => hb f).trans (le_of_eq ?_)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_fin, nsmul_eq_mul]
  push_cast; ring

/-- More distinct axes than there are long ones: the sum of the exponents. The long axes are `β`, exponents at most `m`; all others have `m + 1`. -/
lemma exponents {β : Type*} [Fintype β] (k : β → ℕ) {m n : ℕ} (hk : ∀ b, k b ≤ m) (hn : n = Fintype.card β + 1) (f : Fin n → β ⊕ Fin n) (hf : Function.Injective f) :
    ∑ b, k b + (m + 1) ≤ ∑ i, Sum.elim k (fun _ => m + 1) (f i) := by
  classical
  set k' : β ⊕ Fin n → ℕ := Sum.elim k fun _ => m + 1
  set A : Finset (β ⊕ Fin n) := Finset.univ.map Function.Embedding.inl
  set S : Finset (β ⊕ Fin n) := Finset.univ.map ⟨f, hf⟩
  have hA : ∑ b, k b = ∑ x ∈ A, k' x := by simp [A, k']
  have hS : ∑ i, k' (f i) = ∑ x ∈ S, k' x := by simp [S]
  have cS : S.card = A.card + 1 := by simp [S, A, hn]
  rw [hA, hS, ← Finset.sum_inter_add_sum_sdiff A S, ← Finset.sum_inter_add_sum_sdiff S A, Finset.inter_comm S A, add_assoc]
  have h1 : ∑ x ∈ A \ S, k' x ≤ (A \ S).card * m := by
    rw [← smul_eq_mul]; refine Finset.sum_le_card_nsmul _ _ _ fun x hx => ?_
    obtain ⟨b, -, rfl⟩ := Finset.mem_map.1 (Finset.mem_sdiff.1 hx).1; exact hk b
  have h2 : (S \ A).card * (m + 1) ≤ ∑ x ∈ S \ A, k' x := by
    rw [← smul_eq_mul]; refine Finset.card_nsmul_le_sum _ _ _ fun x hx => ?_
    rcases x with b | i
    · exact absurd (Finset.mem_map.2 ⟨b, Finset.mem_univ _, rfl⟩) (Finset.mem_sdiff.1 hx).2
    · exact le_rfl
  have h3 : (S \ A).card = (A \ S).card + 1 := by
    have a1 := Finset.card_sdiff_add_card_inter S A
    have a2 := Finset.card_sdiff_add_card_inter A S
    rw [Finset.inter_comm] at a2; omega
  rw [h3] at h2
  nlinarith

/-- **The box in the ellipsoid.** One more vector than there are long axes, all in the ellipsoid up to `t ^ (m + 1)`: the distances multiply to at most a constant times
the product of the axes. -/
theorem prod_infDist_le {β : Type*} [Fintype β] (k : β → ℕ) {m n : ℕ} (hk : ∀ b, k b ≤ m) (hn : n = Fintype.card β + 1) {R : ℝ} (hR : 1 ≤ R) :
    ∃ C : ℝ, 0 < C ∧ ∀ (u : β → H), (∀ b, ‖u b‖ ≤ R) → ∀ t, 0 < t → t ≤ 1 → ∀ (v : Fin n → H) (c : Fin n → β → ℝ), (∀ i b, |c i b| ≤ R) →
      (∀ i, ‖v i - ∑ b, (t ^ k b * c i b) • u b‖ ≤ R * t ^ (m + 1)) →
      ∏ j, infDist (v j) (Submodule.span ℝ (earlier v j) : Set H) ≤ C * t ^ (∑ b, k b + (m + 1)) := by
  classical
  refine ⟨(Fintype.card (β ⊕ Fin n)) ^ n * (R ^ n * (n.factorial * R ^ n)), ?_, fun u hu t ht ht1 v c hc hv => ?_⟩
  · have : 0 < Fintype.card (β ⊕ Fin n) := by rw [Fintype.card_sum, Fintype.card_fin]; omega
    positivity
  obtain ⟨q, hq, hdet⟩ := exists_det v
  set e : Fin n → H := fun i => v i - ∑ b, (t ^ k b * c i b) • u b with he
  have hR0 : 0 ≤ R := by linarith
  have h := det_flat (n := n) (Sum.elim k fun _ : Fin n => m + 1) ht ht1 hR0 (exponents k hk hn)
    (fun i => Sum.elim (c i) fun i' => if i' = i then 1 else 0)
    (fun i b => by
      rcases b with b | i'
      · exact hc i b
      · simp only [Sum.elim_inr]; split_ifs <;> simp <;> linarith)
    (Sum.elim (fun b j => ⟪u b, q j⟫) fun i j => (t ^ (m + 1))⁻¹ * ⟪e i, q j⟫)
    (fun b j => by
      have hin : ∀ x : H, |(⟪x, q j⟫ : ℝ)| ≤ ‖x‖ := fun x => (abs_real_inner_le_norm _ _).trans (mul_le_of_le_one_right (norm_nonneg _) (hq j))
      rcases b with b | i
      · exact (hin _).trans (hu b)
      · simp only [Sum.elim_inr]
        rw [abs_mul, abs_of_pos (by positivity), inv_mul_le_iff₀ (by positivity), mul_comm]
        exact (hin _).trans (hv i))
  have hM : (Matrix.of fun i j => (⟪v i, q j⟫ : ℝ)) = Matrix.of fun i j => ∑ b : β ⊕ Fin n, t ^ (Sum.elim k (fun _ : Fin n => m + 1) b) *
      (Sum.elim (c i) (fun i' => if i' = i then 1 else 0) b) * (Sum.elim (fun b j => (⟪u b, q j⟫ : ℝ)) (fun i j => (t ^ (m + 1))⁻¹ * ⟪e i, q j⟫) b j) := by
    funext i j
    simp only [Matrix.of_apply, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, mul_ite, mul_one, mul_zero, ite_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true]
    have hvi : v i = ∑ b, (t ^ k b * c i b) • u b + e i := (add_sub_cancel _ _).symm
    conv_lhs => rw [hvi]
    rw [inner_add_left, sum_inner, ← mul_assoc, mul_inv_cancel₀ (by positivity), one_mul]
    congr 1
    exact Finset.sum_congr rfl fun b _ => by rw [real_inner_smul_left]
  rw [← hM, hdet] at h
  exact (le_abs_self _).trans h

/-- The exponents in increasing order: the `j`-th one is a degree `e j` with more than `j` shapes up to it. -/
lemma exists_degrees (d m : ℕ) : ∃ e : Fin ((m + d).choose d) → ℕ, (∀ j, e j ≤ m ∧ j.1 < (e j + d).choose d) ∧
    ∑ j, e j = ∑ b : shapes d m, ∑ i, b.1 i := by
  classical
  set D := (m + d).choose d
  let q : Fin D ≃ shapes d m := (finCongr (card_shapes d m).symm).trans (shapes d m).equivFin.symm
  set g : Fin D → ℕ := fun j => ∑ i, (q j).1 i with hg
  refine ⟨g ∘ Tuple.sort g, fun j => ⟨mem_shapes.1 (q _).2, ?_⟩, ?_⟩
  · have hm := Tuple.monotone_sort g
    rw [← card_shapes]
    have : (Finset.univ.filter fun i : Fin D => i ≤ j).card ≤ (shapes d ((g ∘ Tuple.sort g) j)).card := by
      refine Finset.card_le_card_of_injOn (fun i => (q (Tuple.sort g i)).1) (fun i hi => ?_) fun i _ i' _ h => ?_
      · exact mem_shapes.2 (hm (Finset.mem_filter.1 hi).2)
      · exact (Tuple.sort g).injective (q.injective (Subtype.ext h))
    have c : (Finset.univ.filter fun i : Fin D => i ≤ j).card = j.1 + 1 := by
      rw [show (Finset.univ.filter fun i : Fin D => i ≤ j) = Finset.Iic j by ext; simp, Fin.card_Iic]
    omega
  · rw [← Equiv.sum_comp q fun b : shapes d m => ∑ i, b.1 i, ← Equiv.sum_comp (Tuple.sort g) g]; rfl

end DerivativeWorth
