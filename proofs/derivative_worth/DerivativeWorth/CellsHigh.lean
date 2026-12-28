import DerivativeWorth.Grid

/-! Cells for derivatives of any order along one or two of the inputs. -/

open Finset

namespace DerivativeWorth

/-- Falling factorials `x (x - 1) ... (x - q + 1)`. -/
def ff (q x : ℕ) : ℝ := (x.descFactorial q : ℝ)

lemma ff_mul (q x : ℕ) (s : ℝ) : ((x : ℝ) - s) * ff q x = ff (q + 1) x + (q - s) * ff q x := by
  unfold ff
  rw [Nat.descFactorial_succ]
  rcases le_or_gt q x with h | h
  · push_cast [Nat.cast_sub h]; ring
  · rw [Nat.descFactorial_of_lt h]; simp

/-- Polynomials of total degree at most `p` in two integers. -/
def Pol2 (p : ℕ) : Submodule ℝ (ℕ → ℕ → ℝ) :=
  Submodule.span ℝ (Set.range fun a : {a : ℕ × ℕ // a ∈ (range (p + 1) ×ˢ range (p + 1)).filter fun a => a.1 + a.2 ≤ p} =>
    fun x y => ff a.1.1 x * ff a.1.2 y)

lemma ff_mem {p a b : ℕ} (h : a + b ≤ p) : (fun x y => ff a x * ff b y) ∈ Pol2 p :=
  Submodule.subset_span ⟨⟨(a, b), by simp; omega⟩, rfl⟩

lemma pol2_mono {p p' : ℕ} (h : p ≤ p') : Pol2 p ≤ Pol2 p' := by
  refine Submodule.span_le.2 ?_
  rintro _ ⟨⟨a, ha⟩, rfl⟩
  exact ff_mem ((mem_filter.1 ha).2.trans h)

lemma mul_mem_x {p : ℕ} {f : ℕ → ℕ → ℝ} (hf : f ∈ Pol2 p) (s : ℝ) : (fun (x y : ℕ) => ((x : ℝ) - s) * f x y) ∈ Pol2 (p + 1) := by
  induction hf using Submodule.span_induction with
  | mem f hf =>
    obtain ⟨⟨a, ha⟩, rfl⟩ := hf
    have h := (mem_filter.1 ha).2
    have e : (fun (x y : ℕ) => ((x : ℝ) - s) * (ff a.1 x * ff a.2 y)) =
        (fun x y => ff (a.1 + 1) x * ff a.2 y) + (a.1 - s) • fun x y => ff a.1 x * ff a.2 y := by
      funext x y
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      rw [← mul_assoc, ff_mul]; ring
    show (fun (x y : ℕ) => ((x : ℝ) - s) * (ff a.1 x * ff a.2 y)) ∈ _
    rw [e]
    exact Submodule.add_mem _ (ff_mem (by omega)) (Submodule.smul_mem _ _ (ff_mem (by omega)))
  | zero =>
    have : (fun (x y : ℕ) => ((x : ℝ) - s) * (0 : ℕ → ℕ → ℝ) x y) = 0 := by funext x y; simp
    rw [this]; exact Submodule.zero_mem _
  | add f g _ _ hf hg => convert Submodule.add_mem _ hf hg using 1; funext x y; simp [mul_add]
  | smul c f _ hf => convert Submodule.smul_mem _ c hf using 1; funext x y; simp; ring

lemma mul_mem_y {p : ℕ} {f : ℕ → ℕ → ℝ} (hf : f ∈ Pol2 p) (s : ℝ) : (fun (x y : ℕ) => ((y : ℝ) - s) * f x y) ∈ Pol2 (p + 1) := by
  induction hf using Submodule.span_induction with
  | mem f hf =>
    obtain ⟨⟨a, ha⟩, rfl⟩ := hf
    have h := (mem_filter.1 ha).2
    have e : (fun (x y : ℕ) => ((y : ℝ) - s) * (ff a.1 x * ff a.2 y)) =
        (fun x y => ff a.1 x * ff (a.2 + 1) y) + (a.2 - s) • fun x y => ff a.1 x * ff a.2 y := by
      funext x y
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      rw [mul_left_comm, ff_mul]; ring
    show (fun (x y : ℕ) => ((y : ℝ) - s) * (ff a.1 x * ff a.2 y)) ∈ _
    rw [e]
    exact Submodule.add_mem _ (ff_mem (by omega)) (Submodule.smul_mem _ _ (ff_mem (by omega)))
  | zero =>
    have : (fun (x y : ℕ) => ((y : ℝ) - s) * (0 : ℕ → ℕ → ℝ) x y) = 0 := by funext x y; simp
    rw [this]; exact Submodule.zero_mem _
  | add f g _ _ hf hg => convert Submodule.add_mem _ hf hg using 1; funext x y; simp [mul_add]
  | smul c f _ hf => convert Submodule.smul_mem _ c hf using 1; funext x y; simp; ring

lemma const_mem (p : ℕ) (c : ℝ) : (fun _ _ => c) ∈ Pol2 p := by
  convert Submodule.smul_mem (Pol2 p) c (ff_mem (p := p) (a := 0) (b := 0) (by omega)) using 1
  funext x y; simp [ff]

/-- A polynomial of degree `p` in `x` alone through `p + 1` values. -/
lemma interp_row (p : ℕ) : ∀ (u : ℕ → ℕ), Set.InjOn u {i | i ≤ p} → ∀ ν : ℕ → ℝ,
    ∃ f ∈ Pol2 p, (∀ x y y', f x y = f x y') ∧ ∀ i ≤ p, ∀ y, f (u i) y = ν i := by
  induction p with
  | zero => intro u _ ν; exact ⟨fun _ _ => ν 0, const_mem 0 _, fun _ _ _ => rfl, fun i hi _ => by rw [Nat.le_zero.1 hi]⟩
  | succ p ih =>
    intro u hu ν
    have hne : ∀ i ≤ p, (u (i + 1) : ℝ) - u 0 ≠ 0 := fun i hi h => by
      have : u (i + 1) = u 0 := by exact_mod_cast sub_eq_zero.1 h
      have := hu (show i + 1 ≤ p + 1 by omega) (show 0 ≤ p + 1 by omega) this
      omega
    obtain ⟨f, hf, hc, hv⟩ := ih (fun i => u (i + 1)) (fun i hi j hj h => by
      have := hu (show i + 1 ≤ p + 1 from Nat.succ_le_succ hi) (show j + 1 ≤ p + 1 from Nat.succ_le_succ hj) h
      omega) fun i => (ν (i + 1) - ν 0) / (u (i + 1) - u 0)
    refine ⟨fun (x y : ℕ) => ν 0 + ((x : ℝ) - u 0) * f x y, Submodule.add_mem _ (const_mem _ _) (mul_mem_x hf _), fun x y y' => by simp only [hc x y y'], ?_⟩
    intro i hi y
    rcases Nat.eq_zero_or_pos i with rfl | hpos
    · simp
    · obtain ⟨j, rfl⟩ : ∃ j, i = j + 1 := ⟨i - 1, by omega⟩
      have h1 := hv j (by omega) y
      simp only at h1 ⊢
      rw [h1, mul_div_cancel₀ _ (hne j (by omega))]; ring

/-- A polynomial of total degree `p` through any values on a triangle. -/
lemma interp_triangle (p : ℕ) : ∀ (u v : ℕ → ℕ), Set.InjOn u {i | i ≤ p} → Set.InjOn v {i | i ≤ p} → ∀ ν : ℕ → ℕ → ℝ,
    ∃ f ∈ Pol2 p, ∀ i j, i + j ≤ p → f (u i) (v j) = ν i j := by
  induction p with
  | zero => intro u v _ _ ν; exact ⟨fun _ _ => ν 0 0, const_mem 0 _, fun i j h => by rw [show i = 0 by omega, show j = 0 by omega]⟩
  | succ p ih =>
    intro u v hu hv ν
    obtain ⟨f₀, hf₀, hc₀, hv₀⟩ := interp_row (p + 1) u hu fun i => ν i 0
    have hne : ∀ j ≤ p, (v (j + 1) : ℝ) - v 0 ≠ 0 := fun j hj h => by
      have : v (j + 1) = v 0 := by exact_mod_cast sub_eq_zero.1 h
      have := hv (show j + 1 ≤ p + 1 by omega) (show 0 ≤ p + 1 by omega) this
      omega
    obtain ⟨f, hf, hfv⟩ := ih u (fun j => v (j + 1)) (hu.mono fun i (hi : i ≤ p) => show i ≤ p + 1 by omega)
      (fun i hi j hj h => by
        have := hv (show i + 1 ≤ p + 1 from Nat.succ_le_succ hi) (show j + 1 ≤ p + 1 from Nat.succ_le_succ hj) h
        omega) fun i j => (ν i (j + 1) - ν i 0) / (v (j + 1) - v 0)
    refine ⟨fun (x y : ℕ) => f₀ x y + ((y : ℝ) - v 0) * f x y, Submodule.add_mem _ hf₀ (mul_mem_y hf _), fun i j hij => ?_⟩
    rcases Nat.eq_zero_or_pos j with rfl | hpos
    · simp [hv₀ i (by omega)]
    · obtain ⟨j, rfl⟩ : ∃ k, j = k + 1 := ⟨j - 1, by omega⟩
      have h1 := hfv i j (by omega)
      simp only at h1 ⊢
      rw [h1, hv₀ i (by omega), mul_div_cancel₀ _ (hne j (by omega))]; ring

variable {d : ℕ}

/-- Weights of those derivatives. -/
def wTwo (p : ℕ) (i₀ i₁ : Fin d) (a : Pairs p) (α : Fin d →₀ ℕ) : ℝ := ff a.1.1 (α i₀) * ff a.1.2 (α i₁)

/-- Weights of the derivatives of order at most `p` along input `i₀`. -/
def wOne (p : ℕ) (i₀ : Fin d) (a : Fin (p + 1)) (α : Fin d →₀ ℕ) : ℝ := ff a.1 (α i₀)

lemma cov_of_pol2 {p : ℕ} {i₀ i₁ : Fin d} {E : Finset (Fin d →₀ ℕ)}
    (h : ∀ μ : (Fin d →₀ ℕ) → ℝ, ∃ f ∈ Pol2 p, ∀ α ∈ E, f (α i₀) (α i₁) = μ α) : Cov (wTwo p i₀ i₁) E 1 := by
  refine cov_group fun μ => ?_
  obtain ⟨f, hf, hv⟩ := h μ
  obtain ⟨g, hg⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 hf
  refine ⟨g, fun α hα => ?_⟩
  rw [← hv α hα, ← hg]
  simp [wTwo, Finset.sum_apply]

/-- **Two inputs, any order:** a `(p + 2) × (p + 1)` block is two triangles, so two points cover it without waste. -/
theorem hasCell_two (p : ℕ) {i₀ i₁ : Fin d} (h01 : i₀ ≠ i₁) :
    HasCell (wTwo p i₀ i₁) (fun i => if i = i₀ then p + 2 else if i = i₁ then p + 1 else 1) 2 := by
  classical
  intro E b hE
  have hx : ∀ α ∈ E, b i₀ * (p + 2) ≤ α i₀ ∧ α i₀ < b i₀ * (p + 2) + (p + 2) := fun α hα => by
    have := (hE α).1 hα i₀
    simp only [if_true] at this
    rw [← this]; exact ⟨Nat.div_mul_le_self _ _, Nat.lt_div_mul_add (by omega)⟩
  have hy : ∀ α ∈ E, b i₁ * (p + 1) ≤ α i₁ ∧ α i₁ < b i₁ * (p + 1) + (p + 1) := fun α hα => by
    have := (hE α).1 hα i₁
    simp only [h01.symm, if_true, if_false] at this
    rw [← this]; exact ⟨Nat.div_mul_le_self _ _, Nat.lt_div_mul_add (by omega)⟩
  have hdet : ∀ α ∈ E, ∀ β ∈ E, α i₀ = β i₀ → α i₁ = β i₁ → α = β := fun α hα β hβ h0 h1 => Finsupp.ext fun i => by
    by_cases hi0 : i = i₀
    · rw [hi0, h0]
    · by_cases hi1 : i = i₁
      · rw [hi1, h1]
      · have ha := (hE α).1 hα i
        have hb := (hE β).1 hβ i
        simp only [hi0, hi1, if_false, Nat.div_one] at ha hb
        rw [ha, hb]
  set A := b i₀ * (p + 2) with hA
  set B := b i₁ * (p + 1) with hB
  -- values on `E` as a function of the two coordinates
  have hval : ∀ (μ : (Fin d →₀ ℕ) → ℝ) , ∃ ν : ℕ → ℕ → ℝ, ∀ α ∈ E, ν (α i₀) (α i₁) = μ α := fun μ =>
    ⟨fun x y => if h : ∃ α ∈ E, α i₀ = x ∧ α i₁ = y then μ h.choose else 0, fun α hα => by
      have h : ∃ β ∈ E, β i₀ = α i₀ ∧ β i₁ = α i₁ := ⟨α, hα, rfl, rfl⟩
      simp only [dif_pos h]
      rw [hdet _ h.choose_spec.1 α hα h.choose_spec.2.1 h.choose_spec.2.2]⟩
  have hdot : ∀ α : Fin d →₀ ℕ, dotE (fun i => if i = i₀ then 1 else if i = i₁ then 1 else 0) α = α i₀ + α i₁ := fun α => by
    unfold dotE
    rw [← add_sum_erase _ _ (mem_univ i₀), ← add_sum_erase _ _ (mem_erase.2 ⟨h01.symm, mem_univ i₁⟩), sum_eq_zero]
    · simp [h01.symm]
    · intro i hi
      simp only [mem_erase] at hi
      simp [hi.1, hi.2.1]
  have h1 : Cov (wTwo p i₀ i₁) (E.filter fun α => α i₀ + α i₁ ≤ A + B + p) 1 := cov_of_pol2 fun μ => by
    obtain ⟨ν, hν⟩ := hval μ
    obtain ⟨f, hf, hfv⟩ := interp_triangle p (fun i => A + i) (fun j => B + j) (fun i _ j _ h => by simpa using h)
      (fun i _ j _ h => by simpa using h) fun i j => ν (A + i) (B + j)
    refine ⟨f, hf, fun α hα => ?_⟩
    obtain ⟨hαE, hs⟩ := mem_filter.1 hα
    have hx' := hx α hαE; have hy' := hy α hαE
    have := hfv (α i₀ - A) (α i₁ - B) (by omega)
    simp only [Nat.add_sub_cancel' hx'.1, Nat.add_sub_cancel' hy'.1] at this
    rw [this, hν α hαE]
  have h2 : Cov (wTwo p i₀ i₁) (E.filter fun α => ¬ α i₀ + α i₁ ≤ A + B + p) 1 := cov_of_pol2 fun μ => by
    obtain ⟨ν, hν⟩ := hval μ
    obtain ⟨f, hf, hfv⟩ := interp_triangle p (fun i => A + (p + 1) - i) (fun j => B + p - j)
      (fun i (hi : i ≤ p) j (hj : j ≤ p) h => by simp only at h; omega) (fun i (hi : i ≤ p) j (hj : j ≤ p) h => by simp only at h; omega)
      fun i j => ν (A + (p + 1) - i) (B + p - j)
    refine ⟨f, hf, fun α hα => ?_⟩
    obtain ⟨hαE, hs⟩ := mem_filter.1 hα
    have hx' := hx α hαE; have hy' := hy α hαE
    have := hfv (A + (p + 1) - α i₀) (B + p - α i₁) (by omega)
    simp only [show A + (p + 1) - (A + (p + 1) - α i₀) = α i₀ by omega, show B + p - (B + p - α i₁) = α i₁ by omega] at this
    rw [this, hν α hαE]
  have := cov_cut h1 h2 (fun i => if i = i₀ then 1 else if i = i₁ then 1 else 0) ((A + B + p : ℕ) + 1 / 2 : ℝ) (fun α hα => ?_) fun α hα => ?_
  · rwa [filter_union_filter_not_eq] at this
  · rw [hdot]
    have : ((α i₀ + α i₁ : ℕ) : ℝ) ≤ (A + B + p : ℕ) := by exact_mod_cast (mem_filter.1 hα).2
    push_cast at this ⊢; linarith
  · rw [hdot]
    have : ((A + B + p : ℕ) : ℝ) + 1 ≤ (α i₀ + α i₁ : ℕ) := by exact_mod_cast not_le.1 (mem_filter.1 hα).2
    push_cast at this ⊢; linarith

/-- **One input, any order:** `p + 1` exponents in a row are covered by one point. -/
theorem hasCell_one (p : ℕ) (i₀ : Fin d) : HasCell (wOne p i₀) (fun i => if i = i₀ then p + 1 else 1) 1 := by
  classical
  intro E b hE
  have hx : ∀ α ∈ E, b i₀ * (p + 1) ≤ α i₀ ∧ α i₀ < b i₀ * (p + 1) + (p + 1) := fun α hα => by
    have := (hE α).1 hα i₀
    simp only [if_true] at this
    rw [← this]; exact ⟨Nat.div_mul_le_self _ _, Nat.lt_div_mul_add (by omega)⟩
  have hdet : ∀ α ∈ E, ∀ β ∈ E, α i₀ = β i₀ → α = β := fun α hα β hβ h0 => Finsupp.ext fun i => by
    by_cases hi0 : i = i₀
    · rw [hi0, h0]
    · have ha := (hE α).1 hα i
      have hb := (hE β).1 hβ i
      simp only [hi0, if_false, Nat.div_one] at ha hb
      rw [ha, hb]
  refine cov_group fun μ => ?_
  obtain ⟨f, hf, hc, hv⟩ := interp_row p (fun i => b i₀ * (p + 1) + i) (fun i _ j _ h => by simpa using h)
    fun i => if h : ∃ α ∈ E, α i₀ = b i₀ * (p + 1) + i then μ h.choose else 0
  obtain ⟨g, hg⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 hf
  -- evaluate at `y = 0`, where only the pure derivatives remain
  refine ⟨fun a => g ⟨(a.1, 0), by simp; omega⟩, fun α hα => ?_⟩
  have hx' := hx α hα
  have h1 := hv (α i₀ - b i₀ * (p + 1)) (by omega) 0
  simp only [Nat.add_sub_cancel' hx'.1] at h1
  have h : ∃ β ∈ E, β i₀ = α i₀ := ⟨α, hα, rfl⟩
  rw [dif_pos h, hdet _ h.choose_spec.1 α hα h.choose_spec.2, ← hg] at h1
  rw [← h1]
  simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, wOne]
  symm
  refine sum_bij_ne_zero (fun a _ _ => ⟨a.1.1, (mem_range.1 (mem_product.1 (mem_filter.1 a.2).1).1)⟩) (fun _ _ _ => mem_univ _) ?_ ?_ ?_
  · intro a _ ha a' _ ha' h
    have h0 : ∀ a : Pairs p, g a * (ff a.1.1 (α i₀) * ff a.1.2 0) ≠ 0 → a.1.2 = 0 := fun a ha => by
      by_contra hne
      exact ha (by simp [ff, Nat.descFactorial_of_lt (Nat.pos_of_ne_zero hne)])
    refine Subtype.ext (Prod.ext (by simpa using h) (by rw [h0 a ha, h0 a' ha']))
  · intro a _ ha
    exact ⟨⟨(a.1, 0), by simp; omega⟩, mem_univ _, by simpa [ff] using ha, rfl⟩
  · intro a _ ha
    have h0 : a.1.2 = 0 := by
      by_contra hne
      exact ha (by simp [ff, Nat.descFactorial_of_lt (Nat.pos_of_ne_zero hne)])
    have e : a = ⟨(a.1.1, 0), by simpa using (mem_range.1 (mem_product.1 (mem_filter.1 a.2).1).1)⟩ := Subtype.ext (Prod.ext rfl h0)
    rw [e]; simp [ff]

end DerivativeWorth
