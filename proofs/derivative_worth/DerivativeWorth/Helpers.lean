import DerivativeWorth.Counting
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.InnerProductSpace.Calculus

/-! Derivatives along lists of directions: slices, scalings, exponentials, inner products. -/

open Filter Topology Set

namespace DerivativeWorth

variable {d : ℕ}

lemma listDeriv_slice {F : ℝ × (Fin d → ℝ) → ℝ} (ε : ℝ) (l : List (Fin d → ℝ)) :
    listDeriv l (fun z => F (ε, z)) = fun z => listDeriv (l.map fun v => ((0:ℝ), v)) F (ε, z) := by
  induction l with
  | nil => rfl
  | cons v l ih => funext z; simp [listDeriv, ih, lineDeriv]

lemma listDeriv_comp_smul (s : ℝ) (l : List (Fin d → ℝ)) (f : (Fin d → ℝ) → ℝ) (hf : ContDiff ℝ l.length f) :
    listDeriv l (fun x => f (s • x)) = fun x => s ^ l.length * listDeriv l f (s • x) := by
  induction l with
  | nil => simp [listDeriv]
  | cons v l ih =>
    have hd : Differentiable ℝ (listDeriv l f) := (listDeriv_contDiff (n := 1) l (hf.of_le (by simp [add_comm]))).differentiable (by simp)
    funext x
    simp only [listDeriv]
    rw [ih (hf.of_le (by simp))]
    have h1 := (hd (s • x)).lineDifferentiableAt (v := v) |>.hasLineDerivAt
    unfold HasLineDerivAt at h1
    have h2 : HasDerivAt (fun t : ℝ => listDeriv l f (s • x + (s * t) • v)) (s * lineDeriv ℝ (listDeriv l f) (s • x) v) 0 := by
      have hm : HasDerivAt (fun t : ℝ => s * t) s 0 := by simpa using (hasDerivAt_id (0:ℝ)).const_mul s
      have h1' : HasDerivAt (fun t : ℝ => listDeriv l f (s • x + t • v)) (lineDeriv ℝ (listDeriv l f) (s • x) v) (s * 0) := by simpa using h1
      simpa [Function.comp_def] using h1'.scomp (0:ℝ) hm
    have h3 : HasLineDerivAt ℝ (fun x => s ^ l.length * listDeriv l f (s • x)) (s ^ l.length * (s * lineDeriv ℝ (listDeriv l f) (s • x) v)) x v := by
      unfold HasLineDerivAt
      refine (h2.const_mul (s ^ l.length)).congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)
      simp only [smul_add, smul_smul]
    rw [h3.lineDeriv, List.length_cons, pow_succ]; ring

lemma listDeriv_const_mul (c : ℝ) (l : List (Fin d → ℝ)) (f : (Fin d → ℝ) → ℝ) (hf : ContDiff ℝ l.length f) :
    listDeriv l (fun x => c * f x) = fun x => c * listDeriv l f x := by
  induction l with
  | nil => rfl
  | cons v l ih =>
    have hd : Differentiable ℝ (listDeriv l f) := (listDeriv_contDiff (n := 1) l (hf.of_le (by simp [add_comm]))).differentiable (by simp)
    funext x
    simp only [listDeriv]
    rw [ih (hf.of_le (by simp))]
    have h1 := (hd x).lineDifferentiableAt (v := v) |>.hasLineDerivAt
    have : HasLineDerivAt ℝ (fun x => c * listDeriv l f x) (c * lineDeriv ℝ (listDeriv l f) x v) x v := by
      unfold HasLineDerivAt at h1 ⊢; exact h1.const_mul c
    exact this.lineDeriv

lemma listDeriv_exp (y : Fin d → ℝ) (r : List (Fin d)) :
    listDeriv (r.map ax) (fun x : Fin d → ℝ => Real.exp (∑ i, x i * y i)) =
      fun x => (r.map y).prod * Real.exp (∑ i, x i * y i) := by
  classical
  induction r with
  | nil => simp [listDeriv]
  | cons j r ih =>
    funext x
    simp only [List.map_cons, listDeriv]
    rw [ih]
    have h0 : HasDerivAt (fun t : ℝ => ∑ i, (x + t • ax j) i * y i) (y j) 0 := by
      have : (fun t : ℝ => ∑ i, (x + t • ax j) i * y i) = fun t => (∑ i, x i * y i) + t * y j := by
        funext t
        simp [ax, add_mul, Finset.sum_add_distrib, Pi.single_apply]
      rw [this]
      simpa using ((hasDerivAt_id (0:ℝ)).mul_const (y j)).const_add (∑ i, x i * y i)
    have h1 : HasLineDerivAt ℝ (fun x : Fin d → ℝ => (r.map y).prod * Real.exp (∑ i, x i * y i))
        ((r.map y).prod * (Real.exp (∑ i, x i * y i) * y j)) x (ax j) := by
      unfold HasLineDerivAt
      have := (h0.exp).const_mul (r.map y).prod
      simpa using this
    rw [h1.lineDeriv, List.prod_cons]; ring

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

lemma listDeriv_inner (l : List (Fin d → ℝ)) {φ : (Fin d → ℝ) → H} (hφ : ContDiff ℝ l.length φ) (h : H) :
    listDeriv l (fun x => inner ℝ (φ x) h) = fun x => inner ℝ (listDeriv l φ x) h := by
  induction l with
  | nil => rfl
  | cons v l ih =>
    have hd : Differentiable ℝ (listDeriv l φ) := (listDeriv_contDiff (n := 1) l (hφ.of_le (by simp [add_comm]))).differentiable (by simp)
    funext x
    simp only [listDeriv]
    rw [ih (hφ.of_le (by simp))]
    have h1 := (hd x).lineDifferentiableAt (v := v) |>.hasLineDerivAt
    have : HasLineDerivAt ℝ (fun x => (inner ℝ (listDeriv l φ x) h : ℝ)) (inner ℝ (lineDeriv ℝ (listDeriv l φ) x v) h) x v := by
      unfold HasLineDerivAt at h1 ⊢
      simpa using h1.inner ℝ (hasDerivAt_const (0:ℝ) h)
    exact this.lineDeriv

end DerivativeWorth
