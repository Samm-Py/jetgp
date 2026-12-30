import DerivativeWorth.NextOrder
import Mathlib.Algebra.MvPolynomial.PDeriv
import Mathlib.Algebra.MvPolynomial.Funext
import Mathlib.RingTheory.MvPolynomial.Basic
import Mathlib.Topology.Algebra.MvPolynomial
import Mathlib.Analysis.Calculus.Deriv.Mul

/-! Taylor expansion of a feature map at `0`, written as polynomial shapes times derivatives. The remainders are in `LowerBound.lean`. -/

open Metric Filter Topology Set Asymptotics

namespace DerivativeWorth

variable {d : ℕ} {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]

/-- The coordinate directions. -/
def ax (i : Fin d) : Fin d → ℝ := Pi.single i 1

lemma listDeriv_append {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (l l' : List E) (f : E → H) :
    listDeriv (l ++ l') f = listDeriv l (listDeriv l' f) := by
  induction l with
  | nil => rfl
  | cons v l ih => simp only [List.cons_append, listDeriv, ih]

lemma listDeriv_sub {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (l : List E) {f g : E → H}
    (hf : ContDiff ℝ l.length f) (hg : ContDiff ℝ l.length g) :
    listDeriv l (fun x => f x - g x) = fun x => listDeriv l f x - listDeriv l g x := by
  induction l with
  | nil => rfl
  | cons v l ih =>
    have hf' := hf.of_le (m := l.length) (by simp)
    have hg' := hg.of_le (m := l.length) (by simp)
    have df : Differentiable ℝ (listDeriv l f) :=
      (listDeriv_contDiff (n := 1) l (hf.of_le (by simp [add_comm]))).differentiable (by simp)
    have dg : Differentiable ℝ (listDeriv l g) :=
      (listDeriv_contDiff (n := 1) l (hg.of_le (by simp [add_comm]))).differentiable (by simp)
    funext x
    simp only [listDeriv]
    rw [ih hf' hg']
    have : HasLineDerivAt ℝ (fun y => listDeriv l f y - listDeriv l g y)
        (lineDeriv ℝ (listDeriv l f) x v - lineDeriv ℝ (listDeriv l g) x v) x v := by
      unfold HasLineDerivAt
      exact HasDerivAt.fun_sub (df x).lineDifferentiableAt.hasLineDerivAt (dg x).lineDifferentiableAt.hasLineDerivAt
    exact this.lineDeriv

/-! ### Polynomials as functions -/

lemma contDiff_eval (p : MvPolynomial (Fin d) ℝ) : ContDiff ℝ ⊤ fun y : Fin d → ℝ => MvPolynomial.eval y p := by
  induction p using MvPolynomial.induction_on with
  | C a => simpa using contDiff_const
  | add p q hp hq => simpa using hp.add hq
  | mul_X p i hp => simpa using hp.mul (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) i).contDiff

lemma hasLineDerivAt_eval (p : MvPolynomial (Fin d) ℝ) (y : Fin d → ℝ) (i : Fin d) :
    HasLineDerivAt ℝ (fun y : Fin d → ℝ => MvPolynomial.eval y p) (MvPolynomial.eval y (MvPolynomial.pderiv i p)) y (ax i) := by
  classical
  induction p using MvPolynomial.induction_on with
  | C a => simpa [HasLineDerivAt] using hasDerivAt_const (0:ℝ) a
  | add p q hp hq => simpa [HasLineDerivAt] using HasDerivAt.fun_add hp hq
  | mul_X p j hp =>
    have hX : HasDerivAt (fun t : ℝ => (y + t • ax i) j) (ax i j) 0 := by
      simpa using ((hasDerivAt_id (0:ℝ)).mul_const (ax i j)).const_add (y j)
    have := HasDerivAt.mul hp hX
    simp only [HasLineDerivAt]
    convert this using 1
    · funext t; simp
    · by_cases h : i = j
      · subst h; simp [ax]; ring
      · simp [MvPolynomial.pderiv_X, ax, Pi.single_apply, h, Ne.symm h, eq_comm]; ring

/-- A finite sum of polynomial shapes times vectors, differentiated along a list of coordinates. -/
lemma listDeriv_shapes {ι : Type*} (S : Finset ι) (p : ι → MvPolynomial (Fin d) ℝ) (u : ι → H) (r : List (Fin d)) :
    listDeriv (r.map ax) (fun y : Fin d → ℝ => ∑ a ∈ S, MvPolynomial.eval y (p a) • u a) =
      fun y => ∑ a ∈ S, MvPolynomial.eval y (r.foldr (fun i q => MvPolynomial.pderiv i q) (p a)) • u a := by
  induction r with
  | nil => rfl
  | cons i r ih =>
    funext y
    simp only [List.map_cons, listDeriv, List.foldr_cons]
    rw [ih]
    have : HasLineDerivAt ℝ (fun y : Fin d → ℝ => ∑ a ∈ S, MvPolynomial.eval y (r.foldr (fun i q => MvPolynomial.pderiv i q) (p a)) • u a)
        (∑ a ∈ S, MvPolynomial.eval y (MvPolynomial.pderiv i (r.foldr (fun i q => MvPolynomial.pderiv i q) (p a))) • u a) y (ax i) := by
      unfold HasLineDerivAt
      exact HasDerivAt.fun_sum fun a _ => (hasLineDerivAt_eval _ y i).smul_const (u a)
    exact this.lineDeriv

/-- `α! = ∏ (α i)!`. -/
def mfac (α : Fin d →₀ ℕ) : ℕ := ∏ i, (α i).factorial

lemma mfac_ne (α : Fin d →₀ ℕ) : (mfac α : ℝ) ≠ 0 := by
  unfold mfac; exact_mod_cast Finset.prod_ne_zero_iff.2 fun i _ => Nat.factorial_ne_zero _

/-- How often each coordinate occurs in a list. -/
noncomputable def cnt (r : List (Fin d)) : Fin d →₀ ℕ := Finsupp.equivFunOnFinite.symm fun i => r.count i

lemma foldr_pderiv (r : List (Fin d)) (α : Fin d →₀ ℕ) (a : ℝ) :
    r.foldr (fun i q => MvPolynomial.pderiv i q) (MvPolynomial.monomial α a) =
      MvPolynomial.monomial (α - cnt r) (a * ∏ i, ((α i).descFactorial (r.count i) : ℝ)) := by
  classical
  induction r with
  | nil => 
    have : cnt ([] : List (Fin d)) = 0 := by ext i; simp [cnt]
    simp [this]
  | cons j r ih =>
    have e1 : α - cnt r - Finsupp.single j 1 = α - cnt (j :: r) := by
      ext i
      by_cases h : j = i
      · subst h; simp [cnt, Nat.sub_sub]
      · simp [cnt, List.count_cons, h]
    rw [List.foldr_cons, ih, MvPolynomial.pderiv_monomial, e1]
    refine congrArg _ ?_
    · rw [mul_assoc]
      refine congrArg _ ?_
      rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ j), ← Finset.mul_prod_erase (Finset.univ) (fun i => ((α i).descFactorial ((j :: r).count i) : ℝ)) (Finset.mem_univ j)]
      have h1 : ∏ i ∈ Finset.univ.erase j, ((α i).descFactorial ((j :: r).count i) : ℝ) =
          ∏ i ∈ Finset.univ.erase j, ((α i).descFactorial (r.count i) : ℝ) :=
        Finset.prod_congr rfl fun i hi => by rw [List.count_cons_of_ne (Finset.ne_of_mem_erase hi).symm]
      rw [h1, List.count_cons_self, Nat.descFactorial_succ]
      simp [cnt]; ring

lemma eval_zero_foldr (r : List (Fin d)) (α : Fin d →₀ ℕ) :
    MvPolynomial.eval 0 (r.foldr (fun i q => MvPolynomial.pderiv i q) (MvPolynomial.monomial α ((mfac α : ℝ)⁻¹))) =
      if α = cnt r then 1 else 0 := by
  classical
  rw [foldr_pderiv]
  split_ifs with h
  · subst h
    have : ∏ i, (((cnt r) i).descFactorial (r.count i) : ℝ) = mfac (cnt r) := by
      unfold mfac; push_cast
      exact Finset.prod_congr rfl fun i _ => by simp [cnt, Nat.descFactorial_self]
    rw [this, inv_mul_cancel₀ (mfac_ne _)]; simp
  · by_cases hle : α ≤ cnt r
    · obtain ⟨i, hi⟩ : ∃ i, α i < r.count i := by
        by_contra hcon
        push Not at hcon
        exact h (le_antisymm hle fun i => by simpa [cnt] using hcon i)
      rw [Finset.prod_eq_zero (Finset.mem_univ i) (by exact_mod_cast Nat.descFactorial_of_lt hi)]; simp
    · have h0 : α - cnt r ≠ 0 := fun h0 => hle (tsub_eq_zero_iff_le.1 h0)
      obtain ⟨i, hi⟩ := Finsupp.ne_iff.1 h0
      rw [MvPolynomial.eval_monomial, Finsupp.prod, Finset.prod_eq_zero (Finsupp.mem_support_iff.2 hi)]
      · simp
      · simpa using hi

/-! ### The remainder -/

lemma isBigO_of_flat (k : ℕ) : ∀ {g : (Fin d → ℝ) → H}, ContDiff ℝ k g →
    (∀ r : List (Fin d), r.length < k → listDeriv (r.map ax) g 0 = 0) → g =O[𝓝 0] fun z => ‖z‖ ^ k := by
  induction k with
  | zero =>
    intro g hg _
    simpa using (hg.continuous.tendsto 0).isBigO_one ℝ
  | succ k ih =>
    intro g hg h0
    have hd : Differentiable ℝ g := hg.differentiable (by simp)
    have hi : ∀ i, (fun z => fderiv ℝ g z (ax i)) =O[𝓝 0] fun z => ‖z‖ ^ k := by
      intro i
      have e : listDeriv [ax i] g = fun z => fderiv ℝ g z (ax i) := by
        funext z; exact (hd z).lineDeriv_eq_fderiv
      rw [← e]
      refine ih (listDeriv_contDiff (n := k) [ax i] (by simpa using hg)) fun r hr => ?_
      have := h0 (r ++ [i]) (by simpa using hr)
      rwa [List.map_append, listDeriv_append] at this
    have hD : (fun z => fderiv ℝ g z) =O[𝓝 0] fun z => ‖z‖ ^ k := by
      have hsum : (fun z => ∑ i, ‖fderiv ℝ g z (ax i)‖) =O[𝓝 0] fun z => ‖z‖ ^ k :=
        (IsBigO.sum (s := Finset.univ) fun i _ => (hi i).norm_left).congr_left fun z => by simp
      refine IsBigO.trans (IsBigO.of_bound 1 (Eventually.of_forall fun z => ?_)) hsum
      rw [one_mul, Real.norm_of_nonneg (Finset.sum_nonneg fun i _ => norm_nonneg _)]
      refine ContinuousLinearMap.opNorm_le_bound _ (Finset.sum_nonneg fun i _ => norm_nonneg _) fun v => ?_
      have hv : v = ∑ i, v i • ax i := by
        funext j; simp [ax, Finset.sum_apply, Pi.single_apply]
      calc ‖fderiv ℝ g z v‖ = ‖∑ i, v i • fderiv ℝ g z (ax i)‖ := by
            conv_lhs => rw [hv]
            simp
        _ ≤ ∑ i, ‖v i • fderiv ℝ g z (ax i)‖ := norm_sum_le _ _
        _ ≤ ∑ i, ‖fderiv ℝ g z (ax i)‖ * ‖v‖ := Finset.sum_le_sum fun i _ => by
            rw [norm_smul, mul_comm]
            exact mul_le_mul_of_nonneg_left (norm_le_pi_norm v i) (norm_nonneg _)
        _ = _ := by rw [Finset.sum_mul]
    obtain ⟨C, hC⟩ := hD.bound
    obtain ⟨ρ, hρ, hball⟩ := Metric.eventually_nhds_iff_ball.1 hC
    refine IsBigO.of_bound C ?_
    filter_upwards [ball_mem_nhds (0 : Fin d → ℝ) hρ] with z hz
    have hz' : ‖z‖ < ρ := by simpa using hz
    have hC0 : ∀ w ∈ closedBall (0 : Fin d → ℝ) ‖z‖, ‖fderiv ℝ g w‖ ≤ |C| * ‖z‖ ^ k := by
      intro w hw
      have hw' : ‖w‖ ≤ ‖z‖ := by simpa using hw
      refine (hball w (by simpa using hw'.trans_lt hz')).trans ?_
      rw [norm_pow, norm_norm]
      exact mul_le_mul (le_abs_self C) (pow_le_pow_left₀ (norm_nonneg _) hw' k) (by positivity) (abs_nonneg _)
    have key := (convex_closedBall (0 : Fin d → ℝ) ‖z‖).norm_image_sub_le_of_norm_fderiv_le
      (fun w _ => hd w) hC0 (mem_closedBall_self (norm_nonneg z)) (show z ∈ closedBall 0 ‖z‖ by simp)
    have g0 : g 0 = 0 := h0 [] (by simp)
    rw [g0, sub_zero, sub_zero] at key
    rw [norm_pow, norm_norm]
    by_cases hneg : 0 ≤ C
    · rw [abs_of_nonneg hneg] at key; rw [pow_succ, ← mul_assoc]; exact key
    · have h1 := hball 0 (by simpa using hρ)
      have h2 := hball z (by simpa using hz')
      rw [norm_pow, norm_norm] at h2
      have h3 : ‖z‖ ^ k = 0 := by
        by_contra hne
        have : 0 < ‖z‖ ^ k := lt_of_le_of_ne (by positivity) (Ne.symm hne)
        nlinarith [norm_nonneg (fderiv ℝ g z)]
      rw [h3, mul_zero, zero_mul] at key
      rw [pow_succ, h3, zero_mul, mul_zero]; exact key

end DerivativeWorth
