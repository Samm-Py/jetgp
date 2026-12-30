import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.MeasureTheory.Measure.Prod
import Mathlib.Algebra.MvPolynomial.Equiv
import Mathlib.Algebra.MvPolynomial.Funext
import Mathlib.Topology.Algebra.MvPolynomial

/-! A nonzero polynomial is nonzero almost everywhere. -/

open MeasureTheory

namespace DerivativeWorth

lemma ae_ne_zero_fin : ∀ {k : ℕ} {q : MvPolynomial (Fin k) ℝ}, q ≠ 0 → ∀ᵐ x : Fin k → ℝ, MvPolynomial.eval x q ≠ 0 := by
  intro k
  induction k with
  | zero =>
    intro q hq
    refine Filter.Eventually.of_forall fun x h => hq (MvPolynomial.funext fun y => ?_)
    rw [Subsingleton.elim y x, h, map_zero]
  | succ k ih =>
    intro q hq
    set Q := MvPolynomial.finSuccEquiv ℝ k q with hQ
    have hQ0 : Q ≠ 0 := by rw [hQ]; exact (map_ne_zero_iff _ (MvPolynomial.finSuccEquiv ℝ k).injective).2 hq
    have hmp := volume_preserving_piFinSuccAbove (fun _ : Fin (k + 1) => ℝ) 0
    have hmeas : MeasurableSet {z : ℝ × (Fin k → ℝ) | MvPolynomial.eval (Fin.cons z.1 z.2 : Fin (k + 1) → ℝ) q ≠ 0} := by
      have hc : Continuous fun z : ℝ × (Fin k → ℝ) => MvPolynomial.eval (Fin.cons z.1 z.2 : Fin (k + 1) → ℝ) q :=
        (MvPolynomial.continuous_eval q).comp (continuous_pi fun i => by
          refine Fin.cases ?_ (fun j => ?_) i
          · simpa using continuous_fst
          · simp only [Fin.cons_succ]; exact (continuous_apply j).comp continuous_snd)
      exact (isOpen_ne_fun hc continuous_const).measurableSet
    have h2 : ∀ᵐ z : ℝ × (Fin k → ℝ), MvPolynomial.eval (Fin.cons z.1 z.2 : Fin (k + 1) → ℝ) q ≠ 0 := by
      have hsw : ∀ᵐ s : Fin k → ℝ, ∀ᵐ y : ℝ, MvPolynomial.eval (Fin.cons y s : Fin (k + 1) → ℝ) q ≠ 0 := by
        filter_upwards [ih (Polynomial.leadingCoeff_ne_zero.2 hQ0)] with s hs
        have hne : Polynomial.map (MvPolynomial.eval s) Q ≠ 0 := fun h => hs (by
          have := congrArg (fun r => r.coeff Q.natDegree) h
          simpa [Polynomial.coeff_map] using this)
        have hfin : {y : ℝ | MvPolynomial.eval (Fin.cons y s : Fin (k + 1) → ℝ) q = 0}.Finite := by
          refine (Polynomial.map (MvPolynomial.eval s) Q).roots.toFinset.finite_toSet.subset fun y hy => ?_
          simp only [Finset.mem_coe, Multiset.mem_toFinset, Polynomial.mem_roots hne, Polynomial.IsRoot.def]
          rw [← MvPolynomial.eval_eq_eval_mv_eval']; exact hy
        have := hfin.measure_zero volume
        rw [ae_iff]; simpa using this
      have := (Measure.ae_prod_iff_ae_ae (μ := (volume : Measure (Fin k → ℝ))) (ν := (volume : Measure ℝ))
        (p := fun z => MvPolynomial.eval (Fin.cons z.2 z.1 : Fin (k + 1) → ℝ) q ≠ 0) (measurable_swap hmeas)).2 hsw
      have hs := (Measure.measurePreserving_swap (μ := (volume : Measure ℝ)) (ν := (volume : Measure (Fin k → ℝ)))).quasiMeasurePreserving.ae this
      exact hs
    have h3 := hmp.quasiMeasurePreserving.ae h2
    filter_upwards [h3] with x hx
    have e : (Fin.cons ((MeasurableEquiv.piFinSuccAbove (fun _ : Fin (k + 1) => ℝ) 0) x).1 ((MeasurableEquiv.piFinSuccAbove (fun _ : Fin (k + 1) => ℝ) 0) x).2 : Fin (k + 1) → ℝ) = x := by
      funext i; refine Fin.cases ?_ (fun j => ?_) i <;> simp [MeasurableEquiv.piFinSuccAbove, Fin.tail]
    rw [e] at hx; exact hx

/-- For points: `n` of them with `d` coordinates each. -/
theorem ae_ne_zero {n d : ℕ} {q : MvPolynomial (Fin n × Fin d) ℝ} (hq : q ≠ 0) :
    ∀ᵐ x : Fin n → Fin d → ℝ, MvPolynomial.eval (fun i => x i.1 i.2) q ≠ 0 := by
  let e : Fin (Fintype.card (Fin n × Fin d)) ≃ Fin n × Fin d := (Fintype.equivFin _).symm
  have h1 := ae_ne_zero_fin (q := MvPolynomial.rename e.symm q) ((map_ne_zero_iff _ (MvPolynomial.rename_injective _ e.symm.injective)).2 hq)
  have h2 : ∀ᵐ z : Fin n × Fin d → ℝ, MvPolynomial.eval z q ≠ 0 := by
    have hm := (volume_measurePreserving_piCongrLeft (fun _ : Fin (Fintype.card (Fin n × Fin d)) => ℝ) e.symm).quasiMeasurePreserving.ae h1
    filter_upwards [hm] with z hz
    rw [MvPolynomial.eval_rename] at hz
    convert hz using 2
    congr 1
    funext i
    have := MeasurableEquiv.piCongrLeft_apply_apply (β := fun _ : Fin (Fintype.card (Fin n × Fin d)) => ℝ) e.symm z i
    exact this.symm
  have h3 : MeasurePreserving (fun x : Fin n → Fin d → ℝ => fun i : Fin n × Fin d => x i.1 i.2) volume volume := by
    have hme : Measurable (fun x : Fin n → Fin d → ℝ => fun i : Fin n × Fin d => x i.1 i.2) := measurable_uncurry
    refine ⟨hme, (Measure.pi_eq fun s hs => ?_).symm⟩
    rw [Measure.map_apply hme (MeasurableSet.univ_pi hs)]
    have e1 : (fun x : Fin n → Fin d → ℝ => fun i : Fin n × Fin d => x i.1 i.2) ⁻¹' Set.pi Set.univ s =
        Set.pi Set.univ fun i => Set.pi Set.univ fun j => s (i, j) := by
      ext x; simp [Set.mem_pi, Prod.forall]
    rw [e1, volume_pi_pi]
    simp only [volume_pi_pi]
    rw [Fintype.prod_prod_type]
  exact h3.quasiMeasurePreserving.ae h2

end DerivativeWorth
