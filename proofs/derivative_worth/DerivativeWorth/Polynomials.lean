import DerivativeWorth.Helpers

/-! Derivatives of polynomials along the inputs are polynomials. -/

namespace DerivativeWorth

variable {d : ℕ}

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

end DerivativeWorth
