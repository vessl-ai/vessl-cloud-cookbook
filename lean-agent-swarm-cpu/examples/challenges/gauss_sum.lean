import Mathlib

theorem toy_gauss_sum (n : ℕ) :
    2 * Finset.sum (Finset.range (n + 1)) (fun i => i) = n * (n + 1) := by
  sorry
