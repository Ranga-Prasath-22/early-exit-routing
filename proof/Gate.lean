import Std
/- Local conditions for omitting one view in an equal-weight ensemble.
   All scores are nonnegative integer masses in a common unit.
   d represents one full probability vector. The three-view denominator
   is left implicit since it is identical for every candidate. -/
namespace EarlyExitRouting

-- Apply once for each rival class. Even the most favorable possible
-- completion for that rival cannot reverse a strict lead greater than d.
theorem stableWinner (winner rival d nextWinner nextRival : Nat)
    (lead : rival + d < winner) (bound : nextRival ≤ d) :
    rival + nextRival < winner + nextWinner := by
  omega

-- If the top class is fixed, risk is the sum of the other classes.
-- The remaining view contributes at most d units of non-winner mass.
theorem belowCutoff (rest nextRest d cutoff : Nat)
    (bound : nextRest ≤ d) (gap : rest + d < cutoff) :
    rest + nextRest < cutoff := by
  omega

-- If k distinct known cases reach the cutoff, all stay strictly above
-- the omitted item. The caller supplies the k distinct witnesses.
theorem outranked {k : Nat} (scores : Fin k → Nat)
    (rest nextRest d cutoff : Nat)
    (known : ∀ i, cutoff ≤ scores i) (bound : nextRest ≤ d)
    (gap : rest + d < cutoff) :
    ∀ i, rest + nextRest < scores i := by
  intro i
  exact Nat.lt_of_lt_of_le (belowCutoff rest nextRest d cutoff bound gap) (known i)

end EarlyExitRouting
#print axioms EarlyExitRouting.stableWinner
#print axioms EarlyExitRouting.belowCutoff
#print axioms EarlyExitRouting.outranked
