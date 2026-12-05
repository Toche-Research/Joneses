# Household income on the (a, z) grid.

"""Pre-tax household income w·z + r·a on the (na×nz) grid."""
pretax_income(S::StateSpace, p::Prices) = p.w .* S.z' .+ p.r .* S.a

"""
    income(S, p)

Disposable household income y(a, z) on the (na×nz) grid: the drift of wealth is y - c. Without a
policy it is w·z + r·a; a budget policy (policies/) adds a method `disposable_income(budget, S, p)`.
"""
income(S::StateSpace, p::Prices) = disposable_income(p.budget, S, p)

"""
    drift_income(S, p)

Income net of the growth adjustment, y - g·a: with trend growth g, detrended wealth â = a/A drifts at
drift_income - ĉ (the household block uses it everywhere wealth moves). Equal to `income` when g = 0.
"""
drift_income(S::StateSpace, p::Prices) = p.g == 0 ? income(S, p) : income(S, p) .- p.g .* S.a

"""
    drift_income(S, H, p)

The drift of wealth before consumption for household `H`: `drift_income(S, p)` plus the annuity premium
on wealth, `annuity_premium(H.mortality)·a` (0 without mortality or without annuities).
"""
drift_income(S::StateSpace, H::Household, p::Prices) =
    (π = annuity_premium(H.mortality); π == 0 ? drift_income(S, p) : drift_income(S, p) .+ π .* S.a)
disposable_income(::NoBudget, S::StateSpace, p::Prices) = pretax_income(S, p)
