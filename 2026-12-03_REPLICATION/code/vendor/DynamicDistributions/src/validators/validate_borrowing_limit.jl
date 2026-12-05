# The borrowing limit must be above the natural borrowing limit at the current prices: income at
# a_min must be positive, otherwise no feasible consumption exists (never computed silently).

function validate_borrowing_limit(S::StateSpace, p::Prices, y=income(S, p))
    ymin = minimum(@view y[1, :])
    ymin > 0 || throw(DomainError(ymin, (p.budget isa NoBudget ?
        "income w·z + r·a_min at the borrowing limit is non-positive at r = $(p.r), w = $(p.w): " *
        "a_min = $(S.a[1]) is below the natural borrowing limit -w·z_min/r = $(-p.w * minimum(S.z) / p.r); no feasible consumption" :
        "disposable income at the borrowing limit a_min = $(S.a[1]) is non-positive at r = $(p.r), w = $(p.w) under the policy budget $(nameof(typeof(p.budget))); no feasible consumption")))
    return nothing
end
