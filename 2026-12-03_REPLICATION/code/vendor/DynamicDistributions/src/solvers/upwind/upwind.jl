# Upwind finite differences: THE single implementation of the upwind consumption/savings choice.
# Every HJB, KFE and transition algorithm calls it, so the algorithm variants cannot drift apart.
# Reference: Achdou, Han, Lasry, Lions & Moll (2022), Numerical Appendix; Moll's codes.

"""
    upwind(V, S, U, p) -> NamedTuple (c, s, u, sF, sB, If, Ib, I0)

Upwind scheme with state constraints at both ends of the asset grid:
- at a_min the backward derivative is u′(y) (so the backward drift is 0: no exit below a_min);
- at a_max the forward derivative is u′(y) (so the forward drift is 0: no exit above a_max).
Forward difference where the forward drift is positive, backward where the backward drift is
negative (forward has priority), otherwise c = y (zero drift). `y`: the drift of wealth before
consumption (default: income net of growth; the portfolio model adds the expected excess return).
"""
function upwind(V::AbstractMatrix, S::StateSpace, U::AbstractUtility, p::Prices; y=drift_income(S, p))
    na, nz = S.na, S.nz
    validate_borrowing_limit(S, p, y)
    dVf = similar(V); dVb = similar(V)
    @views dVf[1:na-1, :] .= (V[2:na, :] .- V[1:na-1, :]) ./ S.daf[1:na-1]
    @views dVb[2:na, :] .= (V[2:na, :] .- V[1:na-1, :]) ./ S.dab[2:na]
    @views dVf[na, :] .= uprime.(Ref(U), max.(y[na, :], 1e-10))     # state constraint a ≤ a_max
    @views dVb[1, :] .= uprime.(Ref(U), max.(y[1, :], 1e-10))       # state constraint a ≥ a_min
    cf = uprime_inv.(Ref(U), max.(dVf, 1e-10)); sf = y .- cf
    cb = uprime_inv.(Ref(U), max.(dVb, 1e-10)); sb = y .- cb
    impose_boundary_consumption!(U, cf, cb, y) && (sf = y .- cf; sb = y .- cb)
    # Boundary conditions are imposed BEFORE choosing directions: the forward drift at a_max and
    # the backward drift at a_min are zero up to rounding, and a rounding-positive sf at a_max must
    # not block the (negative) backward drift there (otherwise the top states become absorbing).
    If = sf .> 0
    @views If[na, :] .= false          # never move up from a_max
    Ib = (sb .< 0) .& .!If
    @views Ib[1, :] .= false           # never move down from a_min
    I0 = .!(If .| Ib)
    c = cf .* If .+ cb .* Ib .+ y .* I0
    s = y .- c
    sF = max.(sf, 0) .* If            # forward (upward) drift, ≥ 0
    sB = min.(sb, 0) .* Ib            # backward (downward) drift, ≤ 0
    return (c=c, s=s, u=u.(Ref(U), c), sF=sF, sB=sB, If=If, Ib=Ib, I0=I0)
end

"""
    impose_boundary_consumption!(U, cf, cb, y) -> Bool

Hook for utilities whose marginal utility does not pin consumption at the boundaries (non-smooth or
non-concave payoffs): set backward consumption at a_min and forward consumption at a_max to income,
so the drifts there are exactly zero. Standard utilities do nothing (u′ is invertible) and return false.
"""
impose_boundary_consumption!(::AbstractUtility, cf, cb, y) = false
