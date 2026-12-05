# Flow payoff with consumption rank: U(c) = U(c, F(c)); by default u(c) + weight·F(c), weight = ωκ.

"""
    RankUtility(base, weight, F::ConsumptionCDF; payoff=AdditiveRank())

U(c) = U(c, F(c)) with the form U(c, F) given by `payoff` (rank_payoff.jl; the default is
u_base(c) + weight·F(c)). F is piecewise linear on its grid, so on each cell [xₖ, xₖ₊₁] F is a linear
function of c: U is concave on each cell for the additive form, but not globally (F is convex where
the consumption density rises). The consumption choice c(p) = argmax U(c) - p·c is computed exactly,
cell by cell (`cell_maximizer`): for the additive form, on a cell with density fₖ the first-order
condition u′(c) + weight·fₖ = p gives c = (u′)⁻¹(p - weight·fₖ), clamped to the cell; the best cell
wins. Because sup U(c) - pc = sup Û(c) - pc for the concave envelope Û, the HJB equation is that of Û,
and the chosen c is a point where U = Û (Appendix A §8).
"""
struct RankUtility{B<:AbstractUtility,P<:AbstractRankPayoff} <: AbstractUtility
    base::B
    weight::Float64
    F::ConsumptionCDF
    payoff::P
    lo::Vector{Float64}       # cell lower bounds: 0⁺, x₁, …, xₙ
    hi::Vector{Float64}       # cell upper bounds: x₁, …, xₙ, ∞
    Flo::Vector{Float64}      # F at the lower bound of each cell
    f::Vector{Float64}        # density on each cell
end

function RankUtility(base::AbstractUtility, weight::Real, F::ConsumptionCDF; payoff::AbstractRankPayoff=AdditiveRank())
    x = F.x; n = length(x)
    lo = [1e-12; x]; hi = [x; Inf]
    Flo = [F.F[1]; F.F]
    f = [0.0; cell_density(F); 0.0]
    payoff isa MultiplicativeRank && !(u(base, x[1]) > 0 && u(base, x[end]) > 0) &&
        throw(DomainError(weight, "MultiplicativeRank needs u(c) > 0 on the consumption grid; $(nameof(typeof(base))) gives $(u(base, x[1])) at its lowest point"))
    RankUtility(base, Float64(weight), F, payoff, lo, hi, Flo, f)
end

u(U::RankUtility, c) = rank_payoff(U.payoff, U.base, U.weight, c, U.F(c))

"""Right derivative of U (used only where a marginal value is needed at a boundary)."""
function uprime(U::RankUtility, c)
    k = clamp(searchsortedlast(U.lo, c), 1, length(U.lo))
    cell_slope(U.payoff, U.base, U.weight, c, U.F(c), U.f[k])
end

"""Exact maximizer of U(c) - p·c (lowest maximizer in case of ties)."""
function uprime_inv(U::RankUtility, p)
    best_c = NaN; best_v = -Inf
    for k in eachindex(U.lo)
        lo, hi, fk = U.lo[k], U.hi[k], U.f[k]
        c = cell_maximizer(U.payoff, U.base, U.weight, p, lo, hi, U.Flo[k], fk)
        isfinite(c) || continue
        v = rank_payoff(U.payoff, U.base, U.weight, c, U.Flo[k] + fk * (c - lo)) - p * c
        if v > best_v + 1e-14 * max(1.0, abs(v))
            best_v = v; best_c = c
        end
    end
    return best_c
end

# At the boundaries consumption equals income (zero drift); U′ need not pin it down.
function impose_boundary_consumption!(::RankUtility, cf, cb, y)
    @views cb[1, :] .= y[1, :]
    @views cf[end, :] .= y[end, :]
    return true
end

"""
    concave_envelope(U, c) -> Û at the points c

Upper concave envelope of U sampled at the sorted points c (monotone-chain upper hull, then linear
interpolation between hull vertices).
"""
function concave_envelope(U::AbstractUtility, c::AbstractVector)
    v = [u(U, ci) for ci in c]
    hull = Int[]
    for i in eachindex(c)
        while length(hull) >= 2
            i1, i2 = hull[end-1], hull[end]
            # drop i2 if it lies on or below the chord from i1 to i
            (v[i2] - v[i1]) * (c[i] - c[i1]) <= (v[i] - v[i1]) * (c[i2] - c[i1]) || break
            pop!(hull)
        end
        push!(hull, i)
    end
    Û = similar(v)
    for k in 1:length(hull)-1
        i1, i2 = hull[k], hull[k+1]
        for i in i1:i2
            Û[i] = v[i1] + (v[i2] - v[i1]) * (c[i] - c[i1]) / (c[i2] - c[i1])
        end
    end
    Û[hull[end]] = v[hull[end]]
    return Û
end

"""
    consumption_gaps(U; n=4000, tol=1e-10) -> Vector of (from, to)

Intervals of consumption on the grid of U.F where U lies strictly below its concave envelope:
consumption levels never chosen (except as mixtures of the end points).
"""
function consumption_gaps(U::RankUtility; n=4000, tol=1e-10)
    c = collect(range(U.F.x[1], U.F.x[end], length=n))
    gap = concave_envelope(U, c) .- [u(U, ci) for ci in c] .> tol * max(1.0, U.weight)
    out = Tuple{Float64,Float64}[]; i = 1
    while i <= n
        if gap[i]
            j = i; while j < n && gap[j+1]; j += 1; end
            push!(out, (c[max(i - 1, 1)], c[min(j + 1, n)])); i = j + 1
        else
            i += 1
        end
    end
    return out
end

growth_curvature(U::RankUtility) = growth_curvature(U.base)
