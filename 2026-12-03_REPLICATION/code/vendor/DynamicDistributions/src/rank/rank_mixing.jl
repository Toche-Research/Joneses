# Relaxed controls: households whose marginal value is (close to) the slope of a linear segment of the
# concave envelope Û mix between the segment's end points (Appendix A §8, Appendix B §7).
#
# With a non-concave payoff U, the consumption choice c(p) = argmax U(c) - pc jumps across every gap of
# U as p crosses the slope of the envelope over the gap, and the consumption CDF implied by a CDF F then
# jumps with F: the fixed point can cycle. In continuous time a household can instead alternate rapidly
# between the two end points (lo, hi) of a gap; its time-average consumption ĉ ∈ (lo, hi) earns the
# envelope payoff Û(ĉ), and it spends the fraction (hi - ĉ)/(hi - lo) of its time consuming lo and the
# rest consuming hi. Here the mixing is regularized: for p within a band of relative width `band` around
# the slope, ĉ moves linearly (in p) from the right to the left end of the gap, so c(p) is continuous.
# As band → 0 this converges to the exact choice, and the regularized problem is the HJB of Û.

"""
    RelaxedRankUtility(U::RankUtility; band=0.01, n=20_000)

Payoff Û(c) = the concave envelope of U (linear across each gap, U elsewhere) with a continuous,
regularized consumption choice. `gaps` are (lo, hi, slope) triples, computed on `n` sample points.
"""
struct RelaxedRankUtility <: AbstractUtility
    U::RankUtility
    gaps::Vector{NTuple{3,Float64}}
    band::Float64
end

function RelaxedRankUtility(U::RankUtility; band=0.01, n=20_000)
    g = [(lo, hi, (u(U, hi) - u(U, lo)) / (hi - lo)) for (lo, hi) in consumption_gaps(U; n=n)]
    RelaxedRankUtility(U, g, band)
end

function u(R::RelaxedRankUtility, c)
    for (lo, hi, sl) in R.gaps
        lo < c < hi && return u(R.U, lo) + sl * (c - lo)
    end
    return u(R.U, c)
end
uprime(R::RelaxedRankUtility, c) = uprime(R.U, c)

function uprime_inv(R::RelaxedRankUtility, p)
    for (lo, hi, sl) in R.gaps
        ε = R.band * sl
        if abs(p - sl) < ε
            cr = uprime_inv(R.U, sl - ε)          # right end of the band (high consumption)
            cl = uprime_inv(R.U, sl + ε)          # left end (low consumption)
            return cr + (cl - cr) * (p - (sl - ε)) / (2ε)
        end
    end
    return uprime_inv(R.U, p)
end

impose_boundary_consumption!(R::RelaxedRankUtility, cf, cb, y) = impose_boundary_consumption!(R.U, cf, cb, y)

"""
    mixture_pairs(R, c, m) -> (c′, m′)

The consumption levels actually consumed and their masses: a state whose time-average consumption ĉ lies
inside a gap (lo, hi) consumes lo for the fraction (hi - ĉ)/(hi - lo) of the time and hi otherwise.
"""
function mixture_pairs(R::RelaxedRankUtility, c::AbstractVector, m::AbstractVector)
    cc = Float64[]; mm = Float64[]
    for i in eachindex(c)
        split = false
        for (lo, hi, _) in R.gaps
            if lo < c[i] < hi
                θ = (hi - c[i]) / (hi - lo)
                push!(cc, lo, hi); push!(mm, θ * m[i], (1 - θ) * m[i]); split = true; break
            end
        end
        split || (push!(cc, c[i]); push!(mm, m[i]))
    end
    return cc, mm
end
mixture_pairs(::AbstractUtility, c, m) = (c, m)

"""Mass of households whose time-average consumption lies inside a gap (i.e. who mix)."""
mixing_mass(R::RelaxedRankUtility, c, m) = sum(m[i] for i in eachindex(c) if any(lo < c[i] < hi for (lo, hi, _) in R.gaps); init=0.0)
mixing_mass(::AbstractUtility, c, m) = 0.0

growth_curvature(R::RelaxedRankUtility) = growth_curvature(R.U)
