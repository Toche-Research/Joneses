# The functional form U(c, F) of the rank payoff: a swappable ingredient of RankUtility.
#
# Interface of an `AbstractRankPayoff` P, with `base` the base utility u and `w` the weight on rank:
#   rank_payoff(P, base, w, c, F)          U(c, F)
#   rank_payoff_c(P, base, w, c, F)        ∂U/∂c at fixed F
#   rank_payoff_F(P, base, w, c, F)        ∂U/∂F
#   cell_maximizer(P, base, w, p, lo, hi, Flo, f)   argmax over c ∈ [lo, hi] of U(c, Flo + f(c - lo)) - p·c
# The default `cell_maximizer` solves the first-order condition dU/dc = ∂cU + f·∂FU = p on the cell by
# a scan and bisection (and compares the end points), so a new form only needs the first three methods;
# `AdditiveRank` has the closed form of the appendix. On the top cell hi = ∞ and F = 1.

"""U(c, F) = u(c) + w·F: the additive form (Appendix A §8), with a closed-form maximizer per cell."""
struct AdditiveRank <: AbstractRankPayoff end

"""
    MultiplicativeRank()

U(c, F) = u(c)·(1 + w·F): rank scales utility, so it needs u > 0 where it is evaluated (CRRA with γ < 1,
`Power(σ < 1)`, or a shifted base); with u < 0 rank would lower the payoff. Checked when a `RankUtility`
is built.
"""
struct MultiplicativeRank <: AbstractRankPayoff end

"""
    GeneralRank(U, Uc, UF)

U(c, F) given as a function `U(base, w, c, F)` with its partial derivatives `Uc(base, w, c, F)` and
`UF(base, w, c, F)` (same arguments). The maximizer on each cell is found from the first-order condition
by bisection after a scan of the derivative on the cell (`cell_maximizer`), so U need not be concave in c:
every local maximum further apart than the scan step is found and the best one is kept. Not serializable:
for use in Julia, not in a saved specification.
"""
struct GeneralRank{A,B,C} <: AbstractRankPayoff
    U::A
    Uc::B
    UF::C
end

rank_payoff(::AdditiveRank, base, w, c, F) = u(base, c) + w * F
rank_payoff_c(::AdditiveRank, base, w, c, F) = uprime(base, c)
rank_payoff_F(::AdditiveRank, base, w, c, F) = w

rank_payoff(::MultiplicativeRank, base, w, c, F) = u(base, c) * (1 + w * F)
rank_payoff_c(::MultiplicativeRank, base, w, c, F) = uprime(base, c) * (1 + w * F)
rank_payoff_F(::MultiplicativeRank, base, w, c, F) = u(base, c) * w

rank_payoff(P::GeneralRank, base, w, c, F) = P.U(base, w, c, F)
rank_payoff_c(P::GeneralRank, base, w, c, F) = P.Uc(base, w, c, F)
rank_payoff_F(P::GeneralRank, base, w, c, F) = P.UF(base, w, c, F)

"""Total derivative dU/dc on a cell where F = Flo + f(c - lo) (F linear in c with slope f)."""
cell_slope(P, base, w, c, F, f) = rank_payoff_c(P, base, w, c, F) + f * rank_payoff_F(P, base, w, c, F)

# Additive form: on a cell with density f the first-order condition u′(c) + w·f = p gives
# c = (u′)⁻¹(p - w·f), clamped to the cell (the cell's payoff is concave, so the clamp is the maximizer).
function cell_maximizer(::AdditiveRank, base, w, p, lo, hi, Flo, f)
    q = p - w * f
    q > 0 ? clamp(uprime_inv(base, q), lo, hi) : hi
end

# Generic form: the first-order condition dU/dc(c) = p is solved by bisection on [lo, hi] (on [lo, c_hi]
# with c_hi from a bracket search when hi = ∞). The slope dU/dc - p is sampled at `scan` + 1 points of the
# cell; on every sub-interval where it goes from positive to negative a local maximum is bracketed and
# bisected, so a cell on which dU/dc crosses p several times (possible for a non-concave form, e.g. the
# multiplicative form on a cell with a steep density) is still maximized provided the crossings are
# further apart than the scan step. Every candidate is compared with the end points by the value
# U(c, F(c)) - p·c, and the best one is returned.
function cell_maximizer(P::AbstractRankPayoff, base, w, p, lo, hi, Flo, f; scan::Int=8)
    Fat(c) = Flo + f * (c - lo)
    obj(c) = rank_payoff(P, base, w, c, Fat(c)) - p * c
    slope(c) = cell_slope(P, base, w, c, Fat(c), f) - p
    a = lo; b = hi
    if !isfinite(b)                                   # top cell: F = 1, find a point where the slope is negative
        b = max(2lo, 1e-3)
        while slope(b) > 0 && b < 1e10; b *= 2; end
        isfinite(obj(b)) || return a
    end
    best_c = a; best_v = obj(a)
    vb = obj(b); vb > best_v && (best_c = b; best_v = vb)
    xs = range(a, b, length=scan + 1)
    sprev = slope(a)
    for i in 1:scan
        snext = slope(xs[i+1])
        if sprev > 0 && snext <= 0                     # a local maximum in (xs[i], xs[i+1]] (a sample point can be the maximizer itself)
            x, y = xs[i], xs[i+1]
            for _ in 1:100
                m = 0.5 * (x + y)
                slope(m) > 0 ? (x = m) : (y = m)
                y - x < 1e-13 * max(1.0, y) && break
            end
            c = 0.5 * (x + y); v = obj(c)
            v > best_v && (best_c = c; best_v = v)
        end
        sprev = snext
    end
    return best_c
end

describe(::AdditiveRank) = "U(c, F) = u(c) + w·F"
describe(::MultiplicativeRank) = "U(c, F) = u(c)·(1 + w·F)"
describe(::GeneralRank) = "U(c, F) given as a function with its partial derivatives"
FIELD_DEFAULTS[:payoff] = AdditiveRank()
