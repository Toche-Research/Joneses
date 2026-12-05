# Utility functions.
# Interface (every subtype of AbstractUtility implements):
#   u(U, c)        utility
#   uprime(U, c)   marginal utility u′(c)
#   uprime_inv(U, x) inverse marginal utility (u′)⁻¹(x)
# Add a utility: a struct <: AbstractUtility, its three methods, and one include line in functions/functions.jl.


"""
    CRRA(γ)

Constant relative risk aversion: u(c) = c^(1-γ)/(1-γ), or log(c) when γ = 1.
"""
struct CRRA <: AbstractUtility
    γ::Float64
end

CRRA(; γ=2.0) = CRRA(Float64(γ))

u(U::CRRA, c) = U.γ == 1 ? log(c) : c^(1 - U.γ) / (1 - U.γ)

uprime(U::CRRA, c) = c^(-U.γ)

uprime_inv(U::CRRA, x) = x^(-1 / U.γ)

"""
    CARA(η)

Constant absolute risk aversion: u(c) = -exp(-η c)/η.
"""
struct CARA <: AbstractUtility
    η::Float64
end

CARA(; η=1.0) = CARA(Float64(η))

u(U::CARA, c) = -exp(-U.η * c) / U.η

uprime(U::CARA, c) = exp(-U.η * c)

uprime_inv(U::CARA, x) = -log(x) / U.η

# ── Second derivative and risk aversion ───────────────────────────────────────
uprime2(U::CRRA, c) = -U.γ * c^(-U.γ - 1)
uprime2(U::CARA, c) = -U.η * exp(-U.η * c)

"""
    relative_risk_aversion(U, c) = -c u''(c) / u'(c)

For any utility with `uprime2`; for the others, u'' by a central difference of u'.
"""
relative_risk_aversion(U::AbstractUtility, c) = -c * _uprime2(U, c) / uprime(U, c)
_uprime2(U, c) = hasmethod(uprime2, Tuple{typeof(U),typeof(c)}) ? uprime2(U, c) :
    (h = 1e-5 * max(abs(c), 1.0); (uprime(U, c + h) - uprime(U, c - h)) / (2h))

"""
    Power(σ)

CRRA written with σ, the inverse of the elasticity of intertemporal substitution (EIS = 1/σ):
u(c) = c^(1-σ)/(1-σ), or log(c) when σ = 1. Identical to `CRRA(σ)`; kept for experiments written in terms of the
EIS rather than risk aversion.
"""
struct Power <: AbstractUtility
    σ::Float64
end
Power(; σ=2.0) = Power(Float64(σ))
u(U::Power, c) = U.σ == 1 ? log(c) : c^(1 - U.σ) / (1 - U.σ)
uprime(U::Power, c) = c^(-U.σ)
uprime_inv(U::Power, x) = x^(-1 / U.σ)
uprime2(U::Power, c) = -U.σ * c^(-U.σ - 1)

"""
    QuasiLinear(β, θ)

u(c) = c - β c^(-θ)/θ (β, θ > 0): linear in c plus a power term that matters at low consumption. Marginal utility
u'(c) = 1 + β c^(-θ-1) is bounded below by 1, so absolute risk aversion falls with c and (u')⁻¹(x) is defined only
for x > 1; for x ≤ 1 the household would consume without bound, and `uprime_inv` returns Inf.
"""
struct QuasiLinear <: AbstractUtility
    β::Float64
    θ::Float64
end
QuasiLinear(; β=1.0, θ=1.0) = QuasiLinear(Float64(β), Float64(θ))
u(U::QuasiLinear, c) = c - U.β * c^(-U.θ) / U.θ
uprime(U::QuasiLinear, c) = 1 + U.β * c^(-U.θ - 1)
uprime_inv(U::QuasiLinear, x) = x > 1 ? ((x - 1) / U.β)^(-1 / (U.θ + 1)) : Inf
uprime2(U::QuasiLinear, c) = -U.β * (U.θ + 1) * c^(-U.θ - 2)

# ── Hybrids: a base utility combined with a GIVEN function F(c) ───────────────────
# F is exogenous here (any function of c, e.g. a fixed CDF). When F is the equilibrium distribution of
# consumption, use RankUtility (rank/), which updates F and handles the non-concavity it creates.
_dF(F, c) = (h = 1e-6 * max(abs(c), 1.0); (F(c + h) - F(c - h)) / (2h))

"""Solve V'(c) = x for c by bisection in log c on [1e-10, 1e10]; assumes V' strictly decreasing (V concave)."""
function _invert_marginal(Vp, x; lo=1e-10, hi=1e10, tol=1e-12, maxit=200)
    Vp(lo) <= x && return lo
    Vp(hi) >= x && return hi
    a, b = log(lo), log(hi)
    for _ in 1:maxit
        m = (a + b) / 2
        Vp(exp(m)) > x ? (a = m) : (b = m)
        b - a < tol && break
    end
    return exp((a + b) / 2)
end

"""
    LinearHybrid(base, F, weight)

V(c) = w u(c) + (1-w) F(c), w ∈ [0, 1], with `base` any utility and F a given function of c. V'(c) = w u'(c) +
(1-w) F'(c), with F' by central difference. (V')⁻¹ by bisection, valid when V is concave.
"""
struct LinearHybrid{B<:AbstractUtility,G} <: AbstractUtility
    base::B
    F::G
    weight::Float64
end
function LinearHybrid(; base=CRRA(2.0), F, weight=0.5)
    0 <= weight <= 1 || throw(ArgumentError("weight must be in [0, 1], got $weight"))
    LinearHybrid(base, F, Float64(weight))
end
u(U::LinearHybrid, c) = U.weight * u(U.base, c) + (1 - U.weight) * U.F(c)
uprime(U::LinearHybrid, c) = U.weight * uprime(U.base, c) + (1 - U.weight) * _dF(U.F, c)
uprime_inv(U::LinearHybrid, x) = U.weight == 1 ? uprime_inv(U.base, x) : _invert_marginal(c -> uprime(U, c), x)

"""
    CESHybrid(base, F, weight)

V(c) = u(c)^w F(c)^(1-w), w ∈ [0, 1]: a geometric (Cobb-Douglas) aggregate of the base utility and a given
function F; both must be positive where it is evaluated (not CRRA with γ ≥ 1 unless u is shifted).
V'(c) = V(c) [w u'(c)/u(c) + (1-w) F'(c)/F(c)]. (V')⁻¹ by bisection, valid when V is concave.
"""
struct CESHybrid{B<:AbstractUtility,G} <: AbstractUtility
    base::B
    F::G
    weight::Float64
end
function CESHybrid(; base=CRRA(0.5), F, weight=0.5)
    0 <= weight <= 1 || throw(ArgumentError("weight must be in [0, 1], got $weight"))
    CESHybrid(base, F, Float64(weight))
end
function u(U::CESHybrid, c)
    ub, Fc = u(U.base, c), U.F(c)
    (ub > 0 && Fc > 0) || throw(DomainError(c, "CESHybrid needs u(c) > 0 and F(c) > 0, got $ub and $Fc"))
    ub^U.weight * Fc^(1 - U.weight)
end
uprime(U::CESHybrid, c) = u(U, c) * (U.weight * uprime(U.base, c) / u(U.base, c) + (1 - U.weight) * _dF(U.F, c) / U.F(c))
uprime_inv(U::CESHybrid, x) = U.weight == 1 ? uprime_inv(U.base, x) : _invert_marginal(c -> uprime(U, c), x)

# ── Growth ─────────────────────────────────────────────────────────────────────
# With labor-augmenting growth at rate g, u(A ĉ) = A^(1-γ) u(ĉ) for CRRA, so the detrended HJB equation
# discounts at ρ̂ = ρ + (γ - 1)g (article, Section 5). Only homothetic utilities admit this.
"""
    growth_curvature(U) -> γ

The curvature that sets the growth-adjusted discount rate ρ + (γ - 1)g. Defined for CRRA (and for
payoffs built on a CRRA base, such as consumption rank); other utilities have no balanced growth path.
"""
growth_curvature(U::CRRA) = U.γ
growth_curvature(U::Power) = U.σ
growth_curvature(U::AbstractUtility) =
    error("growth g ≠ 0 needs a homothetic (CRRA) utility; $(nameof(typeof(U))) has no balanced growth path")

"""
    discount_rate(H, p) -> ρ̂

The rate at which the (detrended) HJB equation discounts: ρ when p.g = 0, ρ + (γ - 1)·g otherwise,
plus the death hazard of the household's mortality (0 without mortality).
"""
discount_rate(H::Household, p::Prices) = (p.g == 0 ? H.ρ : H.ρ + (growth_curvature(H.utility) - 1) * p.g) + hazard(H.mortality)
