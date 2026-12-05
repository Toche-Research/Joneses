# A change of regime at t = 0, unannounced before and permanent after: the economy's trend growth rate
# and/or its income process change (article, Section 5: growth slowdown or acceleration, a shock to the
# dispersion of labor income). Households keep their detrended wealth (productivity A is continuous) and
# their income state; the economy moves to the stationary (detrended) equilibrium of the new regime. It
# is run by PolicyTransition (field `regime`), alone or together with a redistribution policy.

abstract type AbstractRegime end

"""No change of regime: the economy keeps its growth rate and income process."""
struct NoRegimeChange <: AbstractRegime end

"""Placeholder for an income process that does not change."""
struct SameProcess end

"""
    RegimeChange(; growth=NaN, process=SameProcess(), rank_weight=NaN, rank_weight_rate=Inf)

From t = 0 on, the trend growth rate becomes `growth` (NaN: unchanged) and the income process becomes
`process` (a MarkovChain with as many states as before; households keep the index of their state).
With consumption rank, the weight ω moves from its initial value ω₀ to `rank_weight` (NaN: unchanged):
at once when `rank_weight_rate` is Inf, otherwise as ω_t = min(ω₀e^{rate·t}, rank_weight) (or max, for a
falling weight). With rate = (γ - 1)g this is case G-c of the article: a rank weight fixed in levels,
whose effective value rises with income, capped at `rank_weight`. Households foresee the path.
"""
struct RegimeChange{P} <: AbstractRegime
    growth::Float64
    process::P
    rank_weight::Float64
    rank_weight_rate::Float64
end
RegimeChange(growth, process) = RegimeChange(growth, process, NaN, Inf)
RegimeChange(; growth=NaN, process=SameProcess(), rank_weight=NaN, rank_weight_rate=Inf) =
    RegimeChange(Float64(growth), process, Float64(rank_weight), Float64(rank_weight_rate))

changes_growth(r::RegimeChange) = !isnan(r.growth)
changes_process(r::RegimeChange) = !(r.process isa SameProcess)
changes_rank_weight(r::RegimeChange) = !isnan(r.rank_weight)
changes_rank_weight(::NoRegimeChange) = false

"""The weight on rank at date t along the path (ω₀ before any change)."""
function rank_weight_at(r::RegimeChange, ω0::Real, t::Real)
    changes_rank_weight(r) || return Float64(ω0)
    isinf(r.rank_weight_rate) && return r.rank_weight
    ω = ω0 * exp(r.rank_weight_rate * t)
    return r.rank_weight >= ω0 ? min(ω, r.rank_weight) : max(ω, r.rank_weight)
end

describe(::NoRegimeChange) = ""
function describe(r::RegimeChange)
    parts = String[]
    changes_growth(r) && push!(parts, @sprintf("growth g = %.4g", r.growth))
    changes_rank_weight(r) && push!(parts, isinf(r.rank_weight_rate) ? @sprintf("rank weight ω = %.4g", r.rank_weight) :
                                          @sprintf("rank weight ω_t = ω₀e^{%.4g t}, up to %.4g", r.rank_weight_rate, r.rank_weight))
    changes_process(r) && push!(parts, "income process z = [" * join((@sprintf("%.4g", z) for z in r.process.z), ", ") *
                                       "], switching rates [" * join((@sprintf("%.4g", r.process.Λ[i, j]) for i in axes(r.process.Λ, 1) for j in axes(r.process.Λ, 2) if i != j), ", ") * "]")
    "from t = 0 on: " * join(parts, "; ")
end

"""
    terminal_simulation(sim, regime) -> Simulation

The economy after the change of regime: the closure's growth rate (with the bisection bracket of
`with_growth`) and the income process replaced; household, grid and algorithms unchanged.
"""
terminal_simulation(sim::Simulation, ::NoRegimeChange) = sim
function terminal_simulation(sim::Simulation, r::RegimeChange)
    s = changes_growth(r) ? with_growth(sim, r.growth) : sim
    H = s.model.household
    if changes_rank_weight(r)
        R = H.utility
        H = Household(RankPreferences(R.base, r.rank_weight, R.h_rel, R.damping, R.tol, R.maxit, R.nc, R.grid_quantile,
                                      R.path_tol, R.κ, R.h, R.xlo, R.xhi, R.payoff), H.ρ)
    end
    P = changes_process(r) ? r.process : s.model.process
    Simulation(s.name, s.description, Model(H, P, s.model.grid, s.model.closure), s.hjb, s.kfe, s.equilibrium)
end

validate_regime!(problems, ::NoRegimeChange, sim) = nothing
function validate_regime!(problems, r::RegimeChange, sim)
    check!(problems, changes_growth(r) || changes_process(r) || changes_rank_weight(r), "RegimeChange: give a new growth rate, income process or rank weight")
    if changes_rank_weight(r)
        check!(problems, sim.model.household.utility isa RankPreferences, "RegimeChange.rank_weight needs a household with RankPreferences")
        check!(problems, r.rank_weight >= 0, "RegimeChange.rank_weight must be ≥ 0")
        check!(problems, r.rank_weight_rate > 0, "RegimeChange.rank_weight_rate must be > 0 (Inf: at once)")
    end
    changes_growth(r) && check!(problems, isfinite(r.growth), "RegimeChange.growth must be finite")
    if changes_process(r)
        check!(problems, r.process isa MarkovChain, "RegimeChange.process must be a MarkovChain (households keep the index of their income state)")
        P0 = sim.model.process
        r.process isa MarkovChain && check!(problems, P0 isa MarkovChain && length(P0.z) == length(r.process.z),
               "RegimeChange.process must have as many states as the income process before the change ($(P0 isa MarkovChain ? length(P0.z) : "not a MarkovChain"))")
    end
end
rank_weight_at(::NoRegimeChange, ω0::Real, t::Real) = Float64(ω0)
