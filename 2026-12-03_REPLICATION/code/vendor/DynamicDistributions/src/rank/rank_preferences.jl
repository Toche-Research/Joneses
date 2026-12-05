# Consumption rank as a household preference, usable in every economy and algorithm of the package:
# Household(RankPreferences(base=CRRA(2.0), ω=0.05), ρ). The flow payoff is U(c) = u(c) + ωκF(c), where F
# is the equilibrium CDF of consumption; the household block solves the fixed point in F (rank_fixed_point)
# at the prices it is given, so that the equilibrium algorithms (bisection on r, relaxation on K, the open
# economy) and the redistribution experiments work unchanged.
#
# The unit κ, the kernel scale h and the consumption grid of F are fixed by the benchmark economy
# (ω = 0, same model otherwise): κ = u'(c̄)/f(c̄) at its median consumption c̄, h = h_rel·c̄, and the grid
# covers its consumption range with a margin. `calibrate_preferences` computes them once; a
# specification may also give them explicitly (then nothing is recomputed).

"""
    RankPreferences(; base=CRRA(2.0), ω=0.05, h_rel=0.026, damping=0.5, tol=1e-6, maxit=400, nc=300,
                      κ=NaN, h=NaN, xlo=NaN, xhi=NaN)

U(c) = U(c, F(c)), by default u_base(c) + ωκ F(c) (`payoff`: the form, rank_payoff.jl). ω: weight on rank, in units of marginal utility at the benchmark median
(κ); h_rel: kernel scale of the smoothed CDF as a fraction of benchmark median consumption (0.026:
the smoothing with which the fixed point converged up to ω = 0.2 in the open economy, h = 0.004 at a
median of 0.152; with half of it the fixed point can cycle, see the rank note, Section 4); damping,
tol, maxit: the fixed point in F; nc, xlo, xhi: the consumption grid of F, which covers benchmark
consumption from 0.75 × its minimum to 1.25 × its `grid_quantile` quantile (1: its maximum).
path_tol: tolerance on max_t sup|F̃_t - F_t| along a transition (1e-4: a policy experiment in the
production economy cycled at 2–7·10⁻⁵ once prices had converged). NaN entries are set by
`calibrate_preferences` from the benchmark (ω = 0) stationary equilibrium.
"""
struct RankPreferences{B<:AbstractUtility} <: AbstractUtility
    base::B
    ω::Float64
    h_rel::Float64
    damping::Float64
    tol::Float64
    maxit::Int
    nc::Int
    grid_quantile::Float64
    path_tol::Float64
    κ::Float64
    h::Float64
    xlo::Float64
    xhi::Float64
    payoff::AbstractRankPayoff     # the form U(c, F) (rank_payoff.jl): AdditiveRank (default), MultiplicativeRank, GeneralRank
end
RankPreferences(; base=CRRA(2.0), ω=0.05, h_rel=0.026, damping=0.5, tol=1e-6, maxit=400, nc=300, grid_quantile=0.999,
                path_tol=1e-4, κ=NaN, h=NaN, xlo=NaN, xhi=NaN, payoff=AdditiveRank()) =
    RankPreferences(base, Float64(ω), Float64(h_rel), Float64(damping), Float64(tol), maxit, nc, Float64(grid_quantile),
                    Float64(path_tol), Float64(κ), Float64(h), Float64(xlo), Float64(xhi), payoff)

is_calibrated(R::RankPreferences) = isfinite(R.κ) && isfinite(R.h) && isfinite(R.xlo) && isfinite(R.xhi)
rank_grid(R::RankPreferences) = collect(range(R.xlo, R.xhi, length=R.nc))
rank_settings(R::RankPreferences; hjb_tol=1e-8, Δ=1000.0) =
    RankSettings(ω=R.ω, h=R.h, damping=R.damping, tol=R.tol, maxit=R.maxit, nc=R.nc, κ=R.κ, Δ=Δ, hjb_tol=hjb_tol, payoff=R.payoff)
"""The flow payoff at a given CDF F."""
payoff(R::RankPreferences, F::ConsumptionCDF) = RankUtility(R.base, R.ω * R.κ, F; payoff=R.payoff)

# The base utility only serves as the initial guess of value functions (u(y)/ρ).
initial_value(S::StateSpace, H::Household{<:RankPreferences}, p::Prices) =
    u.(Ref(H.utility.base), max.(drift_income(S, p), 1e-10)) ./ discount_rate(H, p)
growth_curvature(R::RankPreferences) = growth_curvature(R.base)
u(R::RankPreferences, c) = error("RankPreferences: the payoff depends on the CDF F; use payoff(R, F)")

"""
    calibrate_preferences(sim; policy=NoPolicy()) -> Simulation

If the household has RankPreferences with unset κ, h or grid, solve the benchmark (ω = 0: the base
utility, no policy) stationary equilibrium and fix them from it; otherwise return `sim` unchanged.
"""
calibrate_preferences(sim::Simulation) = sim
function calibrate_preferences(sim::Simulation{<:Model{<:Household{<:RankPreferences}}})
    R = sim.model.household.utility
    is_calibrated(R) && return sim
    bench = _with_utility(sim, R.base)
    ss = solve_steady_state(bench)
    m = steady_state_mass(ss); c = vec(ss.c)
    cbar = weighted_median(c, m)
    h = isfinite(R.h) ? R.h : R.h_rel * cbar
    κ = isfinite(R.κ) ? R.κ : rank_scale(c, m, R.base; h=h)[1]
    # the grid covers benchmark consumption up to its grid_quantile (with a 25% margin each side), so that
    # its spacing stays well below h where the mass is; above it F = 1 (the richest consumers' rank is 1)
    ctop = R.grid_quantile >= 1 ? maximum(c) : quantile_interpolated(c, m, R.grid_quantile)
    xlo = isfinite(R.xlo) ? R.xlo : 0.75 * minimum(c); xhi = isfinite(R.xhi) ? R.xhi : 1.25 * ctop
    @info @sprintf("RankPreferences calibrated on the benchmark (ω = 0): median consumption %.6g, h = %.4g, κ = %.6g, grid [%.4g, %.4g], spacing %.3g",
                   cbar, h, κ, xlo, xhi, (xhi - xlo) / (R.nc - 1))
    (xhi - xlo) / (R.nc - 1) > h && @warn "RankPreferences: the grid spacing of F exceeds the kernel scale h; raise nc or lower grid_quantile"
    R2 = RankPreferences(R.base, R.ω, R.h_rel, R.damping, R.tol, R.maxit, R.nc, R.grid_quantile, R.path_tol, κ, h, xlo, xhi, R.payoff)
    return _with_utility(sim, R2)
end
_with_utility(sim::Simulation, U) =
    Simulation(sim.name, sim.description,
               Model(Household(U, sim.model.household.ρ), sim.model.process, sim.model.grid, sim.model.closure),
               sim.hjb, sim.kfe, sim.equilibrium)

"""
Household block with consumption rank: the fixed point in F at prices p (warm-started from `warm[]`,
or from the CDF of the base-utility household at p), returning the HJB solution with the policies and
generator of the final F, the density, aggregate wealth; `warm[]` is set to the equilibrium F.
"""
function household_block(S, H::Household{<:RankPreferences}, p, hjb, kfe; V0=nothing, warm=nothing)
    R = H.utility
    is_calibrated(R) || error("RankPreferences are not calibrated: solve with solve_steady_state (which calls calibrate_preferences)")
    x = rank_grid(R)
    F0 = warm !== nothing && warm[] isa ConsumptionCDF ? warm[] : begin
        b = solve_hjb(S, Household(R.base, H.ρ), p, ImplicitHJB(Δ=1000.0, tol=1e-8, maxit=10_000); V0=V0)
        mb = vec(state_mass(S, solve_kfe(S, b.A, kfe)))
        consumption_cdf(vec(b.c), mb, x; h=R.h)
    end
    set = rank_settings(R; hjb_tol=hjb isa ImplicitHJB ? hjb.tol : 1e-8)
    sol, m, F, U, conv, it, hist, mix = rank_fixed_point(S, R.base, H.ρ, p, set, R.κ, F0; V0=V0, kfe=kfe)
    warm === nothing || (warm[] = F)
    g = mass_to_density(S, m)
    sol = HJBSolution(sol.V, sol.c, sol.s, sol.A, sol.iterations, sol.distance, conv)
    return sol, g, asset_supply(S, g)
end

function validate!(problems, R::RankPreferences)
    validate!(problems, R.base)
    check!(problems, R.ω >= 0, "RankPreferences.ω must be ≥ 0, got $(R.ω)")
    check!(problems, R.h_rel > 0 || isfinite(R.h), "RankPreferences.h_rel must be > 0")
    check!(problems, 0 < R.damping <= 1, "RankPreferences.damping must be in (0, 1]")
    check!(problems, R.nc >= 10, "RankPreferences.nc must be ≥ 10")
end
