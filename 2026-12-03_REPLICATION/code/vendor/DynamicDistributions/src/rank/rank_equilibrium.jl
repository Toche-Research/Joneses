# Stationary equilibrium with consumption rank: an outer fixed point in the consumption CDF F.
#   given F: solve the HJB with U = u + ωκF (exact argmax per cell), then the KFE, then compute the
#   consumption CDF F̃ implied by (c, m); update F ← (1-θ)F + θF̃ until sup|F̃ - F| < tol.
# Open economy: prices fixed. Bond economy: the F fixed point is nested inside a bisection on r.

"""
    RankSettings(; ω, h=0.002, damping=0.5, tol=1e-6, maxit=400, nc=300, Δ=1000.0, hjb_tol=1e-8, κ=nothing)

ω: weight on rank (in units of marginal utility at the benchmark median, see `rank_scale`);
h: scale of the logistic kernel smoothing the CDF (consumption units; 0 = exact CDF);
damping θ of the F update; tol on the Kolmogorov distance; nc: points of the consumption grid;
κ: the unit of ω (default: computed from the benchmark ω = 0 economy).
"""
Base.@kwdef struct RankSettings
    ω::Float64
    h::Float64 = 0.002
    damping::Float64 = 0.5
    tol::Float64 = 1e-6
    maxit::Int = 400
    nc::Int = 300
    Δ::Float64 = 1000.0
    hjb_tol::Float64 = 1e-8
    κ::Union{Nothing,Float64} = nothing
    mixing::Bool = false          # relaxed controls across consumption gaps (rank_mixing.jl)
    band::Float64 = 0.01          # relative width of the mixing band around each gap's slope
    hjb_maxit::Int = 10_000       # iterations of each (warm-started) HJB solve
    # non-concave payoffs (rank_entropic.jl): :exact (argmax per cell; with `mixing`, relaxed controls),
    # :entropic (logit consumption choice at temperature τ), :auto (exact, then entropic from the last F
    # if the exact iteration has not converged)
    method::Symbol = :exact
    σc_rel::Float64 = 0.01        # entropic: consumption noise (std) relative to median consumption, sets τ
    τ::Float64 = NaN              # entropic: temperature (NaN: from σc_rel)
    nodes::Int = 2000             # entropic: consumption nodes of the Gibbs distributions
    schedule::Symbol = :constant  # step of the F update: :constant (damping), :harmonic (fictitious play), :anderson
    memory::Int = 5               # anderson: number of past iterates
    patience::Int = 15            # anderson: iterations without improvement before backtracking
    θmin::Float64 = 0.02          # harmonic schedule: smallest step
    k0::Int = 10                  # harmonic schedule: θ_k = damping·k0/(k0 + k - 1)
    payoff::AbstractRankPayoff = AdditiveRank()   # the form U(c, F) (rank_payoff.jl)
end

"""Result of a rank equilibrium. `history` holds the Kolmogorov distance at every F iteration."""
struct RankSolution
    settings::RankSettings
    κ::Float64
    prices::Prices
    state::StateSpace
    utility::RankUtility
    mixing_mass::Float64          # mass of households mixing across a gap (0 without mixing)
    V::Matrix{Float64}
    c::Matrix{Float64}
    s::Matrix{Float64}
    g::Matrix{Float64}
    F::ConsumptionCDF
    converged::Bool
    iterations::Int
    history::Vector{Float64}
end

logistic_density(t, h) = (e = exp(-abs(t) / h); e / (h * (1 + e)^2))

"""
    rank_scale(c, m, base; h) -> (κ, median)

κ = u′(c̄)/f(c̄) at the median c̄ of the consumption distribution (c, m), with f the logistic-kernel
density of scale h: ω is then the ratio of the marginal payoff of rank to marginal utility at the median.
"""
function rank_scale(c::AbstractVector, m::AbstractVector, base::AbstractUtility; h)
    cm = weighted_median(c, m)
    f = sum(m[i] * logistic_density(cm - c[i], h) for i in eachindex(c))
    return uprime(base, cm) / f, cm
end

consumption_grid(c; nc, margin=0.25) = collect(range((1 - margin) * minimum(c), (1 + margin) * maximum(c), length=nc))

"""The F fixed point at given prices. Returns (sol, m, F, converged, iterations, history)."""
function rank_fixed_point(S, base, ρ, p, set::RankSettings, κ, F0::ConsumptionCDF; V0=nothing, kfe=FixedRowKFE())
    F = F0; V = V0; hist = Float64[]
    hjb = ImplicitHJB(Δ=set.Δ, tol=set.hjb_tol, maxit=set.hjb_maxit, strict=false)   # a failure is recorded, not fatal
    local sol, m, U
    converged = false; it = 0
    local Ueff
    for outer it in 1:set.maxit
        U = RankUtility(base, set.ω * κ, F; payoff=set.payoff)
        Ueff = set.mixing ? RelaxedRankUtility(U; band=set.band) : U
        sol = solve_hjb(S, Household(Ueff, ρ), p, hjb; V0=V)
        V = sol.V
        up = upwind(V, S, Ueff, p)                                # policies and generator of the final V
        m = vec(state_mass(S, solve_kfe(S, generator(S, up), kfe)))
        sol = HJBSolution(V, up.c, up.s, generator(S, up), sol.iterations, sol.distance, sol.converged)
        cc, mm = mixture_pairs(Ueff, vec(up.c), m)                # consumption levels actually consumed
        Fnew = consumption_cdf(cc, mm, F.x; h=set.h)
        d = kolmogorov_distance(Fnew, F); push!(hist, d)
        @info @sprintf("Rank fixed point %3d: sup|F̃ - F| = %.3e", it, d)
        if d < set.tol
            F = Fnew; converged = sol.converged; break         # converged only if the last HJB solve converged too
        end
        F = ConsumptionCDF(F.x, (1 - set.damping) .* F.F .+ set.damping .* Fnew.F)
    end
    validate_convergence("Rank fixed point (ω = $(set.ω))", converged, it, hist[end], set.tol, false)
    return sol, m, F, RankUtility(base, set.ω * κ, F; payoff=set.payoff), converged, it, hist, mixing_mass(Ueff, vec(sol.c), m)
end

"""Benchmark (ω = 0) consumption distribution at prices p, its CDF on a grid, and κ."""
function rank_benchmark(S, base, ρ, p, set::RankSettings)
    sol = solve_hjb(S, Household(base, ρ), p, ImplicitHJB(Δ=set.Δ, tol=set.hjb_tol, maxit=10_000))
    up = upwind(sol.V, S, base, p)
    m = vec(state_mass(S, solve_kfe(S, generator(S, up), FixedRowKFE())))
    c = vec(up.c)
    κ, _ = rank_scale(c, m, base; h=max(set.h, 1e-3 * (maximum(c) - minimum(c))))
    x = consumption_grid(c; nc=set.nc)
    return consumption_cdf(c, m, x; h=set.h), κ, sol.V
end

"""
    solve_rank_equilibrium(sim, set::RankSettings; F0=nothing, V0=nothing) -> RankSolution

Open economy (`OpenEconomy` closure): the F fixed point at the given prices. `F0`/`V0` warm-start the
iteration (continuation in ω or h); κ defaults to the benchmark value, so that ω has the same unit
along a continuation.
"""
function solve_rank_equilibrium(sim::Simulation, set::RankSettings; F0=nothing, V0=nothing)
    validate_simulation(sim)
    m = sim.model; m.closure isa OpenEconomy || error("solve_rank_equilibrium: open economy only; use solve_rank_bond_equilibrium")
    S = StateSpace(m); base = m.household.utility; ρ = m.household.ρ; p = prices(m.closure)
    Fb, κb, Vb = rank_benchmark(S, base, ρ, p, set)
    κ = set.κ === nothing ? κb : set.κ
    F0 === nothing && (F0 = Fb); V0 === nothing && (V0 = Vb)
    set.method in (:exact, :entropic, :auto) || error("RankSettings.method must be :exact, :entropic or :auto")
    if set.method !== :entropic
        sol, mass, F, U, conv, it, hist, mix = rank_fixed_point(S, base, ρ, p, set, κ, F0; V0=V0)
        (conv || set.method === :exact) &&
            return RankSolution(set, κ, p, S, U, mix, sol.V, sol.c, sol.s, mass_to_density(S, mass), F, conv, it, hist)
        @info "Rank fixed point: the exact iteration did not converge; switching to the entropic consumption choice"
        F0 = F; V0 = sol.V
    end
    τ = isnan(set.τ) ? benchmark_temperature(base, set.ω * κ, Fb, set) : set.τ   # from the benchmark, not from F0
    r = rank_fixed_point_entropic(S, base, ρ, p, set, set.ω * κ, F0; V0=V0, τ=τ)
    RankSolution(set, κ, p, S, RankUtility(base, set.ω * κ, r.F; payoff=set.payoff), 0.0, r.sol.V, r.sol.c, r.sol.s,
                 mass_to_density(S, r.m), r.F, r.converged, r.iterations, r.history)
end

"""
    solve_rank_bond_equilibrium(sim, set; F0=nothing, V0=nothing) -> RankSolution

Bond economy: bisection on r (the rule of `BisectionR`, bracket from the specification), with the F
fixed point solved at every r (warm-started from the previous r). κ is computed once, from the
benchmark at the initial r0, and kept fixed.
"""
function solve_rank_bond_equilibrium(sim::Simulation, set::RankSettings; F0=nothing, V0=nothing)
    validate_simulation(sim)
    m = sim.model; c = m.closure; e = sim.equilibrium
    c isa BondEconomy && e isa BisectionR || error("solve_rank_bond_equilibrium: BondEconomy with BisectionR")
    S = StateSpace(m); base = m.household.utility; ρ = m.household.ρ; L = labor_supply(m, S)
    rmin, rmax, r = e.rmin, e.rmax, e.r0
    Fb, κb, Vb = rank_benchmark(S, base, ρ, prices_at_interest_rate(c, r, L), set)
    κ = set.κ === nothing ? κb : set.κ
    F = F0 === nothing ? Fb : F0; V = V0 === nothing ? Vb : V0
    local sol, mass, U, conv, it, hist, p, mix
    for k in 1:e.maxit
        p = prices_at_interest_rate(c, r, L)
        sol, mass, F, U, conv, it, hist, mix = rank_fixed_point(S, base, ρ, p, set, κ, F; V0=V)
        V = sol.V
        excess = sum(vec(repeat(S.a, 1, S.nz)) .* mass) - c.bond_supply
        @info @sprintf("Rank bond equilibrium %2d: r = %.10f  excess bond holdings = %+.3e", k, r, excess)
        if excess > e.tol
            rmax = r; r = 0.5 * (r + rmin)
        elseif excess < -e.tol
            rmin = r; r = 0.5 * (r + rmax)
        else
            break
        end
        rmax - rmin < 1e-12 && (@warn "Rank bond equilibrium: bracket collapsed at r = $r"; break)
    end
    RankSolution(set, κ, p, S, U, mix, sol.V, sol.c, sol.s, mass_to_density(S, mass), F, conv, it, hist)
end
