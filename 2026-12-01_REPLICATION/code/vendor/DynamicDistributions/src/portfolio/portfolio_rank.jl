# Consumption rank with portfolio choice (research document, R1, R3, R4), open economy: the fixed point in
# the consumption CDF F of the rank model (src/rank/), with the portfolio HJB as the household block.
# κ, the kernel scale h and the grid of F come from the same economy with ω = 0 (with the risky asset),
# as in RankPreferences.

"""
    solve_portfolio_rank_open(sim, asset; ω, h_rel=0.026, damping=0.5, tol=1e-6, maxit=200, nc=400,
                              grid_quantile=0.999, bench=nothing) -> NamedTuple

Open economy with consumption rank and portfolio choice: payoff u(c) + ωκF(c) (or the form `payoff`). `bench` (the result for
ω = 0, from solve_portfolio_open) fixes κ, h and the grid of F; it is computed if not given. Returns the
solution, the stationary masses, F, κ, h, the convergence record and the benchmark.
"""
function solve_portfolio_rank_open(sim::Simulation, asset::RiskyAsset; ω, h_rel=0.026, damping=0.5, tol=1e-6, maxit=200, nc=400,
                                   grid_quantile=0.999, bench=nothing, kfe=FixedRowKFE(), payoff=AdditiveRank())
    base = sim.model.household.utility; ρ = sim.model.household.ρ
    sim.model.household.mortality isa NoMortality || error("solve_portfolio_rank_open: mortality is not implemented with rank (the rank household is built without it)")
    b = bench === nothing ? solve_portfolio_open(sim, asset; kfe=kfe) : bench
    S = b.S; p = b.p
    cb = vec(b.sol.c); mb = b.mass
    cbar = weighted_median(cb, mb); h = h_rel * cbar
    κ = rank_scale(cb, mb, base; h=h)[1]
    x = collect(range(0.75 * minimum(cb), 1.25 * quantile_interpolated(cb, mb, grid_quantile), length=nc))
    F = consumption_cdf(cb, mb, x; h=h)
    V = b.sol.V; hist = Float64[]; local sol, mass
    converged = false
    for it in 1:maxit
        U = RankUtility(base, ω * κ, F; payoff=payoff)
        sol = solve_portfolio_hjb(S, Household(U, ρ), p, asset; V0=V)
        V = sol.V
        mass = vec(state_mass(S, solve_kfe(S, sol.A, kfe)))
        Fnew = consumption_cdf(vec(sol.c), mass, x; h=h)
        d = kolmogorov_distance(Fnew, F); push!(hist, d)
        @info @sprintf("Portfolio rank fixed point %3d: sup|F̃ - F| = %.3e", it, d)
        if d < tol
            F = Fnew; converged = true; break
        end
        F = ConsumptionCDF(F.x, (1 - damping) .* F.F .+ damping .* Fnew.F)
    end
    converged || @warn @sprintf("portfolio rank fixed point (ω = %g) did not converge: distance %.2e", ω, hist[end])
    return (sol=sol, S=S, p=p, mass=mass, F=F, κ=κ, h=h, converged=converged, history=hist, bench=b)
end

"""
    wealth_rank(S, mass) -> Matrix (na × nz)

Rank in wealth at each grid point, G(a) = P(â < a) + ½P(â = a) (mid-rank for the mass at a grid point,
in particular at the borrowing limit), the same in every income state.
"""
function wealth_rank(S::StateSpace, mass::AbstractVector; h=0.0, scale=1.0)
    M = vec(sum(reshape(mass, S.na, S.nz), dims=2)); M ./= sum(M)
    if h > 0      # smoothed in ℓ(a) = log(1 + (a - a_min)/scale) with a logistic kernel of scale h
        ℓ = log.(1 .+ (S.a .- S.a[1]) ./ scale)
        G = [sum(M[j] * logistic_step(ℓ[i] - ℓ[j], h) for j in eachindex(M)) for i in eachindex(M)]
        return repeat(G, 1, S.nz)
    end
    below = cumsum(M) .- M
    return repeat(below .+ 0.5 .* M, 1, S.nz)
end

"""
    solve_portfolio_wealth_rank_open(sim, asset; ω, damping=0.5, tol=1e-6, maxit=200, bench=nothing)

Open economy with portfolio choice and rank in WEALTH: flow payoff u(c) + ωκ_G G(a), G the wealth CDF
(mid-rank). Unit: κ_G = u'(c̄)/g(ā) at the benchmark (ω = 0) medians of consumption and wealth, so that
ω is the flow payoff of one more unit of wealth from rank, at the median, relative to the marginal utility
of consumption: an extra utility return on wealth of ω at the median. Fixed point in G, damped;
`G0`, `V0` warm-start it (continuation in ω). `h` > 0 smooths G with a logistic kernel of scale h in
log(1 + (a - a_min)/median wealth) (0: exact mid-rank CDF). The iteration can run into a degenerate equilibrium in which
everyone accumulates to the top of the grid (a rat race in wealth): check the result.
"""
function solve_portfolio_wealth_rank_open(sim::Simulation, asset::RiskyAsset; ω, damping=0.5, tol=1e-6, maxit=200,
                                          bench=nothing, kfe=FixedRowKFE(), G0=nothing, V0=nothing, h=0.0)
    base = sim.model.household.utility; ρ = sim.model.household.ρ
    sim.model.household.mortality isa NoMortality || error("solve_portfolio_wealth_rank_open: mortality is not implemented with rank (the rank household is built without it)")
    b = bench === nothing ? solve_portfolio_open(sim, asset; kfe=kfe) : bench
    S = b.S; p = b.p
    cbar = weighted_median(vec(b.sol.c), b.mass)
    amed = quantile_interpolated(vec(repeat(S.a, 1, S.nz)), b.mass, 0.5)
    Gb = wealth_rank(S, b.mass; h=h, scale=amed); Gv = Gb[:, 1]
    ia = clamp(findfirst(>=(0.5), Gv), 2, S.na - 1)
    gmed = (Gv[ia+1] - Gv[ia-1]) / (S.a[ia+1] - S.a[ia-1])
    κ = uprime(base, cbar) / gmed
    G = G0 === nothing ? Gb : copy(G0)               # warm start (continuation in ω)
    V = V0 === nothing ? b.sol.V : copy(V0); hist = Float64[]; local sol, mass
    converged = false; H = Household(base, ρ)
    for it in 1:maxit
        sol = solve_portfolio_hjb(S, H, p, asset; V0=V, state_payoff=ω * κ .* G)
        V = sol.V
        mass = vec(state_mass(S, solve_kfe(S, sol.A, kfe)))
        Gnew = wealth_rank(S, mass; h=h, scale=amed)
        d = maximum(abs, Gnew .- G); push!(hist, d)
        @info @sprintf("Wealth-rank fixed point %3d: sup|G̃ - G| = %.3e", it, d)
        if d < tol
            G = Gnew; converged = true; break
        end
        G = (1 - damping) .* G .+ damping .* Gnew
    end
    converged || @warn @sprintf("wealth-rank fixed point (ω = %g) did not converge: distance %.2e", ω, hist[end])
    return (sol=sol, S=S, p=p, mass=mass, G=G, κ=κ, converged=converged, history=hist, bench=b)
end
