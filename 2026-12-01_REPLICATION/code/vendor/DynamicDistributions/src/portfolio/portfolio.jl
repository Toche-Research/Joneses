# Portfolio choice (tex/models/08c_portfolio.tex; questions R1-R5 of tex/brainstorm/brainstorm-2026-10-14-11-38.tex): besides consumption, a household chooses an
# amount k ≥ 0 held in a risky asset with expected excess return π and volatility σ (idiosyncratic,
# i.i.d. across households), the rest in the safe asset at r:
#     da = (r a + π k + w z - c) dt + σ k dW,     a ≥ a_min,   0 ≤ k ≤ ℓ (a - a_min).
# HJB:  ρV = max_{c,k} U(c) + V'(r a + π k + w z - c) + ½σ²k²V'' + (Λ-part)V,
# FOC:  k = π T(a)/σ²,  T = -V'/V'' (absolute risk tolerance), clipped to [0, ℓ(a - a_min)]; where
# V'' ≥ 0 the bound binds. The diffusion term is discretized by central second differences (monotone);
# consumption by the upwind scheme of the rest of the package, with the expected excess return π k
# added to the drift. Open economy only (r, w, π, σ given): implicit iteration on V, with k taken
# from the previous iterate. At a_max the risky position is set to zero (no diffusion out of the
# grid; the grid must be wide enough that this is immaterial).

"""
    RiskyAsset(; π=0.04, σ=0.2, leverage=1.0)

Idiosyncratic risky asset: expected excess return π over the safe rate, volatility σ, and the bound on
the position k ≤ leverage·(a - a_min) (1: no borrowing to invest).
"""
Base.@kwdef struct RiskyAsset
    π::Float64 = 0.04
    σ::Float64 = 0.2
    leverage::Float64 = 1.0
end

"""Merton share of wealth in the risky asset for CRRA γ: π/(γσ²)."""
merton_share(A::RiskyAsset, γ) = A.π / (γ * A.σ^2)

"""Central first and second differences of V on each income state (interior points; ends copied)."""
function _central_derivatives(S::StateSpace, V::AbstractMatrix)
    na = S.na; d1 = similar(V); d2 = similar(V)
    for j in 1:S.nz, i in 2:na-1
        hf, hb = S.daf[i], S.dab[i]
        d1[i, j] = (V[i+1, j] - V[i-1, j]) / (hf + hb)
        d2[i, j] = 2 * ((V[i+1, j] - V[i, j]) / hf - (V[i, j] - V[i-1, j]) / hb) / (hf + hb)
    end
    d1[1, :] .= d1[2, :]; d1[na, :] .= d1[na-1, :]; d2[1, :] .= d2[2, :]; d2[na, :] .= d2[na-1, :]
    return d1, d2
end

"""Risky positions k(a, z) from V: the FOC clipped to [0, ℓ(a - a_min)]; zero at a_min and a_max."""
function portfolio_choice(S::StateSpace, V::AbstractMatrix, A::RiskyAsset)
    d1, d2 = _central_derivatives(S, V)
    kmax = A.leverage .* (S.a .- S.a[1])
    k = similar(V)
    for j in 1:S.nz, i in 1:S.na
        k[i, j] = d2[i, j] < 0 ? clamp(-A.π * d1[i, j] / (d2[i, j] * A.σ^2), 0.0, kmax[i]) : kmax[i]
    end
    k[1, :] .= 0.0; k[S.na, :] .= 0.0
    return k
end

"""Generator of the diffusion ½σ²k²∂²: central differences, rates to both neighbours (rows sum to 0)."""
function diffusion_generator(S::StateSpace, k::AbstractMatrix, σ::Real)
    na, nz = S.na, S.nz; N = na * nz
    rows = Int[]; cols = Int[]; vals = Float64[]
    for j in 1:nz, i in 2:na-1
        v = (σ * k[i, j])^2; v == 0 && continue
        hf, hb = S.daf[i], S.dab[i]; ix = i + (j - 1) * na
        up_ = v / (hf * (hf + hb)); dn = v / (hb * (hf + hb))
        push!(rows, ix, ix, ix); push!(cols, ix + 1, ix - 1, ix); push!(vals, up_, dn, -(up_ + dn))
    end
    sparse(rows, cols, vals, N, N)
end

"""Solution of the household problem with portfolio choice."""
struct PortfolioSolution
    V::Matrix{Float64}
    c::Matrix{Float64}
    k::Matrix{Float64}
    s::Matrix{Float64}            # expected drift of wealth r a + π k + w z - c
    A::SparseMatrixCSC{Float64,Int}
    iterations::Int
    distance::Float64
    converged::Bool
end

"""
    solve_portfolio_hjb(S, H, p, asset; Δ=1000, tol=1e-8, maxit=2000, V0=nothing) -> PortfolioSolution

Implicit upwind iteration for the HJB equation with consumption and portfolio choice, at prices p
(growth and policy budgets as in the rest of the package). The risky position of each iteration is
computed from the previous value function. `state_payoff`: an extra flow payoff on the (a, z) grid that
does not depend on the controls (e.g. rank in wealth, ωκG(a)).
"""
function solve_portfolio_hjb(S::StateSpace, H::Household, p::Prices, asset::RiskyAsset; Δ=1000.0, tol=1e-8, maxit=2000, V0=nothing,
                             state_payoff=nothing)
    V = V0 === nothing ? initial_value(S, H, p) : copy(V0)
    Az = income_generator(S); N = S.na * S.nz; Id = sparse(1.0I, N, N)
    ρ̂ = discount_rate(H, p); y0 = drift_income(S, H, p)     # with the annuity premium of H.mortality
    local up, A, k
    dist = Inf; n = 0
    for outer n in 1:maxit
        k = portfolio_choice(S, V, asset)
        up = upwind(V, S, H.utility, p; y=y0 .+ asset.π .* k)
        A = generator(S, up; Az=Az) + diffusion_generator(S, k, asset.σ)
        flow = state_payoff === nothing ? vec(up.u) : vec(up.u) .+ vec(state_payoff)
        Vnew = reshape(((1 / Δ + ρ̂) * Id - A) \ (flow .+ vec(V) ./ Δ), S.na, S.nz)
        all(isfinite, Vnew) || error("portfolio HJB: non-finite value function at iteration $n")
        dist = maximum(abs, Vnew .- V); V = Vnew
        dist < tol && break
    end
    converged = dist < tol
    converged || @warn @sprintf("portfolio HJB did not converge: %d iterations, distance %.2e", n, dist)
    k = portfolio_choice(S, V, asset)
    up = upwind(V, S, H.utility, p; y=y0 .+ asset.π .* k)
    A = generator(S, up; Az=Az) + diffusion_generator(S, k, asset.σ)
    PortfolioSolution(V, up.c, k, up.s, A, n, dist, converged)
end

"""
    solve_portfolio_open(sim, asset; kfe=FixedRowKFE()) -> NamedTuple

Open-economy household problem with portfolio choice (prices from the OpenEconomy closure) and its
stationary distribution: (sol, S, p, mass, density).
"""
function solve_portfolio_open(sim::Simulation, asset::RiskyAsset; kfe=FixedRowKFE(), kw...)
    m = sim.model; m.closure isa OpenEconomy || error("solve_portfolio_open: OpenEconomy closure required")
    S = StateSpace(m); p = prices(m.closure)
    sol = solve_portfolio_hjb(S, m.household, p, asset; kw...)
    A = population_generator(S, sol.A, m.household.mortality)     # death and rebirth for the population (mortality.jl)
    A === sol.A || (sol = PortfolioSolution(sol.V, sol.c, sol.k, sol.s, A, sol.iterations, sol.distance, sol.converged))
    g = solve_kfe(S, A, kfe); mass = vec(state_mass(S, g))
    return (sol=sol, S=S, p=p, mass=mass, density=g)
end
include("portfolio_rank.jl")
