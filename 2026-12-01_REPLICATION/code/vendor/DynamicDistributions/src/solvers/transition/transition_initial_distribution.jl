# Transition from a non-stationary initial distribution back to the steady state (no shock).
# The economy starts from an initial condition derived from the steady-state distribution and
# converges to the steady state; prices along the path depend on the economy type:
#   OpenEconomy:   prices fixed → policies are the steady-state ones; only the KFE runs forward.
#   ClosedEconomy: capital path K(t) iterated (prices_at_capital) until K_supply(t) = K(t).
#   BondEconomy:   interest-rate path r(t) iterated until bond holdings stay at bond_supply.

# --------------------------------------------------------------------------- initial conditions
"""
    ScaledWealth(; fraction=0.5)

Every household's individual wealth moves toward the borrowing limit, a ↦ a_min + λ(a - a_min),
with λ chosen so that aggregate wealth equals `fraction` × its steady-state value. The joint
distribution of (rank, z) is kept.
"""
struct ScaledWealth <: AbstractInitialCondition
    fraction::Float64
end
ScaledWealth(; fraction=0.5) = ScaledWealth(fraction)

"""
    CompressedWealth(; factor=0.5)

Mean-preserving contraction of individual wealth around its mean: a ↦ ā + factor·(a - ā). Suited to bond
economies, where aggregate bond holdings are pinned by market clearing.
"""
struct CompressedWealth <: AbstractInitialCondition
    factor::Float64
end
CompressedWealth(; factor=0.5) = CompressedWealth(factor)

"""Map every state's wealth with f and put its mass on the grid by linear splitting
(conserves mass and, inside the grid, the mean exactly)."""
function remap_wealth(S::StateSpace, m::AbstractVector, f)
    m2 = zeros(length(m)); a = S.a
    for j in 1:S.nz, i in 1:S.na
        k = i + (j - 1) * S.na
        m[k] == 0 && continue
        x = clamp(f(a[i]), a[1], a[end])
        h = clamp(searchsortedlast(a, x), 1, S.na - 1)
        θ = (x - a[h]) / (a[h+1] - a[h])
        m2[h+(j-1)*S.na] += (1 - θ) * m[k]
        m2[h+1+(j-1)*S.na] += θ * m[k]
    end
    return m2
end

function initial_mass(S::StateSpace, ss::SteadyState, ic::ScaledWealth)
    m = vec(ss.g) .* state_weights(S); amin = S.a[1]
    ss.K - amin > 0 || error("ScaledWealth: steady-state aggregate wealth equals the borrowing limit")
    λ = (ic.fraction * ss.K - amin) / (ss.K - amin)
    0 < λ <= 1 || error("ScaledWealth: fraction × steady-state aggregate wealth = $(ic.fraction * ss.K) must lie in (a_min, $(ss.K)]")
    remap_wealth(S, m, a -> amin + λ * (a - amin))
end
function initial_mass(S::StateSpace, ss::SteadyState, ic::CompressedWealth)
    m = vec(ss.g) .* state_weights(S)
    ā = sum(vec(repeat(S.a, 1, S.nz)) .* m)
    remap_wealth(S, m, a -> ā + ic.factor * (a - ā))
end
describe_initial(ic::ScaledWealth) = "aggregate wealth at t = 0 = $(ic.fraction) × steady state (individual wealth scaled toward the borrowing limit)"
describe_initial(ic::CompressedWealth) = "individual wealth compressed around its mean by factor $(ic.factor)"

# --------------------------------------------------------------------------- the transition
"""
    InitialDistributionTransition(; initial_condition=ScaledWealth(), T=100, nt=400, maxit=300,
                                    tol=1e-5, update=ConstantRelaxation(relax=0.1))

Transition from `initial_condition` to the steady state. `update` is the path-update rule
(ConstantRelaxation/DecayingRelaxation for the capital path, ExcessDemandUpdate for the r path of a
bond economy); `maxit`, `tol` and `update` are not used in an open economy (no fixed point).
"""
struct InitialDistributionTransition{I<:AbstractInitialCondition,U<:AbstractPathUpdate} <: AbstractTransition
    initial_condition::I
    T::Float64
    nt::Int
    maxit::Int
    tol::Float64
    update::U
end
InitialDistributionTransition(; initial_condition=ScaledWealth(), T=100.0, nt=400, maxit=300, tol=1e-5,
                              update=ConstantRelaxation(relax=0.1)) =
    InitialDistributionTransition(initial_condition, T, nt, maxit, tol, update)

"""
    backward_hjb_path(S, H, V_T, prices_t, dt; values=false) -> (A_t, c_t) or (A_t, c_t, V_t)

Backward HJB along a price path: one implicit step of size dt per period from V_T. The policy at t_n
is chosen with V(t_{n+1}); with `values = true` the value functions V(t_n) are returned as well
(V_t[n] is the present discounted value of utility from t_n on, for every state). `utilities`, if
given, is the flow payoff at each date (the rank model: u + ωκF_t); otherwise H.utility at every date.
"""
function backward_hjb_path(S, H, V_T, prices_t::AbstractVector{Prices}, dt; values=false, utilities=nothing)
    nt = length(prices_t); N = S.na * S.nz; Id = sparse(1.0I, N, N); Az = income_generator(S)
    A_t = Vector{SparseMatrixCSC{Float64,Int}}(undef, nt); c_t = Vector{Matrix{Float64}}(undef, nt)
    V_t = Vector{Matrix{Float64}}(undef, values ? nt : 0)
    V = V_T
    for n in nt:-1:1
        up = upwind(V, S, utilities === nothing ? H.utility : utilities[n], prices_t[n]; y=drift_income(S, H, prices_t[n]))
        A = generator(S, up; Az=Az); A_t[n] = population_generator(S, A, H.mortality); c_t[n] = up.c
        V = reshape(((1 / dt + discount_rate(H, prices_t[n])) * Id - A) \ (vec(up.u) .+ vec(V) ./ dt), S.na, S.nz)
        values && (V_t[n] = V)
    end
    return values ? (A_t, c_t, V_t) : (A_t, c_t)
end

"""Forward KFE from mass m0 with generators A_t: masses at t_1..t_nt (and t_nt+1)."""
function forward_kfe_path(S, A_t, m0, dt)
    nt = length(A_t); N = S.na * S.nz; Id = sparse(1.0I, N, N)
    masses = Vector{Vector{Float64}}(undef, nt + 1); masses[1] = m0
    for n in 1:nt
        masses[n+1] = (Id - dt * sparse(A_t[n]')) \ masses[n]
    end
    validate_path_masses(masses)
    return masses
end

function solve_transition(sim::Simulation, ss::SteadyState, alg::InitialDistributionTransition)
    validate_transition(sim, alg)
    S = ss.state; H = sim.model.household; c = sim.model.closure; L = ss.L
    nt = alg.nt; dt = alg.T / nt; t = collect((0:nt-1) .* dt)
    av = vec(repeat(S.a, 1, S.nz)); w8 = state_weights(S)
    m0 = initial_mass(S, ss, alg.initial_condition)
    @info "InitialDistributionTransition: $(describe_initial(alg.initial_condition)); aggregate wealth: t = 0 $(sum(av .* m0)), steady state $(ss.K)"
    path, prices_t, A_t, c_t, masses, hist, converged, it = _iterate_transition(c, S, H, ss, m0, alg, t, dt, L)
    Ks = [sum(av .* masses[n]) for n in 1:nt]
    C = [sum(vec(c_t[n]) .* masses[n]) for n in 1:nt]
    r = [p.r for p in prices_t]; w = [p.w for p in prices_t]
    K = c isa ClosedEconomy ? path : Ks
    Y = c isa ClosedEconomy ? [output(c.technology, K[n], L) for n in 1:nt] : fill(NaN, nt)
    tfp = c isa ClosedEconomy ? fill(c.technology.tfp, nt) : fill(NaN, nt)
    gw = [gini(av, masses[n]) for n in 1:nt]
    gc = [gini(vec(c_t[n]), masses[n]) for n in 1:nt]
    gy = [gini(vec(w[n] .* S.z' .+ r[n] .* S.a), masses[n]) for n in 1:nt]
    gs = [reshape(masses[n] ./ w8, S.na, S.nz) for n in 1:nt]
    TransitionPath(t, tfp, r, w, K, Ks, C, Y, gw, gc, gy, gs, c_t, converged, it, isempty(hist) ? 0.0 : hist[end], hist)
end

# Open economy: prices fixed, the steady-state generator applies at every t; no iteration.
function _iterate_transition(c::OpenEconomy, S, H, ss, m0, alg, t, dt, L)
    nt = length(t); prices_t = fill(ss.prices, nt)
    A_t = fill(ss.A, nt); c_t = fill(ss.c, nt)
    masses = forward_kfe_path(S, A_t, m0, dt)
    return nothing, prices_t, A_t, c_t, masses, Float64[], true, 0
end

# Closed economy: iterate on the capital path (capital = aggregate wealth in equilibrium).
function _iterate_transition(c::ClosedEconomy, S, H, ss, m0, alg, t, dt, L)
    nt = length(t); av = vec(repeat(S.a, 1, S.nz))
    K0 = sum(av .* m0)
    K = ss.K .+ (K0 - ss.K) .* exp.(-t ./ (alg.T / 10))     # initial guess (any guess works; this one starts closer)
    hist = Float64[]; converged = false; it = 0
    local prices_t, A_t, c_t, masses
    for outer it in 1:alg.maxit
        prices_t = [prices_at_capital(c, K[n], L) for n in 1:nt]
        A_t, c_t = backward_hjb_path(S, H, ss.V, prices_t, dt)
        masses = forward_kfe_path(S, A_t, m0, dt)
        Ks = [sum(av .* masses[n]) for n in 1:nt]
        d = maximum(abs, Ks .- K); push!(hist, d)
        @info @sprintf("InitialDistributionTransition iteration %3d: max |aggregate wealth - capital| = %.3e", it, d)
        if d < alg.tol
            converged = true; break
        end
        K = update_path(alg.update, K, Ks, t, alg.T)
    end
    validate_convergence("InitialDistributionTransition", converged, it, hist[end], alg.tol, false)
    return K, prices_t, A_t, c_t, masses, hist, converged, it
end

# Bond economy: iterate on the interest-rate path with the excess-demand update (Moll's Huggett rule).
function _iterate_transition(c::BondEconomy, S, H, ss, m0, alg, t, dt, L)
    alg.update isa ExcessDemandUpdate || error("bond-economy transitions use update = ExcessDemandUpdate")
    nt = length(t); av = vec(repeat(S.a, 1, S.nz))
    r = fill(ss.prices.r, nt)
    ξ = alg.update.ξ0 .* exp.(-alg.update.ξ_decay .* (1:nt)) .- exp(-alg.update.ξ_decay * nt)
    hist = Float64[]; converged = false; it = 0
    local prices_t, A_t, c_t, masses
    for outer it in 1:alg.maxit
        prices_t = [prices_at_interest_rate(c, r[n], L) for n in 1:nt]
        A_t, c_t = backward_hjb_path(S, H, ss.V, prices_t, dt)
        masses = forward_kfe_path(S, A_t, m0, dt)
        dS = [sum(av .* masses[n+1]) - sum(av .* masses[n]) for n in 1:nt]
        d = maximum(abs, dS); push!(hist, d)
        @info @sprintf("InitialDistributionTransition (bonds) iteration %3d: max |dS| = %.3e", it, d)
        if d < alg.tol
            converged = true; break
        end
        r = r .- ξ .* dS
    end
    validate_convergence("InitialDistributionTransition (bonds)", converged, it, hist[end], alg.tol, false)
    return r, prices_t, A_t, c_t, masses, hist, converged, it
end

transition_label(alg::InitialDistributionTransition{<:ScaledWealth}) = "initial aggregate wealth ×$(alg.initial_condition.fraction)"
transition_label(alg::InitialDistributionTransition{<:CompressedWealth}) = "individual wealth compressed ×$(alg.initial_condition.factor)"
