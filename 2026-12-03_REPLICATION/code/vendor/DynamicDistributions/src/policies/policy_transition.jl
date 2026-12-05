# The redistribution experiment: start from the stationary equilibrium without policy, apply a one-time
# policy to the distribution at t = 0 and/or put a budget policy in force from t = 0 (unannounced
# before t = 0; a permanent policy is announced when it is implemented), and follow the economy to the
# stationary equilibrium with the policy (permanent policy) or back to the initial one (one-time or
# temporary policy).
#
# Along the path:  prices as in the closure (open: fixed; bond: r(t) clears the bond market; production:
# the capital path K(t) sets r(t), w(t)), and, for a policy that raises revenue, the lump-sum transfer
# T(t) equals the revenue at t. The path of prices and transfers is the fixed point of
#     backward HJB (from the terminal value function) → forward KFE (from the post-policy distribution)
#     → excess demand / revenue → update.

"""Choose the path update from the closure (relaxation on the capital path, excess-demand rule on r)."""
struct AutomaticUpdate <: AbstractPathUpdate end

"""
    PolicyTransition(; onetime=NoPolicy(), budget_policy=NoPolicy(), duration=Inf, T=200, nt=400,
                       maxit=300, tol=1e-5, update=AutomaticUpdate(), ngroups=5, regime=NoRegimeChange())

Redistribution experiment. `onetime` acts on the distribution at t = 0; `budget_policy` is in force for
t < `duration` (Inf: permanent). `ngroups` groups of households defined by their pre-policy wealth
(quantile groups) are followed along the path. `regime`: a permanent, unannounced change of the growth
rate and/or of the income process at t = 0 (`RegimeChange`), alone or with a policy.
"""
struct PolicyTransition{O<:AbstractPolicy,B<:AbstractPolicy,U<:AbstractPathUpdate,R<:AbstractRegime} <: AbstractTransition
    onetime::O
    budget_policy::B
    duration::Float64
    T::Float64
    nt::Int
    maxit::Int
    tol::Float64
    update::U
    ngroups::Int
    regime::R
end
PolicyTransition(onetime, budget_policy, duration, T, nt, maxit, tol, update, ngroups) =
    PolicyTransition(onetime, budget_policy, duration, T, nt, maxit, tol, update, ngroups, NoRegimeChange())
PolicyTransition(; onetime=NoPolicy(), budget_policy=NoPolicy(), duration=Inf, T=200.0, nt=400, maxit=300,
                 tol=1e-5, update=AutomaticUpdate(), ngroups=5, regime=NoRegimeChange()) =
    PolicyTransition(onetime, budget_policy, Float64(duration), Float64(T), nt, maxit, tol, update, ngroups, regime)

describe(alg::PolicyTransition) = join(filter(!isempty, [
    describe(alg.regime),
    alg.onetime isa NoPolicy ? "" : "at t = 0: " * describe(alg.onetime),
    alg.budget_policy isa NoPolicy ? "" : (isfinite(alg.duration) ? "for t < $(alg.duration): " : "from t = 0 on: ") * describe(alg.budget_policy)]), "; ")
transition_label(alg::PolicyTransition) = describe(alg)

"""Results of a policy experiment that the generic TransitionPath does not hold."""
struct PolicyResults
    description::String
    initial::SteadyState              # stationary equilibrium before the policy
    terminal::SteadyState             # stationary equilibrium the path converges to
    m_pre::Vector{Float64}            # masses before the policy (t = 0⁻)
    V::Vector{Matrix{Float64}}        # V(a, z, t_n): present discounted value of utility from t_n on
    u::Vector{Matrix{Float64}}        # flow utility u(c(a, z, t_n))
    y::Vector{Matrix{Float64}}        # disposable income at t_n
    transfer::Vector{Float64}         # lump-sum transfer T(t_n)
    revenue::Vector{Float64}          # revenue at t_n (equals the transfer at convergence)
    groups::Dict{String,Any}          # households followed by pre-policy wealth group (see follow_groups)
end

_update(alg::PolicyTransition, c::ClosedEconomy) = alg.update isa AutomaticUpdate ? ConstantRelaxation(relax=0.1) : alg.update
_update(alg::PolicyTransition, c::BondEconomy) = alg.update isa AutomaticUpdate ? ExcessDemandUpdate() : alg.update
_update(alg::PolicyTransition, c::OpenEconomy) = alg.update

_base_prices(c::OpenEconomy, x, L) = prices(c)
_base_prices(c::BondEconomy, r, L) = prices_at_interest_rate(c, r, L)
_base_prices(c::ClosedEconomy, K, L) = prices_at_capital(c, K, L)

function solve_transition(sim::Simulation, ss::SteadyState, alg::PolicyTransition)
    validate_transition(sim, alg)
    S = ss.state
    H = get(ss.extras, "household", sim.model.household)        # with calibrated preferences (rank model)
    rank = H.utility isa RankPreferences
    pol = alg.budget_policy; active_policy = !(pol isa NoPolicy)
    permanent = active_policy && !isfinite(alg.duration)
    @info "PolicyTransition: $(describe(alg))"
    # the stationary equilibrium with the policy, with the household of the initial one (preferences
    # calibrated on a benchmark, as in the rank model, are not recalibrated)
    simH = Simulation(sim.name, sim.description, Model(H, sim.model.process, sim.model.grid, sim.model.closure), sim.hjb, sim.kfe, sim.equilibrium)
    # a change of regime: the stationary equilibrium of the new economy (growth rate, income process)
    regime = alg.regime; newregime = !(regime isa NoRegimeChange)
    simT = terminal_simulation(simH, regime)
    ssT = (permanent || newregime) ? solve_steady_state(widen_bracket(simT, return_wedge(pol)); policy=pol) : ss
    ssT.converged || @warn "PolicyTransition: the terminal stationary equilibrium did not converge"
    ssT.state.a == S.a || error("the stationary equilibria before and after the policy must share the wealth grid")
    (newregime && changes_process(regime)) || ssT.state.z == S.z || error("the stationary equilibria before and after the policy must share the state space")
    ssT.state.nz == S.nz && state_weights(ssT.state) == state_weights(S) || error("a new income process must keep the number of states and their weights")
    # along the path households face the new economy: its generator of income states, its growth rate
    # (prices from the terminal closure) and its labor supply
    S0 = S; S = ssT.state; c = simT.model.closure; L = ssT.L
    if newregime && changes_process(regime)
        L0 = sum(vec(repeat(S.z', S0.na, 1)) .* steady_state_mass(ss))     # new productivities, old distribution
        abs(L0 - L) > 1e-8 * L && @warn @sprintf("PolicyTransition: labor supply jumps from %.6g to %.6g at t = 0 and then moves to its stationary value %.6g; the path uses the stationary value (exact for mean-preserving changes)", ss.L, L0, L)
    end
    nt = alg.nt; dt = alg.T / nt; t = collect((0:nt-1) .* dt)
    av = vec(repeat(S.a, 1, S.nz)); w8 = state_weights(S)
    m_pre = steady_state_mass(ss)            # households keep their wealth and the index of their income state
    fmap = wealth_map(alg.onetime, S0, m_pre)
    m0 = remap_states(S, m_pre, fmap)
    @info @sprintf("PolicyTransition: aggregate wealth before %.8g, after the one-time policy %.8g, in the terminal steady state %.8g",
                   sum(av .* m_pre), sum(av .* m0), ssT.K)
    active = [active_policy && t[n] < alg.duration for n in 1:nt]
    raises = active_policy && raises_revenue(pol)
    upd = _update(alg, c)
    # initial guesses
    T_end = transfer(ssT.prices.budget)
    Tpath = [active[n] ? (raises ? T_end : 0.0) : 0.0 for n in 1:nt]
    x = c isa ClosedEconomy ? ssT.K .+ (sum(av .* m0) - ssT.K) .* exp.(-t ./ (alg.T / 10)) :
        c isa BondEconomy ? fill(ssT.prices.r, nt) : zeros(nt)
    ξ = upd isa ExcessDemandUpdate ? upd.ξ0 .* exp.(-upd.ξ_decay .* (1:nt)) .- exp(-upd.ξ_decay * nt) : Float64[]
    # rank model: the path of the consumption CDF F_t is a third unknown (guess: from the initial to the
    # terminal CDF at the speed of the capital guess)
    if rank
        R = H.utility; xg = rank_grid(R)
        # the rank preference at each date (the weight can move along the path: RegimeChange.rank_weight)
        Rt = [(ω = rank_weight_at(regime, R.ω, t[n]); ω == R.ω ? R : RankPreferences(R.base, ω, R.h_rel, R.damping, R.tol, R.maxit, R.nc,
              R.grid_quantile, R.path_tol, R.κ, R.h, R.xlo, R.xhi)) for n in 1:nt]
        F0 = ss.extras["F"]; FT = ssT.extras["F"]
        Fpath = [ConsumptionCDF(xg, FT.F .+ (F0.F .- FT.F) .* exp(-t[n] / (alg.T / 10))) for n in 1:nt]
    end
    hist = Float64[]; converged = false; it = 0
    local prices_t, A_t, c_t, V_t, masses, Rev, Tused, Fused
    for outer it in 1:alg.maxit
        Tused = copy(Tpath)                                           # the transfer path of this iteration
        prices_t = [begin p = _base_prices(c, x[n], L); active[n] ? with_budget(p, budget(pol, S, Tpath[n])) : p end for n in 1:nt]
        utilities = rank ? [payoff(Rt[n], Fpath[n]) for n in 1:nt] : nothing
        rank && (Fused = Fpath)
        A_t, c_t, V_t = backward_hjb_path(S, H, ssT.V, prices_t, dt; values=true, utilities=utilities)
        masses = forward_kfe_path(S, A_t, m0, dt)
        if rank
            Fnew = [consumption_cdf(vec(c_t[n]), masses[n], xg; h=R.h) for n in 1:nt]
            dFt = [kolmogorov_distance(Fnew[n], Fpath[n]) for n in 1:nt]
            dF, nF = findmax(dFt)
        else
            dF = 0.0; nF = 1
        end
        Rev = [active[n] ? revenue(prices_t[n].budget, S, prices_t[n], masses[n]) : 0.0 for n in 1:nt]
        Ks = [sum(av .* masses[n]) for n in 1:nt]
        dS = [sum(av .* masses[n+1]) - sum(av .* masses[n]) for n in 1:nt]     # change in aggregate bonds
        dprice = c isa ClosedEconomy ? maximum(abs, Ks .- x) : c isa BondEconomy ? maximum(abs, dS) : 0.0
        dT = raises ? maximum(abs, Rev .- Tpath) / max(maximum(abs, Rev), eps()) : 0.0     # relative to the revenue
        d = max(dprice, dT); push!(hist, max(d, dF))
        @info @sprintf("PolicyTransition iteration %3d: price-path distance %.3e, transfer distance (relative) %.3e%s", it, dprice, dT,
                       rank ? @sprintf(", CDF path distance %.3e (largest at t = %.2f)", dF, t[nF]) : "")
        if (d < alg.tol && (!rank || dF < R.path_tol)) || (c isa OpenEconomy && !raises && !rank)
            converged = true; break
        end
        if c isa ClosedEconomy
            x = update_path(upd, x, Ks, t, alg.T)
        elseif c isa BondEconomy
            x = x .- ξ .* dS
        end
        raises && (Tpath = Rev)
        rank && (Fpath = [ConsumptionCDF(xg, (1 - R.damping) .* Fpath[n].F .+ R.damping .* Fnew[n].F) for n in 1:nt])
    end
    validate_convergence("PolicyTransition", converged, it, hist[end], alg.tol, false)
    # the generic path
    Ks = [sum(av .* masses[n]) for n in 1:nt]
    C = [sum(vec(c_t[n]) .* masses[n]) for n in 1:nt]
    r = [p.r for p in prices_t]; w = [p.w for p in prices_t]
    K = c isa ClosedEconomy ? x : Ks
    Y = c isa ClosedEconomy ? [output(c.technology, K[n], L) for n in 1:nt] : fill(NaN, nt)
    tfp = c isa ClosedEconomy ? fill(c.technology.tfp, nt) : fill(NaN, nt)
    y_t = [income(S, prices_t[n]) for n in 1:nt]
    gw = [gini(av, masses[n]) for n in 1:nt]
    gc = [gini(vec(c_t[n]), masses[n]) for n in 1:nt]
    gy = [gini(vec(y_t[n]), masses[n]) for n in 1:nt]
    gs = [reshape(masses[n] ./ w8, S.na, S.nz) for n in 1:nt]
    u_t = rank ? [u.(Ref(payoff(Rt[n], Fused[n])), c_t[n]) for n in 1:nt] : [u.(Ref(H.utility), c_t[n]) for n in 1:nt]
    groups = follow_groups(S, m_pre, fmap, A_t, dt, t, c_t, V_t, ss; ngroups=alg.ngroups)
    res = PolicyResults(describe(alg), ss, ssT, m_pre, V_t, u_t, y_t, Tused, Rev, groups)
    TransitionPath(t, tfp, r, w, K, Ks, C, Y, gw, gc, gy, gs, c_t, converged, it, hist[end], hist, res)
end

"""
    follow_groups(S, m_pre, fmap, A_t, dt, t, c_t, V_t, ss; ngroups) -> Dict

Households are grouped by their wealth before the policy: `ngroups` quantile groups (a state whose
mass straddles a boundary is split in proportion). Each group's masses are moved by the one-time
policy and pushed forward with the same generators as the whole economy (the KFE is linear), which
gives, per group and date: mean wealth, consumption, flow utility and value (present discounted
utility), and the share of the group in each wealth quantile group at that date (mobility). The
value of each group before the policy (steady state) is also returned.
"""
function follow_groups(S, m_pre, fmap, A_t, dt, t, c_t, V_t, ss; ngroups=5)
    nt = length(t); N = length(m_pre); av = vec(repeat(S.a, 1, S.nz))
    G = quantile_groups(av, m_pre, ngroups)                     # N × ngroups, rows sum to m_pre
    M0 = hcat([remap_states(S, G[:, g], fmap) for g in 1:ngroups]...)
    Id = sparse(1.0I, N, N)
    Ms = Vector{Matrix{Float64}}(undef, nt); Ms[1] = M0
    for n in 1:nt-1
        Ms[n+1] = lu(Id - dt * sparse(A_t[n]')) \ Ms[n]
    end
    out = Dict{String,Any}("ngroups" => ngroups, "t" => t)
    mass = vec(sum(G, dims=1))
    for (name, f) in (("wealth", n -> av), ("consumption", n -> vec(c_t[n])), ("value", n -> vec(V_t[n])))
        out["mean_$name"] = [sum(f(n) .* Ms[n][:, g]) / mass[g] for n in 1:nt, g in 1:ngroups]
    end
    out["mass"] = mass
    out["value_before"] = [sum(vec(ss.V) .* G[:, g]) / mass[g] for g in 1:ngroups]
    out["wealth_before"] = [sum(av .* G[:, g]) / mass[g] for g in 1:ngroups]
    # mobility: share of group g in the date-n quantile groups of the whole population
    mob = zeros(nt, ngroups, ngroups)
    for n in 1:nt
        mtot = vec(sum(Ms[n], dims=2))
        Q = quantile_groups(av, mtot, ngroups)                   # split of every state into date-n groups
        frac = Q ./ max.(mtot, eps())                             # fraction of each state's mass in each date-n group
        for g in 1:ngroups, h in 1:ngroups
            mob[n, g, h] = sum(Ms[n][:, g] .* frac[:, h]) / mass[g]
        end
    end
    out["mobility"] = mob
    return out
end

"""
    quantile_groups(x, m, n) -> N × n matrix

Split the masses m of the states into `n` groups of equal population ordered by x. States with the
same value of x (e.g. the same wealth in different income states) form one block, split between groups
in proportion to their masses, so that the split does not depend on the order of the states.
"""
function quantile_groups(x::AbstractVector, m::AbstractVector, n::Int)
    o = sortperm(x); tot = sum(m); G = zeros(length(m), n)
    lo = 0.0; k0 = 1
    while k0 <= length(o)
        k1 = k0
        while k1 < length(o) && x[o[k1+1]] == x[o[k0]]; k1 += 1; end
        block = o[k0:k1]; bm = sum(m[block])
        hi = lo + bm / tot
        if bm > 0
            for g in 1:n
                a, b = (g - 1) / n, g / n
                ov = max(0.0, min(hi, b) - max(lo, a))
                ov > 0 && (G[block, g] .= m[block] .* (ov * tot / bm))
            end
        end
        lo = hi; k0 = k1 + 1
    end
    return G
end

"""
    widen_bracket(sim, wedge) -> Simulation

The bisection bracket for the stationary equilibrium with a policy. A policy can move the equilibrium
interest rate outside the bracket tuned for the economy without policy: less income risk raises it
toward ρ, and with a wealth tax τ (`wedge`) it can exceed ρ, since the wealthy earn r - τ. The bracket
[r_min, r_max] becomes [r_min, max(r_max, 0.99ρ) + wedge], which keeps the net return of the wealthy
below ρ. Other equilibrium algorithms are unchanged.
"""
function widen_bracket(sim::Simulation, wedge)
    sim.equilibrium isa BisectionR || return sim
    e = sim.equilibrium; B = return_bound(sim.model.household, sim.model.closure)   # ρ (+ γg with growth)
    Simulation(sim.name, sim.description, sim.model, sim.hjb, sim.kfe,
               BisectionR(e.rmin, max(e.rmax, 0.99B) + wedge, e.r0, e.tol, e.maxit))
end

function validate_transition!(problems, sim, alg::PolicyTransition)
    validate_horizon!(problems, alg)
    alg.update isa AutomaticUpdate || validate_update!(problems, alg.update)
    check!(problems, alg.duration > 0, "PolicyTransition.duration must be > 0 (Inf: permanent), got $(alg.duration)")
    check!(problems, isinf(alg.duration) || alg.duration < alg.T,
           "a temporary policy must end before the horizon (duration < T = $(alg.T)), otherwise households would expect it to stop at T; got duration = $(alg.duration)")
    check!(problems, alg.ngroups >= 2, "PolicyTransition.ngroups must be ≥ 2")
    check!(problems, alg.onetime isa NoPolicy || alg.onetime isa AbstractOneTimePolicy, "PolicyTransition.onetime must be a one-time policy")
    check!(problems, alg.budget_policy isa NoPolicy || alg.budget_policy isa AbstractBudgetPolicy, "PolicyTransition.budget_policy must be a budget policy")
    validate_policy!(problems, alg.onetime, sim); validate_policy!(problems, alg.budget_policy, sim)
    validate_regime!(problems, alg.regime, sim)
    c = sim.model.closure
    c isa BondEconomy && !(alg.update isa AutomaticUpdate || alg.update isa ExcessDemandUpdate) && push!(problems, "a BondEconomy transition iterates on r(t): use update = ExcessDemandUpdate")
    c isa ClosedEconomy && alg.update isa ExcessDemandUpdate && push!(problems, "a ClosedEconomy transition iterates on the capital path: use ConstantRelaxation or DecayingRelaxation")
end
