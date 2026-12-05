# Statistics of a redistribution experiment (policies/): the shape of the distributions of wealth,
# consumption and income along the path, utility and its present discounted value, the households at
# the borrowing limit, the government budget, groups of households followed from before the policy,
# and the speed of convergence. Everything is computed from the grid masses of the solved path.

const POLICY_VARIABLES = ("Wealth", "Consumption", "Income")

"""
    policy_statistics(tr) -> Dict{String,Vector{Float64}}

Per date t: for Wealth, Consumption and (disposable) Income every statistic of `distribution_shape`
(keys "<stat>_<Var>", e.g. "p90_Wealth", "top1_share_Consumption"); mean and quantiles of flow utility
(`mean_Utility`, `p10_Utility`, …) and the mean present discounted value of utility (`mean_Value`);
the share of households at the borrowing limit (`constrained`, and by income state `constrained_z<j>`
when there are at most 5 states); the transfer and the revenue; r and w.
"""
function policy_statistics(tr)
    P = tr.policy; P === nothing && error("policy_statistics needs the path of a PolicyTransition")
    S = P.initial.state; nt = length(tr.t)
    out = Dict{String,Vector{Float64}}("t" => copy(tr.t), "r" => copy(tr.r), "w" => copy(tr.w),
                                       "transfer" => copy(P.transfer), "revenue" => copy(P.revenue))
    function put!(k, n, v); haskey(out, k) || (out[k] = fill(NaN, nt)); out[k][n] = v; end
    for n in 1:nt
        m = transition_mass(S, tr, n)
        for v in POLICY_VARIABLES
            for (k, x) in distribution_shape(variable_values(S, tr, n, v), m); put!("$(k)_$v", n, x); end
        end
        ut = vec(P.u[n]); put!("mean_Utility", n, sum(ut .* m))
        for q in (0.1, 0.5, 0.9); put!("p$(round(Int, 100q))_Utility", n, quantile_interpolated(ut, m, q)); end
        put!("mean_Value", n, sum(vec(P.V[n]) .* m))
        cs = constrained_share(S, m); put!("constrained", n, cs.total)
        S.nz <= 5 && for j in 1:S.nz; put!("constrained_z$j", n, cs.by_state[j]); end
    end
    return out
end

"""The same statistics in a steady state (scalars); `transfer` and `revenue` from its budget."""
function policy_steady_state_statistics(ss)
    S = ss.state; m = steady_state_mass(ss); out = Dict{String,Float64}()
    for v in POLICY_VARIABLES, (k, x) in distribution_shape(variable_values(S, ss, v), m)
        out["$(k)_$v"] = x
    end
    for (k, x) in tail_statistics(variable_values(S, ss, "Wealth"), m)   # tail diagnostics (article, Section 7.2)
        out["$(k)_Wealth"] = x
    end
    out["mean_Value"] = sum(vec(ss.V) .* m)
    cs = constrained_share(S, m); out["constrained"] = cs.total
    S.nz <= 5 && for j in 1:S.nz; out["constrained_z$j"] = cs.by_state[j]; end
    out["transfer"] = transfer(ss.prices.budget); out["revenue"] = revenue(ss.prices.budget, S, ss.prices, m)
    out["r"] = ss.prices.r; out["w"] = ss.prices.w
    out["g"] = ss.prices.g; out["r_minus_g"] = ss.prices.r - ss.prices.g
    H = get(ss.extras, "household", nothing)       # Γ = ρ + γg - r: distance of r from the bound on a stationary distribution
    H isa Household && (out["gap"] = ss.prices.g == 0 ? H.ρ - ss.prices.r :
                        H.ρ + growth_curvature(H.utility) * ss.prices.g - ss.prices.r)
    return out
end

"""
    value_change(tr) -> NamedTuple (a, j, mass, V_before, V_after, gain)

For every state (a_i, z_j) before the policy: the value V before the policy (initial steady state),
the value at t = 0 after the policy at the household's post-policy wealth (interpolated linearly on the
grid), and the change `gain` (in utils). `mass` is the pre-policy mass of the state.
"""
function value_change(tr, onetime)
    P = tr.policy; S = P.initial.state
    f = wealth_map(onetime, S, P.m_pre)
    a = Float64[]; j = Int[]; mass = Float64[]; Vb = Float64[]; Va = Float64[]
    for jj in 1:S.nz, i in 1:S.na
        x = clamp(f(S.a[i], jj), S.a[1], S.a[end])
        h = clamp(searchsortedlast(S.a, x), 1, S.na - 1); θ = (x - S.a[h]) / (S.a[h+1] - S.a[h])
        push!(a, S.a[i]); push!(j, jj); push!(mass, P.m_pre[i+(jj-1)*S.na]); push!(Vb, P.initial.V[i, jj])
        push!(Va, (1 - θ) * P.V[1][h, jj] + θ * P.V[1][h+1, jj])
    end
    return (a=a, j=j, mass=mass, V_before=Vb, V_after=Va, gain=Va .- Vb)
end

"""Changes in value smaller than this fraction of the largest |V| are not counted as gains or losses
(the HJB is solved to a tolerance; households the policy does not touch show changes of order 1e-9)."""
const VALUE_CHANGE_TOLERANCE = 1e-8

"""
    policy_summary(tr, alg) -> Dict

Scalars that summarize the experiment: the change in the mean value (∫V dG, utils) at t = 0 and the
share of households (pre-policy masses) whose value rises; the same by pre-policy wealth group; the
half-life of the main statistics (gains and losses smaller than VALUE_CHANGE_TOLERANCE × max|V| are
treated as zero) toward the terminal steady state; and the statistics of the initial
and terminal steady states.
"""
function policy_summary(tr, alg)
    P = tr.policy; st = policy_statistics(tr)
    s0 = policy_steady_state_statistics(P.initial); sT = policy_steady_state_statistics(P.terminal)
    vc = value_change(tr, alg.onetime)
    out = Dict{String,Any}("description" => P.description, "terminal_converged" => P.terminal.converged,
                           "transition_converged" => tr.converged)
    tolV = VALUE_CHANGE_TOLERANCE * maximum(abs, vc.V_before)        # below this a change is solver noise
    out["welfare"] = Dict("mean_value_before" => sum(vc.V_before .* vc.mass), "mean_value_after_t0" => sum(vc.V_after .* vc.mass),
                          "change_in_mean_value" => sum(vc.gain .* vc.mass), "share_gaining" => sum(vc.mass[vc.gain .> tolV]),
                          "share_losing" => sum(vc.mass[vc.gain .< -tolV]), "value_change_tolerance" => tolV,
                          "group_value_before" => P.groups["value_before"], "group_value_after_t0" => P.groups["mean_value"][1, :])
    hl = Dict{String,Float64}()
    for k in ("mean_Wealth", "gini_Wealth", "top10_share_Wealth", "p50_Wealth", "gini_Consumption", "mean_Consumption",
              "constrained", "mean_Value")
        k == "mean_Wealth" && abs(s0[k]) < 1e-6 && continue            # aggregate wealth pinned at 0 (bonds): no dynamics to measure
        haskey(st, k) && haskey(sT, k) && isfinite(sT[k]) && (hl[k] = half_life(st["t"], st[k], sT[k]))
    end
    out["half_life_years"] = hl
    out["groups_wealth_before"] = P.groups["wealth_before"]
    out["initial_steady_state"] = s0; out["terminal_steady_state"] = sT
    return out
end
