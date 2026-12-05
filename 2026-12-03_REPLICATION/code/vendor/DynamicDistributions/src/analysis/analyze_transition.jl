# Statistics along a transition path, computed exactly from the solved distribution.
#
# Four cross-sectional variables, the same for every economy so that models can be compared:
#   Wealth      = individual wealth a (asset holdings: capital where there is a production
#                 function, bonds in a bond economy, foreign assets in an open economy)
#   Consumption = the consumption policy c(a, z, t)
#   Labor       = pre-tax labor income w(t)·z
#   Income      = disposable household income: w(t)·z + r(t)·a, net of taxes and transfers when a
#                 redistribution policy is in force (policies/)
# Every statistic uses the probability mass m(t) = g(t)·ωa·ωz of each grid state; nothing is
# sampled or approximated beyond the grid itself.

const TRANSITION_VARIABLES = ("Wealth", "Consumption", "Labor", "Income")

"""Values of `var` at every state at time index n (vector of length na·nz)."""
function variable_values(S::StateSpace, tr, n::Int, var::AbstractString)
    var == "Wealth"     && return vec(repeat(S.a, 1, S.nz))
    var == "Consumption" && return vec(tr.c[n])
    var == "Labor"       && return vec(repeat(tr.w[n] .* S.z', S.na, 1))
    var == "Income"      && return tr.policy === nothing ? vec(tr.w[n] .* S.z' .+ tr.r[n] .* S.a) : vec(tr.policy.y[n])
    error("unknown variable $var (one of $(TRANSITION_VARIABLES))")
end
"""The same variables in a steady state."""
function variable_values(S::StateSpace, ss::SteadyState, var::AbstractString)
    var == "Wealth"     && return vec(repeat(S.a, 1, S.nz))
    var == "Consumption" && return vec(ss.c)
    var == "Labor"       && return vec(repeat(ss.prices.w .* S.z', S.na, 1))
    var == "Income"      && return vec(income(S, ss.prices))
    error("unknown variable $var")
end

transition_mass(S::StateSpace, tr, n::Int) = vec(tr.g[n]) .* state_weights(S)

"""
    transition_statistics(ss, tr) -> Dict{String,Vector{Float64}}

Per-period aggregates and inequality measures along the path:
mean_<var>, gini_<var>, q25_<var>, q50_<var>, q75_<var>, top10_<var> for each variable,
plus `saving` = ∫ (w z + r a - c) dm (household net saving = d(aggregate wealth)/dt) and `mass` (should stay 1).
mean_Wealth is aggregate wealth.
"""
function transition_statistics(ss::SteadyState, tr)
    S = ss.state; nt = length(tr.t)
    out = Dict{String,Vector{Float64}}("t" => copy(tr.t), "r" => copy(tr.r), "w" => copy(tr.w))
    for v in TRANSITION_VARIABLES, s in ("mean", "gini", "q25", "q50", "q75", "top10")
        out["$(s)_$v"] = zeros(nt)
    end
    out["saving"] = zeros(nt); out["mass"] = zeros(nt)
    for n in 1:nt
        m = transition_mass(S, tr, n); out["mass"][n] = sum(m)
        for v in TRANSITION_VARIABLES
            x = variable_values(S, tr, n, v)
            out["mean_$v"][n] = sum(x .* m) / sum(m)
            out["gini_$v"][n] = gini(x, m)
            out["q25_$v"][n] = weighted_quantile(x, m, 0.25)
            out["q50_$v"][n] = weighted_quantile(x, m, 0.50)
            out["q75_$v"][n] = weighted_quantile(x, m, 0.75)
            out["top10_$v"][n] = top_share(x, m, 0.10)
        end
        out["saving"][n] = out["mean_Income"][n] - out["mean_Consumption"][n]
    end
    return out
end

"""The same statistics in the steady state (scalars), used for the reference lines."""
function steady_state_statistics(ss::SteadyState)
    S = ss.state; m = vec(state_mass(S, ss.g)); out = Dict{String,Float64}()
    for v in TRANSITION_VARIABLES
        x = variable_values(S, ss, v)
        out["mean_$v"] = sum(x .* m) / sum(m); out["gini_$v"] = gini(x, m)
        out["q25_$v"] = weighted_quantile(x, m, 0.25); out["q50_$v"] = weighted_quantile(x, m, 0.50)
        out["q75_$v"] = weighted_quantile(x, m, 0.75); out["top10_$v"] = top_share(x, m, 0.10)
    end
    out["saving"] = out["mean_Income"] - out["mean_Consumption"]
    return out
end

"""Index of the period closest to time t (clamped to the path)."""
time_index(tr, t) = clamp(searchsortedfirst(tr.t, t - 1e-9), 1, length(tr.t))

"""Snapshot times: the requested ones that lie on the path; if fewer than 2 remain, the first and last t."""
function snapshot_times(tr, wanted)
    ts = filter(t -> t <= tr.t[end] + 1e-9, collect(Float64, wanted))
    length(ts) < 2 && (ts = [tr.t[1], tr.t[end]])
    return ts
end

"""
    mass_histogram(x, m, edges) -> shares

Exact population share in each bin [edges[k], edges[k+1]) (the last bin is closed).
"""
function mass_histogram(x::AbstractVector, m::AbstractVector, edges::AbstractVector)
    h = zeros(length(edges) - 1); tot = sum(m)
    for i in eachindex(x)
        k = clamp(searchsortedlast(edges, x[i]), 1, length(h))
        h[k] += m[i]
    end
    return h ./ tot
end

"""Common bin edges for variable `var` over the snapshot times (covering 99.9% of the mass at each)."""
function common_edges(S, tr, var, idx; nbins=15)
    lo = Inf; hi = -Inf
    for n in idx
        x = variable_values(S, tr, n, var); m = transition_mass(S, tr, n)
        lo = min(lo, weighted_quantile(x, m, 0.0)); hi = max(hi, weighted_quantile(x, m, 0.999))
    end
    hi > lo || (hi = lo + 1.0)
    collect(range(lo, hi, length=nbins + 1))
end
