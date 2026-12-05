# Aggregates and inequality summaries of a steady state.

"""
    summary_statistics(ss::SteadyState) -> OrderedDict-like Vector of Pair

Aggregates and inequality measures for individual wealth a, income y = w z + r a, and consumption c(a,z).
`topX_share` is the share of the total held by the top X% (top01 = top 0.1%); `pX` is the X-th percentile, a level
of the variable, not a share. The full set of measures is `inequality_measures` (analyze_inequality.jl).
"""
function summary_statistics(ss)
    S = ss.state
    m = vec(state_mass(S, ss.g))
    a = vec(repeat(S.a, 1, S.nz))
    y = vec(income(S, ss.prices))
    c = vec(ss.c)
    stats = Pair{String,Float64}[]
    push!(stats, "r" => ss.prices.r, "w" => ss.prices.w, "aggregate_wealth" => ss.K, "capital_demand" => ss.K_demand,
          "L" => ss.L, "C" => sum(c .* m), "total_mass" => sum(m),
          "mass_at_borrowing_limit" => sum(state_mass(S, ss.g)[1, :]),
          "max_abs_generator_rowsum" => maximum(abs, sum(ss.A, dims=2)))
    for (name, x) in (("wealth", a), ("income", y), ("consumption", c))
        push!(stats, "gini_$name" => gini(x, m),
              "top10_share_$name" => top_share(x, m, 0.10),
              "top1_share_$name" => top_share(x, m, 0.01),
              "top01_share_$name" => top_share(x, m, 0.001),
              "p10_$name" => weighted_quantile(x, m, 0.10),
              "p50_$name" => weighted_quantile(x, m, 0.50),
              "p90_$name" => weighted_quantile(x, m, 0.90))
    end
    return stats
end
