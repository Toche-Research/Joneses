# Data files of a redistribution experiment (written by run_simulation when the transition is a
# PolicyTransition), in data/ next to the generic transition files.

"""
    write_policy_data(ddir, tr, alg) -> files

- `policy_statistics.csv`: per t, every statistic of `policy_statistics` (quantiles p1–p99, ratios,
  shares, Gini, Pareto exponent of wealth, consumption and disposable income; utility and value;
  households at the borrowing limit; transfer and revenue; r, w);
- `policy_groups.csv`: per t and pre-policy wealth group: mean wealth, consumption and value;
- `policy_mobility.csv`: at t ≈ 1, 5, 10, 25, 50, T: share of each pre-policy group in each date-t group;
- `policy_value_change.csv`: per state before the policy: value before, value at t = 0 after, change;
- `policy_summary.toml`: welfare (mean value before/after, share gaining, by group), half-lives, and the
  statistics of the initial and terminal steady states.
"""
function write_policy_data(ddir, tr, alg)
    files = String[]
    st = policy_statistics(tr)
    cols = vcat(["t"], sort(filter(!=("t"), collect(keys(st)))))
    CSV.write(joinpath(ddir, "policy_statistics.csv"), DataFrame([c => st[c] for c in cols])); push!(files, "policy_statistics.csv")
    G = tr.policy.groups; ng = G["ngroups"]; nt = length(tr.t)
    CSV.write(joinpath(ddir, "policy_groups.csv"),
              DataFrame(t=repeat(tr.t, ng), group=repeat(1:ng, inner=nt), mass=repeat(G["mass"], inner=nt),
                        mean_wealth=vec(G["mean_wealth"]), mean_consumption=vec(G["mean_consumption"]), mean_value=vec(G["mean_value"])))
    push!(files, "policy_groups.csv")
    snaps = unique([time_index(tr, s) for s in snapshot_times(tr, (1, 5, 10, 25, 50, tr.t[end]))])
    CSV.write(joinpath(ddir, "policy_mobility.csv"),
              DataFrame(vcat([(t=tr.t[n], group_before=g, group_at_t=h, share=G["mobility"][n, g, h]) for n in snaps for g in 1:ng for h in 1:ng]...)))
    push!(files, "policy_mobility.csv")
    vc = value_change(tr, alg.onetime)
    CSV.write(joinpath(ddir, "policy_value_change.csv"), DataFrame(a=vc.a, j=vc.j, mass_before=vc.mass, V_before=vc.V_before, V_after_t0=vc.V_after, change=vc.gain))
    push!(files, "policy_value_change.csv")
    sm = policy_summary(tr, alg)
    clean(x) = x isa AbstractDict ? Dict(String(k) => clean(v) for (k, v) in x) : x isa AbstractVector ? clean.(x) :
               x isa Real ? (isfinite(x) ? x : string(x)) : x
    open(io -> TOML.print(io, clean(sm); sorted=true), joinpath(ddir, "policy_summary.toml"), "w"); push!(files, "policy_summary.toml")
    open(joinpath(ddir, "README_policy.md"), "w") do io
        println(io, "# Policy experiment: $(tr.policy.description)\n")
        println(io, "| File | Content |\n|---|---|")
        println(io, "| policy_statistics.csv | per t: quantiles p1–p99 (interpolated), ratios p90/p10, p90/p50, p50/p10, mean/median, Gini, top 10/1/0.1% and bottom 50% shares, Pareto exponent of the top 10% (and its r²) of Wealth, Consumption and Income (disposable); mean and p10/p50/p90 of flow utility; mean value (present discounted utility); share at the borrowing limit (total, by income state); transfer, revenue, r, w |")
        println(io, "| policy_groups.csv | per t and pre-policy wealth group (1 = poorest): mass, mean wealth, consumption, value |")
        println(io, "| policy_mobility.csv | share of each pre-policy wealth group in each wealth group of the population at selected t |")
        println(io, "| policy_value_change.csv | per state before the policy: wealth a, income state j, mass, V before, V at t = 0 after (at the post-policy wealth), change (utils) |")
        println(io, "| policy_summary.toml | welfare (mean value before and after, share of households whose value rises, by group), half-lives (years) toward the terminal steady state, statistics of the initial and terminal steady states |")
    end
    push!(files, "README_policy.md")
    return files
end
