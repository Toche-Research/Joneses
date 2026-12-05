# Compare saved runs (backup directories written by run_simulation) side by side.
# Everything is read back from the runs' results.toml and data/*.csv files, so any set of runs —
# old or new, any model — can be compared without re-solving.

"""
    compare_runs(run_dirs; out) -> out

Writes to `out`:
- `steady_state_comparison.csv` and `.md`: every steady-state statistic of results.toml, one column per run;
- `Compare-*.pdf`: overlays of the dynamics of all runs that have a transition, normalized so that
  different models share an axis (aggregate wealth and consumption relative to their steady state,
  r(t) - r_ss in percentage points, Gini coefficients in levels);
- `README.md` listing the runs and figures.
"""
function compare_runs(run_dirs::AbstractVector{<:AbstractString}; out::AbstractString)
    mkpath(out)
    names = [basename(normpath(d)) for d in run_dirs]
    res = [TOML.parsefile(joinpath(d, "results.toml")) for d in run_dirs]
    keys_ = sort(unique(vcat([collect(keys(r["steady_state"])) for r in res]...)))
    val(r, k) = (v = get(r["steady_state"], k, missing); v isa Real ? Float64(v) : missing)
    df = DataFrame(statistic=keys_)
    for (n, r) in zip(names, res); df[!, n] = [val(r, k) for k in keys_]; end
    CSV.write(joinpath(out, "steady_state_comparison.csv"), df)
    open(joinpath(out, "steady_state_comparison.md"), "w") do io
        println(io, "| statistic | ", join(names, " | "), " |"); println(io, "|---|", repeat("---|", length(names)))
        for i in 1:nrow(df)
            cells = [ismissing(df[i, n]) ? "—" : @sprintf("%.6g", df[i, n]) for n in names]
            println(io, "| ", df[i, :statistic], " | ", join(cells, " | "), " |")
        end
    end
    figs = Pair{String,String}[]
    tr = Dict(n => CSV.read(joinpath(d, "data", "transition_statistics.csv"), DataFrame)
              for (n, d) in zip(names, run_dirs) if isfile(joinpath(d, "data", "transition_statistics.csv")))
    without = [n for n in names if !haskey(tr, n)]
    if !isempty(tr)
        ss(n, k) = val(res[findfirst(==(n), names)], k)
        series = (("Compare-Aggregate-Wealth", "Aggregate Wealth Relative to Steady State (capital where there is production)", "aggregate wealth / steady state", (d, n) -> d.mean_Wealth ./ ss(n, "aggregate_wealth")),
                  ("Compare-Consumption", "Aggregate Consumption Relative to Steady State", "C(t) / C_ss", (d, n) -> d.mean_Consumption ./ ss(n, "C")),
                  ("Compare-Interest-Rate", "Interest Rate Deviation from Steady State", "r(t) - r_ss (pp)", (d, n) -> 100 .* (d.r .- ss(n, "r"))),
                  ("Compare-Gini-Wealth", "Gini Coefficient of Individual Wealth", "Gini", (d, n) -> d.gini_Wealth),
                  ("Compare-Gini-Consumption", "Gini Coefficient of Consumption", "Gini", (d, n) -> d.gini_Consumption),
                  ("Compare-Gini-Income", "Gini Coefficient of Income", "Gini", (d, n) -> d.gini_Income),
                  ("Compare-Top10-Wealth", "Top 10% Share of Aggregate Wealth", "share", (d, n) -> d.top10_Wealth))
        short(n) = replace(n, r"_\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}(_\d+)?$" => "")
        # a ratio to a steady-state value that is zero (bonds in zero net supply) is not drawn
        ratio_ok(n, key) = abs(ss(n, key)) > 1e-6
        for (file, title, ylab, f) in series
            p = _dyn_plot(title=title, xlabel="Years", ylabel=ylab, legend=:outerright, size=(1300, 700))
            left_out = String[]
            for n in sort(collect(keys(tr)))
                d = tr[n]
                if (file == "Compare-Aggregate-Wealth" && !ratio_ok(n, "aggregate_wealth")) || (file == "Compare-Consumption" && !ratio_ok(n, "C"))
                    push!(left_out, short(n)); continue
                end
                y = f(d, n)
                all(isnan, y) && (push!(left_out, short(n)); continue)
                _line!(p, d.t, y; label=short(n))
            end
            save_figure(p, joinpath(out, file * ".pdf"))
            push!(figs, file => "$title, all runs with a transition" *
                  (isempty(left_out) ? "" : "; not drawn (statistic undefined, e.g. zero net supply): " * join(left_out, ", ")))
        end
    end
    open(joinpath(out, "README.md"), "w") do io
        println(io, "# Comparison of runs\n\nCreated $(now()).\n\n## Runs\n")
        for (n, d) in zip(names, run_dirs); println(io, "- `$n`: $d"); end
        isempty(without) || println(io, "\nWithout a transition (not in the dynamics figures): ", join(without, ", "))
        println(io, "\n## Files\n\n- `steady_state_comparison.csv` / `.md`: steady-state statistics, one column per run")
        for (f, d) in figs; println(io, "- `$f.pdf`: $d"); end
        println(io, "\nTransitions differ across models (initial-distribution experiments, shocks, changes of steady state); the legend names each run, and each run's configuration.txt states its experiment.")
    end
    return out
end
