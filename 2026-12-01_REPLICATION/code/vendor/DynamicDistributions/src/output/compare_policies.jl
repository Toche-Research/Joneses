# Compare saved policy experiments (runs of a PolicyTransition) on common, normalized axes.
# Everything is read back from the runs' data/policy_statistics.csv, data/policy_summary.toml and
# data/policy_groups.csv, so any set of runs (different models, preferences, policies) can be compared
# without re-solving.
#
# Normalization: each run relative to its own stationary equilibrium before the policy (t = 0⁻):
#   aggregates (mean wealth, consumption, income), w           → % deviation   100·(x/x₀ - 1)
#   interest rate r, shares at the borrowing limit            → change in percentage points
#   Gini coefficients, top/bottom shares, quantile ratios     → change in level x - x₀
#   quantiles p10 … p99                                       → ratio x/x₀
# A statistic whose reference value is zero or undefined in a run (e.g. aggregate bonds) is left out
# of that run's curve, and the README says so.

"""Normalization of each compared statistic: (title, axis label, kind)."""
const COMPARE_POLICY_STATISTICS = [
    ("mean_Wealth", "Aggregate wealth", "% deviation from before the policy", :percent),
    ("mean_Consumption", "Aggregate consumption", "% deviation from before the policy", :percent),
    ("mean_Income", "Aggregate disposable income", "% deviation from before the policy", :percent),
    ("r", "Interest rate", "change (percentage points)", :pp),
    ("w", "Wage", "% deviation from before the policy", :percent),
    ("gini_Wealth", "Gini coefficient of wealth", "change", :level),
    ("gini_Consumption", "Gini coefficient of consumption", "change", :level),
    ("gini_Income", "Gini coefficient of disposable income", "change", :level),
    ("top10_share_Wealth", "Share of the top 10% in wealth", "change", :level),
    ("top1_share_Wealth", "Share of the top 1% in wealth", "change", :level),
    ("bottom50_share_Wealth", "Share of the bottom 50% in wealth", "change", :level),
    ("top10_share_Consumption", "Share of the top 10% in consumption", "change", :level),
    ("p90_p10_Consumption", "P90/P10 of consumption", "change", :level),
    ("p10_Wealth", "P10 of wealth", "ratio to before the policy", :ratio),
    ("p50_Wealth", "Median wealth", "ratio to before the policy", :ratio),
    ("p90_Wealth", "P90 of wealth", "ratio to before the policy", :ratio),
    ("p10_Consumption", "P10 of consumption", "ratio to before the policy", :ratio),
    ("p50_Consumption", "Median consumption", "ratio to before the policy", :ratio),
    ("p90_Consumption", "P90 of consumption", "ratio to before the policy", :ratio),
    ("constrained", "Households at the borrowing limit", "change (percentage points)", :pp),
]

"""
    normalize_statistic(x, x0, kind) -> Vector or nothing

The normalized path, or `nothing` if the reference value makes it undefined.
"""
function normalize_statistic(x::AbstractVector, x0::Real, kind::Symbol)
    isfinite(x0) || return nothing
    kind == :percent && return abs(x0) > 1e-8 ? 100 .* (x ./ x0 .- 1) : nothing
    kind == :pp && return 100 .* (x .- x0)
    kind == :level && return x .- x0
    kind == :ratio && return x0 > 1e-12 ? x ./ x0 : nothing
    error("unknown normalization $kind")
end

_num(x) = x isa Real ? Float64(x) : NaN

"""
    compare_policy_runs(run_dirs; labels, out, tmax=Inf) -> out

Overlay the policy experiments saved in `run_dirs`, one curve per run with legend `labels` (default:
the run directory names), every statistic normalized relative to its own run's stationary equilibrium
before the policy (see the header of this file). Writes to `out`:
- `Compare-Policy-<statistic>.pdf` for every statistic of `COMPARE_POLICY_STATISTICS` defined in at least one run;
- `Compare-Policy-Groups-Wealth.pdf`: mean wealth of the poorest and richest pre-policy groups (% deviation);
- `comparison_data.csv`: long format (label, run, t, statistic, value, reference, normalized, normalization);
- `README.md`: the runs, their labels and descriptions, the figures, and what was left out and why.
`tmax` limits the horizon of the figures (not of the data).
"""
function compare_policy_runs(run_dirs::AbstractVector{<:AbstractString}; labels=nothing, out::AbstractString, tmax=Inf)
    mkpath(out)
    labels = labels === nothing ? [basename(normpath(d)) for d in run_dirs] : collect(String.(labels))
    length(labels) == length(run_dirs) || error("give one label per run")
    st = [CSV.read(joinpath(d, "data", "policy_statistics.csv"), DataFrame) for d in run_dirs]
    sm = [TOML.parsefile(joinpath(d, "data", "policy_summary.toml")) for d in run_dirs]
    grp = [CSV.read(joinpath(d, "data", "policy_groups.csv"), DataFrame) for d in run_dirs]
    colors = (:blue, :red, :green, :orange, :purple, :brown, :cyan, :black)
    styles = (:solid, :dash, :dot, :dashdot)
    rows = DataFrame(label=String[], run=String[], t=Float64[], statistic=String[], value=Float64[],
                     reference=Float64[], normalized=Float64[], normalization=String[])
    files = String[]; skipped = String[]
    for (key, title, ylab, kind) in COMPARE_POLICY_STATISTICS
        p = _dyn_plot(title=title, xlabel="Years", ylabel=ylab, legend=:best)
        any_curve = false
        for (k, d) in enumerate(run_dirs)
            hasproperty(st[k], Symbol(key)) || (push!(skipped, "$key: not in $(labels[k])"); continue)
            x = Float64.(coalesce.(st[k][!, key], NaN)); t = st[k].t
            x0 = _num(get(sm[k]["initial_steady_state"], key, NaN))
            y = normalize_statistic(x, x0, kind)
            if y === nothing || !any(isfinite, y)
                push!(skipped, "$key: undefined for $(labels[k]) (reference value $x0)"); continue
            end
            append!(rows, DataFrame(label=labels[k], run=basename(normpath(d)), t=t, statistic=key, value=x,
                                    reference=x0, normalized=y, normalization=String(kind)))
            sel = t .<= tmax
            plot!(p, t[sel], y[sel]; label=labels[k], linewidth=2.5, color=colors[mod1(k, length(colors))],
                  linestyle=styles[mod1(k, length(styles))])
            any_curve = true
        end
        any_curve || continue
        hline!(p, [kind == :ratio ? 1.0 : 0.0], label="", color=:gray, linestyle=:dot)
        f = joinpath(out, "Compare-Policy-$(key).pdf"); save_figure(p, f); push!(files, basename(f))
    end
    # groups: poorest and richest pre-policy groups, % deviation of their mean wealth from before the policy
    p = _dyn_plot(title="Mean Wealth of the Poorest and Richest Groups Before the Policy", xlabel="Years",
                  ylabel="% deviation from the group's wealth before the policy", legend=:best)
    any_curve = false
    for (k, d) in enumerate(run_dirs)
        G = grp[k]; ng = maximum(G.group)
        wb = get(sm[k], "groups_wealth_before", nothing)
        wb === nothing && push!(skipped, "groups of $(labels[k]): wealth before the policy not saved in this run (older format); deviations are from t = 0")
        for (g, lab) in ((1, "poorest"), (ng, "richest"))
            sub = G[G.group .== g, :]
            x0 = wb === nothing ? sub.mean_wealth[1] : _num(wb[g])
            abs(x0) > 1e-8 || continue
            sel = sub.t .<= tmax
            plot!(p, sub.t[sel], 100 .* (sub.mean_wealth[sel] ./ x0 .- 1); label="$(labels[k]): $lab",
                  linewidth=2.5, color=colors[mod1(k, length(colors))], linestyle=g == 1 ? :solid : :dash)
            any_curve = true
        end
    end
    if any_curve
        f = joinpath(out, "Compare-Policy-Groups-Wealth.pdf"); save_figure(p, f); push!(files, basename(f))
    end
    CSV.write(joinpath(out, "comparison_data.csv"), rows)
    open(joinpath(out, "README.md"), "w") do io
        println(io, "# Comparison of policy experiments\n")
        println(io, "| Label | Run | Experiment |\n|---|---|---|")
        for (k, d) in enumerate(run_dirs)
            println(io, "| $(labels[k]) | `$(d)` | $(get(sm[k], "description", "")) |")
        end
        println(io, "\nEvery statistic is normalized relative to its own run's stationary equilibrium before the policy:")
        println(io, "aggregates and the wage in % deviation; the interest rate and the share at the borrowing limit in")
        println(io, "percentage points; Gini coefficients, shares and quantile ratios as changes in level; quantiles as ratios.")
        println(io, "`comparison_data.csv` holds every plotted value (raw and normalized).\n")
        println(io, "Figures: " * join(["`$f`" for f in files], ", "))
        isempty(skipped) || (println(io, "\nLeft out:"); foreach(s -> println(io, "- ", s), unique(skipped)))
    end
    return out
end
