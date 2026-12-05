# The dynamics figure set (30 figures, design of the original PlottingEngine: titles, labels,
# colours, sizes, file names). Every value is computed from the solved transition path by
# analysis/analyze_transition.jl: no sampled, invented or placeholder data.
#
# Names: "individual wealth" is a household's asset holdings a, "aggregate wealth" their total.
# Where there is an aggregate production function F(K, L) (closed economy), aggregate wealth is the
# capital stock K, so the wealth figures are named "Capital" (files *-Capital.pdf); otherwise they
# are named "Wealth" (files *-Wealth.pdf). All other file names are the same in every model.

const DENSITY_TIMES = (0, 1, 2, 5, 10, 25, 50)
const DENSITY_COLORS = (:blue, :red, :green, :orange, :purple, :brown, :cyan)
const LORENZ_TIMES = (0, 25, 50)
const LORENZ_COLORS = (:blue, :green, :red)
const HISTOGRAM_TIMES = (0, 5, 25, 50)
const HISTOGRAM_COLORS = (:blue, :red, :green, :orange)
const GINI_COLORS = Dict("Wealth" => :blue, "Consumption" => :green, "Labor" => :brown, "Income" => :cyan)

"""Names of variable `v` in figures: (file token, name of the individual variable, name of the aggregate)."""
function figure_names(v, production::Bool)
    v == "Wealth" && return production ? ("Capital", "Individual Capital Holdings", "Aggregate Capital") :
                                         ("Wealth", "Individual Wealth", "Aggregate Wealth")
    v == "Labor" && return ("Labor", "Labor Income", "Aggregate Labor Income")
    v == "Income" && return ("Income", "Income", "Aggregate Household Income")
    return (v, v, "Aggregate " * v)
end

_dyn_plot(; kw...) = plot(; size=(1000, 700), margin=10Plots.mm, framestyle=:box, gridalpha=0.3,
                          legend=:topright, kw...)
_line!(p, x, y; kw...) = plot!(p, x, y; linewidth=2.5, alpha=0.8, kw...)
_ss_line!(p, y, lab) = hline!(p, [y], label=lab, linestyle=:dash, linewidth=2, color=:black, alpha=0.5)
_tlabel(t) = "t=$(isinteger(t) ? Int(t) : round(t, digits=1))"

"""A series that is constant up to rounding gets a readable axis (±1% around its value) instead of an
axis that magnifies floating-point noise; the title says it is constant."""
function _flat_axis!(p, ys...)
    lo = minimum(minimum.(ys)); hi = maximum(maximum.(ys)); mid = (lo + hi) / 2
    if hi - lo <= 1e-9 * max(1.0, abs(mid))
        δ = 0.01 * max(abs(mid), 1e-3)
        plot!(p, ylims=(mid - δ, mid + δ))
        return true
    end
    return false
end

"""
    plot_transition(dir, ss, tr; label="transition", ρ=NaN, production=false) -> files

The 30 dynamics figures plus the convergence of the path iterations. `ss` is the terminal
steady state (reference lines), `label` names the experiment in legends, ρ is the discount rate
(intertemporal wedge r(t) - ρ), `production` says whether the economy has an aggregate production
function (`has_production(closure)`), which decides the Capital/Wealth naming.
"""
function plot_transition(dir, ss, tr; label="transition", ρ=NaN, production=false)
    S = ss.state; files = String[]
    file(v) = figure_names(v, production)[1]; ind(v) = figure_names(v, production)[2]
    W = figure_names("Wealth", production)
    st = transition_statistics(ss, tr); sst = steady_state_statistics(ss); t = tr.t
    save(p, name, desc) = push!(files, _save(p, dir, name, desc))

    # ---- aggregates and prices (7)
    for (name, title, ylab, y, yss, sslab) in (
            ("Dynamics-Aggregate-$(W[1])", "Dynamics of $(W[3])", W[3], st["mean_Wealth"], sst["mean_Wealth"], "steady state"),
            ("Dynamics-Aggregate-Consumption", "Dynamics of Aggregate Consumption", "Aggregate Consumption", st["mean_Consumption"], sst["mean_Consumption"], "steady state"),
            ("Dynamics-Interest-Rate", "Dynamics of the Interest Rate", "Interest Rate", tr.r, ss.prices.r, "steady state"),
            ("Dynamics-Wage-Rate", "Dynamics of the Wage Rate", "Wage Rate", tr.w, ss.prices.w, "steady state"),
            ("Dynamics-Aggregate-Labor", "Dynamics of Aggregate Labor Income", "Aggregate Labor Income", st["mean_Labor"], sst["mean_Labor"], "steady state"),
            ("Dynamics-Aggregate-Income", "Dynamics of Aggregate Income", "Aggregate Household Income", st["mean_Income"], sst["mean_Income"], "steady state"))
        p = _dyn_plot(title=title, xlabel="Years", ylabel=ylab)
        _line!(p, t, y; label=label, color=:blue); _ss_line!(p, yss, sslab)
        flat = _flat_axis!(p, y, [yss])
        save(p, name, "$title: path (blue) and terminal steady state (dashed)" * (flat ? "; constant along this path" : ""))
    end
    p = _dyn_plot(title="Dynamics of the Intertemporal Wedge", xlabel="Years", ylabel="Intertemporal Wedge")
    _line!(p, t, tr.r .- ρ; label="r(t) - ρ", color=:blue)
    _ss_line!(p, ss.prices.r - ρ, "r_T - ρ (steady state)")
    hline!(p, [0.0], label="r = ρ", linestyle=:dot, linewidth=2, color=:gray)
    save(p, "Dynamics-Intertemporal-Wedge", "Intertemporal wedge r(t) - ρ; dotted: r = ρ")

    # ---- Gini coefficients (4)
    undefined(v) = !shares_defined(variable_values(S, tr, 1, v), transition_mass(S, tr, 1))
    for v in TRANSITION_VARIABLES
        vn = ind(v)
        if undefined(v)
            @info "Skipped Dynamics-Gini-$(file(v)) and Dynamics-Lorenz-$(file(v)): the total of $(lowercase(vn)) is not positive (e.g. bonds in zero net supply), so shares of it are undefined"
            continue
        end
        p = _dyn_plot(title="Dynamics of Gini Coefficient for $vn", xlabel="Years", ylabel="Gini Coefficient")
        _line!(p, t, st["gini_$v"]; label=label, color=GINI_COLORS[v])
        hline!(p, [sst["gini_$v"]], label="steady state", linestyle=:dash, linewidth=2, color=:gray, alpha=0.8)
        hline!(p, [st["gini_$v"][1]], label="t = 0", linestyle=:dot, linewidth=2, color=:gray, alpha=0.8)
        flat = _flat_axis!(p, st["gini_$v"], [sst["gini_$v"]])
        save(p, "Dynamics-Gini-$(file(v))", "Gini coefficient of $(lowercase(vn)) along the path (exact, from the grid masses)" *
             (flat ? "; constant along this path (e.g. labor income w·z when the income distribution is stationary)" : ""))
    end

    # ---- quartiles (4)
    for v in TRANSITION_VARIABLES
        vn = ind(v)
        p = _dyn_plot(title="Dynamics of the Quantiles of $vn", xlabel="Years", ylabel=vn, legend=:bottomright)
        _line!(p, t, st["q25_$v"]; label="Q1 (25%)", color=:blue)
        _line!(p, t, st["q50_$v"]; label="Q2 (50%)", color=:green)
        _line!(p, t, st["q75_$v"]; label="Q3 (75%)", color=:red)
        _flat_axis!(p, st["q25_$v"], st["q75_$v"])
        save(p, "Dynamics-Quantiles-$(file(v))", "Quartiles of $(lowercase(vn)) along the path (mass-weighted quantiles on the grid)")
    end

    # ---- densities at snapshot times (4) and the peak of each density over time (1)
    dts = snapshot_times(tr, DENSITY_TIMES); didx = [time_index(tr, s) for s in dts]
    peaks = Dict{String,Vector{Float64}}()
    for v in TRANSITION_VARIABLES
        vn = ind(v)
        if v == "Labor"        # labor income w(t)·z takes only nz values: show the mass at each value
            p = _dyn_plot(title="Dynamics of the Density of $vn", xlabel=vn, ylabel="Population Share")
            for (k, n) in enumerate(didx)
                πz = vec(sum(reshape(transition_mass(S, tr, n), S.na, S.nz), dims=1))
                plot!(p, tr.w[n] .* S.z, πz; seriestype=:sticks, marker=:circle, markersize=4, linewidth=2,
                      label=_tlabel(tr.t[n]), color=DENSITY_COLORS[mod1(k, length(DENSITY_COLORS))], alpha=0.7)
            end
            save(p, "Dynamics-Density-$(file(v))", "Distribution of labor income w(t)·z at t ∈ $(Int.(round.(dts))): population share at each of the nz values (it is discrete)")
            continue
        end
        p = _dyn_plot(title="Dynamics of the Density of $vn", xlabel=vn, ylabel="Density")
        edges = common_edges(S, tr, v, didx; nbins=60)
        # A mass point at the borrowing limit (density ~ mass/da) would flatten everything else:
        # when it holds more than 1% of the population, the density is drawn from the second node and
        # the mass at the limit is given in the legend.
        atlimit(n) = sum(reshape(transition_mass(S, tr, n), S.na, S.nz)[1, :])
        split = v == "Wealth" && maximum(atlimit(n) for n in didx) > 0.01
        for (k, n) in enumerate(didx)
            x, d = variable_density(S, tr, n, v, edges)
            lab = _tlabel(tr.t[n])
            if split
                x, d = x[2:end], d[2:end]
                lab *= " ($(round(100 * atlimit(n), digits=1))% at a_min)"
            end
            _line!(p, x, d; label=lab, color=DENSITY_COLORS[mod1(k, length(DENSITY_COLORS))], alpha=0.7)
        end
        how = v == "Wealth" ? "marginal density g(a,t) of the solution" * (split ? "; the mass point at the borrowing limit is given in the legend, not drawn" : "") :
              "mass per unit of $(lowercase(vn)) in 60 equal bins"
        save(p, "Dynamics-Density-$(file(v))", "Density of $(lowercase(vn)) at t ∈ $(Int.(round.(dts))) ($how)")
        peaks[v] = [maximum(variable_density(S, tr, n, v, edges)[2][(split ? 2 : 1):end]) for n in eachindex(tr.t)]
    end
    p = _dyn_plot(title="Dynamics of Peak Density Values", xlabel="Years", ylabel="Peak Density (relative to t = 0)")
    for (v, col, mk) in (("Wealth", :blue, :circle), ("Consumption", :green, :square), ("Income", :red, :diamond))
        _line!(p, t, peaks[v] ./ peaks[v][1]; label=ind(v), color=col)
    end
    save(p, "Dynamics-Density-Peak", "Maximum of each density (same bins and nodes as the density figures), divided by its value at t = 0")

    # ---- Lorenz curves (4)
    lts = snapshot_times(tr, LORENZ_TIMES)
    for v in TRANSITION_VARIABLES
        vn = ind(v)
        undefined(v) && continue
        p = _dyn_plot(title="Dynamics of the Lorenz Curve of $vn", xlabel="Cumulative Share of Population",
                      ylabel="Cumulative Share of $vn", legend=:topleft)
        plot!(p, [0, 1], [0, 1], label="Perfect Equality", linestyle=:dash, color=:black, linewidth=2, alpha=0.5)
        for (k, s) in enumerate(lts)
            n = time_index(tr, s)
            pop, val = lorenz(variable_values(S, tr, n, v), transition_mass(S, tr, n))
            _line!(p, pop, val; label=_tlabel(tr.t[n]), color=LORENZ_COLORS[mod1(k, 3)])
        end
        save(p, "Dynamics-Lorenz-$(file(v))", "Lorenz curve of $(lowercase(vn)) at t ∈ $(Int.(round.(lts)))")
    end

    # ---- histograms 2×2 (4)
    hts = snapshot_times(tr, HISTOGRAM_TIMES); hidx = [time_index(tr, s) for s in hts]
    for v in TRANSITION_VARIABLES
        vn = ind(v)
        edges = common_edges(S, tr, v, hidx; nbins=15)
        ps = map(enumerate(hidx)) do (k, n)
            sh = mass_histogram(variable_values(S, tr, n, v), transition_mass(S, tr, n), edges)
            bar(edges[1:end-1] .+ diff(edges) ./ 2, sh, bar_width=diff(edges), title=_tlabel(tr.t[n]),
                xlabel=vn, ylabel="Population Share", label="", color=HISTOGRAM_COLORS[mod1(k, 4)],
                alpha=0.7, framestyle=:box, gridalpha=0.3)
        end
        p = plot(ps..., layout=(2, cld(length(ps), 2)), size=(1200, 900), margin=8Plots.mm,
                 plot_title="Dynamics of the Distribution of $vn")
        save(p, "Dynamics-Distribution-$(file(v))", "Population share of $(lowercase(vn)) in 15 equal bins at t ∈ $(Int.(round.(hts))) (exact masses; values beyond the 99.9th percentile are in the last bin)")
    end

    # ---- aggregate consumption and saving functions (2)
    for (name, title, ylab, y, yss, lab) in (
            ("Aggregate-Consumption-Function", "Aggregate Consumption Function", "Aggregate Consumption", st["mean_Consumption"], sst["mean_Consumption"], "Consumption Path"),
            ("Aggregate-Saving-Function", "Aggregate Saving Function", "Aggregate Net Saving (d$(W[3])/dt)", st["saving"], sst["saving"], "Saving Path"))
        p = _dyn_plot(title=title, xlabel=W[3], ylabel=ylab, legend=:bottomright)
        _line!(p, st["mean_Wealth"], y; label=lab, color=:blue, marker=:circle, markersize=2)
        scatter!(p, [sst["mean_Wealth"]], [yss], label="Terminal State", markersize=8, markerstrokewidth=2, color=:black)
        save(p, name, "$title: $ylab against $(lowercase(W[3])) along the path")
    end

    # ---- convergence of the path iterations
    if !isempty(tr.distance_history)
        p = plot(1:length(tr.distance_history), tr.distance_history, yscale=:log10, xlabel="iteration",
                 ylabel="max excess along the path", label="", marker=:circle, framestyle=:box)
        save(p, "Convergence-Transition", "Convergence of the transition-path iterations")
    end
    return files
end

"""Density of `var` at time index n: exact marginal g(a) for Wealth, mass per unit width on `edges` otherwise."""
function variable_density(S, tr, n, var, edges)
    if var == "Wealth"
        ga = vec(sum(tr.g[n] .* S.ωz', dims=2))
        keep = S.a .<= edges[end]
        return S.a[keep], ga[keep]
    end
    sh = mass_histogram(variable_values(S, tr, n, var), transition_mass(S, tr, n), edges)
    return edges[1:end-1] .+ diff(edges) ./ 2, sh ./ diff(edges)
end
