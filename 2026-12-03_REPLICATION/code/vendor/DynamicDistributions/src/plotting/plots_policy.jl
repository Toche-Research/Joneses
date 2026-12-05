# Figures of a redistribution experiment (policies/), in addition to the dynamics figures. Every value
# is computed from the solved path by analysis/analyze_policy.jl: no placeholder data.

const POLICY_QUANTILES = (("p10", "P10", :blue), ("p25", "P25", :cyan), ("p50", "P50 (median)", :green),
                          ("p75", "P75", :orange), ("p90", "P90", :red), ("p99", "P99", :purple))
const GROUP_COLORS = (:blue, :cyan, :green, :orange, :red, :purple, :brown, :magenta, :gray, :black)

"""
    plot_policy(dir, tr, alg; production=false) -> files

Figures of a policy experiment: quantiles, top and bottom shares and quantile ratios of wealth,
consumption and disposable income; households at the borrowing limit; the government budget; groups
of households followed from before the policy (wealth, consumption, value); mobility between wealth
groups; mean utility and value; the change in value by state at t = 0; the upper tail of wealth; and
the wealth densities of the initial and terminal steady states.
"""
function plot_policy(dir, tr, alg; production=false)
    P = tr.policy; S = P.initial.state; t = tr.t; files = String[]
    st = policy_statistics(tr); s0 = policy_steady_state_statistics(P.initial); sT = policy_steady_state_statistics(P.terminal)
    save(p, name, desc) = push!(files, _save(p, dir, name, desc))
    name_of(v) = v == "Wealth" ? figure_names("Wealth", production)[2] : v == "Income" ? "Disposable Income" : v
    tok(v) = v == "Wealth" ? figure_names("Wealth", production)[1] : v
    refs!(p, k) = (hline!(p, [s0[k]], label="before the policy", linestyle=:dot, linewidth=1.5, color=:gray);
                   P.terminal === P.initial || hline!(p, [sT[k]], label="terminal steady state", linestyle=:dash, linewidth=1.5, color=:black, alpha=0.5))

    for v in POLICY_VARIABLES
        vn = name_of(v)
        # quantiles: each relative to its value before the policy, so that they share an axis
        p = _dyn_plot(title="Quantiles of $vn (relative to before the policy)", xlabel="Years", ylabel="Quantile / quantile before the policy", legend=:best)
        for (k, lab, col) in POLICY_QUANTILES
            q0 = s0["$(k)_$v"]
            abs(q0) > 1e-12 && _line!(p, t, st["$(k)_$v"] ./ q0; label=lab, color=col)
        end
        hline!(p, [1.0], label="before the policy", linestyle=:dot, color=:gray)
        save(p, "Redistribution-Quantiles-$(tok(v))", "Quantiles P10–P99 of $(lowercase(vn)) along the path, each divided by its value before the policy (interpolated quantiles); quantiles equal to zero before the policy are not shown")
        # shares
        if isfinite(st["top10_share_$v"][1])
            p = _dyn_plot(title="Shares of $vn", xlabel="Years", ylabel="Share of the total", legend=:best)
            for (k, lab, col) in (("top10_share", "top 10%", :red), ("top1_share", "top 1%", :purple), ("bottom50_share", "bottom 50%", :blue))
                _line!(p, t, st["$(k)_$v"]; label=lab, color=col)
                hline!(p, [s0["$(k)_$v"]], label="", linestyle=:dot, color=col, alpha=0.6)
            end
            save(p, "Redistribution-Shares-$(tok(v))", "Shares of total $(lowercase(vn)) held by the top 10%, top 1% and bottom 50%; dotted: before the policy")
            p = _dyn_plot(title="Quantile Ratios of $vn", xlabel="Years", ylabel="Ratio", legend=:best)
            any_ratio = false
            for (k, lab, col) in (("p90_p10", "P90/P10", :red), ("p90_p50", "P90/P50", :orange), ("p50_p10", "P50/P10", :blue))
                y = st["$(k)_$v"]
                all(isfinite, y) || continue
                any_ratio = true; _line!(p, t, y; label=lab, color=col)
            end
            any_ratio && save(p, "Redistribution-Ratios-$(tok(v))", "Quantile ratios of $(lowercase(vn)) (shown only where the quantiles are positive throughout)")
        end
    end

    # borrowing limit
    p = _dyn_plot(title="Households at the Borrowing Limit", xlabel="Years", ylabel="Share of households", legend=:best)
    _line!(p, t, st["constrained"]; label="all", color=:black); refs!(p, "constrained")
    if S.nz <= 5
        for j in 1:S.nz; _line!(p, t, st["constrained_z$j"]; label="income state $j (share of the state)", color=GROUP_COLORS[j]); end
    end
    save(p, "Redistribution-Constrained", "Share of households at the borrowing limit, in total and within each income state (at most 5 states); the share of high-income states is a discretization artifact that vanishes with the grid step")

    # government budget
    if maximum(abs, P.transfer) > 0
        p = _dyn_plot(title="Government Budget", xlabel="Years", ylabel="Per household", legend=:best)
        _line!(p, t, P.revenue; label="revenue", color=:red); _line!(p, t, P.transfer; label="lump-sum transfer", color=:blue, linestyle=:dash)
        save(p, "Redistribution-Budget", "Revenue of the policy and the lump-sum transfer that returns it, per household")
    end

    # groups
    G = P.groups; ng = G["ngroups"]
    for (key, ylab, desc) in (("mean_wealth", name_of("Wealth"), "mean wealth"), ("mean_consumption", "Consumption", "mean consumption"),
                              ("mean_value", "Value (present discounted utility)", "mean value V (present discounted utility from t on)"))
        p = _dyn_plot(title="$ylab by Wealth Group Before the Policy", xlabel="Years", ylabel=ylab, legend=:best)
        for g in 1:ng; _line!(p, t, G[key][:, g]; label="group $g of $ng", color=GROUP_COLORS[g]); end
        if key == "mean_wealth"
            for g in 1:ng; hline!(p, [G["wealth_before"][g]], label="", linestyle=:dot, color=GROUP_COLORS[g], alpha=0.6); end
        elseif key == "mean_value"
            for g in 1:ng; hline!(p, [G["value_before"][g]], label="", linestyle=:dot, color=GROUP_COLORS[g], alpha=0.6); end
        end
        save(p, "Redistribution-Groups-$(uppercasefirst(split(key, '_')[2]))", "$(uppercasefirst(desc)) of the households in each pre-policy wealth group (group 1 = poorest); dotted: before the policy")
    end
    n10 = time_index(tr, 10.0)
    p = heatmap(1:ng, 1:ng, G["mobility"][n10, :, :]; size=(800, 700), margin=10Plots.mm, c=:viridis, clims=(0, 1),
                xlabel="Wealth group at t = $(round(t[n10], digits=1))", ylabel="Wealth group before the policy",
                title="Mobility: share of each group in the groups at t = $(round(t[n10], digits=1))", yflip=true)
    save(p, "Redistribution-Mobility", "Share of each pre-policy wealth group (rows) in the wealth groups of the whole population at t ≈ 10 (columns)")

    # utility
    p = _dyn_plot(title="Utility", xlabel="Years", ylabel="Utils", legend=:best)
    _line!(p, t, st["mean_Utility"]; label="mean flow utility u(c)", color=:blue)
    save(p, "Redistribution-Utility", "Mean flow utility ∫u(c) dG along the path")
    p = _dyn_plot(title="Mean Value (Present Discounted Utility)", xlabel="Years", ylabel="∫ V dG", legend=:best)
    _line!(p, t, st["mean_Value"]; label="path", color=:blue); refs!(p, "mean_Value")
    save(p, "Redistribution-Value", "Mean value ∫V(a, z, t) dG(t): present discounted utility from t on, averaged over households")
    vc = value_change(tr, alg.onetime)
    p = _dyn_plot(title="Change in Value at t = 0 by State Before the Policy", xlabel=name_of("Wealth") * " before the policy", ylabel="V after - V before (utils)", legend=:best)
    amax_plot = quantile_interpolated(vec(repeat(S.a, 1, S.nz)), P.m_pre, 0.999)
    for j in _zlabels(S)
        sel = (vc.j .== j) .& (vc.a .<= amax_plot)
        _line!(p, vc.a[sel], vc.gain[sel]; label="z = $(round(S.z[j], sigdigits=3))", color=GROUP_COLORS[mod1(j, length(GROUP_COLORS))])
    end
    hline!(p, [0.0], label="", color=:gray, linestyle=:dot)
    save(p, "Redistribution-Value-Change", "Change in value V at t = 0 for each state before the policy (after: at the post-policy wealth), up to the 99.9th percentile of wealth")

    # upper tail of wealth (log-log survival function) at snapshot dates
    av = vec(repeat(S.a, 1, S.nz))
    p = _dyn_plot(title="Upper Tail of $(name_of("Wealth"))", xlabel="log wealth", ylabel="log P(wealth ≥ x)", legend=:best)
    for (k, s) in enumerate(snapshot_times(tr, (0, 5, 25, 50)))
        n = time_index(tr, s); m = transition_mass(S, tr, n)
        o = sortperm(av); xs = av[o]; surv = reverse(cumsum(reverse(m[o])))
        sel = (xs .> 0) .& (surv .> 1e-8)
        any(sel) && _line!(p, log.(xs[sel]), log.(surv[sel]); label=_tlabel(t[n]), color=GROUP_COLORS[k])
    end
    save(p, "Redistribution-Tail-$(tok("Wealth"))", "Log survival function log P(a ≥ x) against log x for positive wealth at selected dates: a Pareto tail is a straight line")

    # steady-state densities
    if P.terminal !== P.initial
        p = _dyn_plot(title="Stationary Distributions of $(name_of("Wealth"))", xlabel=name_of("Wealth"), ylabel="Density", legend=:best)
        for (lab, ssx, col) in (("before the policy", P.initial, :blue), ("with the policy", P.terminal, :red))
            ga = vec(sum(ssx.g .* S.ωz', dims=2))
            sel = S.a .<= amax_plot
            _line!(p, S.a[sel][2:end], ga[sel][2:end]; label=lab, color=col)
        end
        save(p, "Redistribution-SteadyState-$(tok("Wealth"))-Density", "Marginal density of wealth in the stationary equilibria without and with the policy (the mass at the borrowing limit is in Redistribution-Constrained)")
    end
    return files
end
