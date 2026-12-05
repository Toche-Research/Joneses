# Figures saved with every run (PDF). Each function returns the list of files written.
# Uses Plots.jl with the GR backend (headless: set GKSwstype=100).

const PLOT_DESCRIPTIONS = Dict{String,String}()

function _save(p, dir, name, desc)
    f = joinpath(dir, name * ".pdf")
    save_figure(p, f); PLOT_DESCRIPTIONS[name] = desc
    return f
end

_zlabels(S) = S.nz <= 6 ? (1:S.nz) : unique(round.(Int, range(1, S.nz, length=5)))

function plot_steady_state(dir, ss; production=false)
    S = ss.state; a = S.a; files = String[]
    tok, indname, aggname = figure_names("Wealth", production)
    xa = lowercase(indname) * " a"
    js = _zlabels(S)
    lab(j) = "z = $(round(S.z[j], sigdigits=3))"
    p = plot(xlabel=xa, ylabel="consumption c(a,z)", legend=:bottomright)
    for j in js; plot!(p, a, ss.c[:, j], label=lab(j)); end
    push!(files, _save(p, dir, "SteadyState-Policy-Consumption", "Consumption policy c(a,z) for selected z"))
    p = plot(xlabel=xa, ylabel="savings s(a,z)", legend=:topright)
    for j in js; plot!(p, a, ss.s[:, j], label=lab(j)); end
    hline!(p, [0.0], color=:black, ls=:dash, label="")
    push!(files, _save(p, dir, "SteadyState-Policy-Savings", "Savings policy s(a,z) = y - c for selected z"))
    p = plot(xlabel=xa, ylabel="value V(a,z)", legend=:bottomright)
    for j in js; plot!(p, a, ss.V[:, j], label=lab(j)); end
    push!(files, _save(p, dir, "SteadyState-Value-Function", "Value function V(a,z) for selected z"))
    ga = vec(sum(ss.g .* S.ωz', dims=2))                      # marginal density of individual wealth
    imax = something(findlast(cumsum(ga .* S.ωa) .< 0.999), S.na)
    p = plot(a[1:imax], ga[1:imax], xlabel=xa, ylabel="density g(a)", label="", lw=2)
    push!(files, _save(p, dir, "SteadyState-$tok-Density", "Marginal density of $(lowercase(indname)) (up to the 99.9th percentile)"))
    p = plot(xlabel=xa, ylabel="density g(a,z)", legend=:topright)
    for j in js; plot!(p, a[1:imax], ss.g[1:imax, j], label=lab(j)); end
    push!(files, _save(p, dir, "SteadyState-Joint-Density", "Joint density g(a,z) for selected z"))
    m = vec(state_mass(S, ss.g))
    p = plot([0, 1], [0, 1], color=:black, ls=:dash, label="equality", xlabel="population share", ylabel="share of total", legend=:topleft)
    for (name, x) in ((lowercase(indname), vec(repeat(a, 1, S.nz))), ("income", vec(income(S, ss.prices))), ("consumption", vec(ss.c)))
        shares_defined(x, m) || continue          # e.g. bonds in zero net supply: no Lorenz curve
        pop, val = lorenz(x, m)
        plot!(p, pop, val, label="$name (Gini $(round(gini(x, m), digits=3)))")
    end
    push!(files, _save(p, dir, "SteadyState-Lorenz-Curves", "Lorenz curves of $(lowercase(indname)), income and consumption (from the policy c(a,z))"))
    if length(ss.history) > 1
        it = [h.iter for h in ss.history]
        dem = production ? "capital demand" : "asset demand (bond supply)"
        p = plot(it, [h.K_supply for h in ss.history], label="aggregate wealth (asset supply)", xlabel="iteration",
                 ylabel=production ? "aggregate capital" : "aggregate wealth", marker=:circle)
        plot!(p, it, [h.K_demand for h in ss.history], label=dem, marker=:square)
        push!(files, _save(p, dir, "Convergence-Equilibrium", "Aggregate wealth (asset supply) and $dem over equilibrium iterations"))
    end
    return files
end
