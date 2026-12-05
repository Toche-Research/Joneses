# run_simulation: solve a Simulation and write a complete, reproducible backup.
#
# <root>/<NAME>/<NAME>_<LABEL>_yyyy-mm-dd-HH-MM-SS/
#   LABEL names the configuration (DEFAULT, POLICY_LEVY_ALL, W0.05_REGIME_SLOWDOWN_FIXED, ...): two directories that
#   differ only by the time stamp are the same configuration run at different dates; distinct configurations must
#   have distinct labels (see simulations/README.md).
#   README.md, configuration.txt, configuration.toml, results.toml, simulation.log,
#   data/ (CSV + README.md), plots/ (PDF + README.md),
#   reproducibility/ (src/, test/, scripts, Project.toml, Manifest.toml, versioninfo.txt, reproduce.jl)

function output_directory(name; root, tmp, label="")
    base = tmp ? joinpath(root, "tmp") : root
    up = uppercase(name)
    lab = isempty(label) ? "" : uppercase(label) * "_"
    dir = joinpath(base, up, "$(up)_$(lab)$(timestamp())")
    n = 1; d = dir
    while isdir(d); d = dir * "_$n"; n += 1; end
    mkpath(d)
    return d
end

function write_csv_data(dir, ss; transition=nothing, closure=nothing)
    S = ss.state; ddir = joinpath(dir, "data"); mkpath(ddir)
    CSV.write(joinpath(ddir, "asset_grid.csv"), DataFrame(i=1:S.na, a=S.a, da_forward=S.daf, da_backward=S.dab, weight=S.ωa))
    πz = stationary_distribution(DiscretizedProcess(S.z, S.Λ, S.ωz))
    dfz = DataFrame(j=1:S.nz, z=S.z, weight=S.ωz, stationary_mass=πz .* S.ωz)
    Λ = Matrix(S.Λ)
    for k in 1:S.nz; dfz[!, "rate_to_$k"] = Λ[:, k]; end
    CSV.write(joinpath(ddir, "income_process.csv"), dfz)
    I = repeat(1:S.na, S.nz); J = repeat(1:S.nz, inner=S.na)
    mass = vec(state_mass(S, ss.g))
    CSV.write(joinpath(ddir, "steady_state.csv"), DataFrame(i=I, j=J, a=S.a[I], z=S.z[J], V=vec(ss.V), c=vec(ss.c),
              s=vec(ss.s), income=vec(income(S, ss.prices)), g=vec(ss.g), mass=mass))
    ga = vec(sum(ss.g .* S.ωz', dims=2))
    CSV.write(joinpath(ddir, "wealth_distribution.csv"), DataFrame(a=S.a, density=ga, cdf=cumsum(ga .* S.ωa)))
    CSV.write(joinpath(ddir, "equilibrium_iterations.csv"), DataFrame(ss.history))
    files = ["asset_grid.csv", "income_process.csv", "steady_state.csv", "wealth_distribution.csv", "equilibrium_iterations.csv"]
    if transition !== nothing
        tr = transition
        CSV.write(joinpath(ddir, "transition.csv"), DataFrame(t=tr.t, tfp=tr.tfp, r=tr.r, w=tr.w,
                  capital=(has_production(closure) ? tr.K : fill(NaN, length(tr.t))), aggregate_wealth=tr.K_supply,
                  C=tr.C, Y=tr.Y, gini_wealth=tr.gini_wealth, gini_consumption=tr.gini_consumption, gini_income=tr.gini_income))
        st = transition_statistics(ss, tr)
        cols = ["t"; "r"; "w"; sort([k for k in keys(st) if !(k in ("t", "r", "w"))])]
        CSV.write(joinpath(ddir, "transition_statistics.csv"), DataFrame([c => st[c] for c in cols]))
        I = repeat(1:S.na, S.nz); J = repeat(1:S.nz, inner=S.na)
        snaps = unique([time_index(tr, s) for s in (0, 1, 2, 5, 10, 25, 50, tr.t[end])])
        CSV.write(joinpath(ddir, "transition_distribution_snapshots.csv"),
                  vcat([DataFrame(t=tr.t[n], i=I, j=J, a=S.a[I], z=S.z[J], c=vec(tr.c[n]), g=vec(tr.g[n]),
                                  mass=transition_mass(S, tr, n)) for n in snaps]...))
        push!(files, "transition_statistics.csv", "transition_distribution_snapshots.csv")
        CSV.write(joinpath(ddir, "transition_iterations.csv"), DataFrame(iteration=1:length(tr.distance_history), max_abs_excess=tr.distance_history))
        push!(files, "transition.csv", "transition_iterations.csv")
    end
    open(joinpath(ddir, "README.md"), "w") do io
        println(io, """
        # Data files

        Index convention: asset point i = 1…na, productivity point j = 1…nz.
        Densities g satisfy Σ g·weight_a·weight_z = 1; `mass` = g·weight_a·weight_z (sums to 1).

        | File | Columns |
        |---|---|
        | asset_grid.csv | i, a (asset level), da_forward, da_backward (grid steps), weight (quadrature weight ωa) |
        | income_process.csv | j, z (productivity), weight (ωz: dz for diffusions, 1 for Markov chains), stationary_mass, rate_to_k = Λ[j,k] |
        | steady_state.csv | i, j, a, z, V (value), c (consumption policy), s (savings = income - c), income (disposable: w z + r a, net of taxes and transfers under a policy), g (density), mass |
        | wealth_distribution.csv | a, density (marginal density of individual wealth), cdf |
        | equilibrium_iterations.csv | one row per equilibrium iteration: prices, K_supply (aggregate wealth), K_demand (capital demand, or bond supply in a bond economy), excess, HJB iterations |
        | transition.csv | (if computed) t, tfp, r, w, capital (the capital path that sets prices; NaN without a production function), aggregate_wealth (from the distribution), C, Y, Gini of individual wealth/consumption/income |
        | transition_iterations.csv | (if computed) max excess along the path (|aggregate wealth - capital| or |d(aggregate bonds)|) per path iteration |
        | transition_statistics.csv | (if computed) per t: mean, gini, q25, q50, q75, top10 of Wealth (individual wealth a; mean_Wealth = aggregate wealth), Consumption c, Labor (w z), Income (w z + r a); saving = mean income - mean consumption; mass |
        | transition_distribution_snapshots.csv | (if computed) the whole distribution at t ≈ 0, 1, 2, 5, 10, 25, 50, T: t, i, j, a, z, c, g, mass |
        """)
    end
    return files
end

function snapshot_source(dir, sim, command; transition=nothing)
    rdir = joinpath(dir, "reproducibility"); mkpath(rdir)
    for item in ("src", "test", "scripts")
        src = joinpath(PKG_ROOT, item)
        isdir(src) && cp(src, joinpath(rdir, item))
    end
    for f in ("Project.toml", "Manifest.toml", "run_simulation.jl")
        src = joinpath(PKG_ROOT, f); isfile(src) && cp(src, joinpath(rdir, f))
    end
    open(io -> versioninfo(io; verbose=false), joinpath(rdir, "versioninfo.txt"), "w")
    write(joinpath(rdir, "command.txt"), command * "\n")
    write(joinpath(rdir, "reproduce.jl"), """
    # Re-run this simulation with the saved source code and package versions, then compare.
    #   cd reproducibility && julia --project=. reproduce.jl
    using DynamicDistributions, TOML
    here = @__DIR__
    cfg = TOML.parsefile(joinpath(here, "..", "configuration.toml"))
    sim = from_dict(cfg["simulation"])
    tr  = haskey(cfg, "transition") ? from_dict(cfg["transition"]) : nothing
    out = run_simulation(sim; transition=tr, root=joinpath(here, "reruns"), plots=false, command="reproduce.jl")
    old = TOML.parsefile(joinpath(here, "..", "results.toml"))["steady_state"]
    new = TOML.parsefile(joinpath(out, "results.toml"))["steady_state"]
    worst = maximum(abs(new[k] - old[k]) / max(1.0, abs(old[k])) for k in keys(old) if old[k] isa Real && isfinite(old[k]))
    println("Re-run written to ", out)
    println("Largest relative difference in results.toml: ", worst)
    worst < 1e-8 ? println("REPRODUCED") : error("Results differ from the original run")
    """)
end

"""
    run_simulation(sim::Simulation; transition=nothing, root="simulations", tmp=false,
                   plots=true, command=join(ARGS, " "), label="") -> output directory

`label` names the configuration in the directory name (see `output_directory`).

Solve the steady state (and the transition, if a transition algorithm is given), and write a
complete backup of the run (see the header of src/output/backup.jl).
"""
function run_simulation(sim::Simulation; transition=nothing, root=joinpath(PKG_ROOT, "simulations"),
                        tmp=false, plots=true, command="julia run_simulation.jl " * join(ARGS, " "),
                        no_dynamics_reason="", label="")
    sim_no_dynamics_reason = no_dynamics_reason
    dir = output_directory(sim.name; root=root, tmp=tmp, label=label)
    started = now()
    meta = Dict{String,Any}("command" => command, "output_directory" => dir, "started" => string(started),
                            "julia_version" => string(VERSION), "hostname" => gethostname(),
                            "git_commit" => git_commit(), "package" => "DynamicDistributions",
                            "package_versions" => package_versions())
    ss = nothing; tr = nothing
    with_logfile(joinpath(dir, "simulation.log")) do
        @info "Simulation $(sim.name) started" command
        @info "Output directory: $dir"
        @info "Model: closure=$(nameof(typeof(sim.model.closure))), process=$(nameof(typeof(sim.model.process))), grid na=$(sim.model.grid.na)"
        @info "Algorithms: hjb=$(nameof(typeof(sim.hjb))), kfe=$(nameof(typeof(sim.kfe))), equilibrium=$(nameof(typeof(sim.equilibrium)))"
        t = @elapsed ss = solve_steady_state(sim)
        @info @sprintf("Steady state solved in %.2f s: r = %.10g, w = %.10g, K = %.10g, converged = %s", t, ss.prices.r, ss.prices.w, ss.K, ss.converged)
        ss.converged || @warn "Steady state did NOT converge; results are saved but must not be used"
        if transition !== nothing
            @info "Transition: $(nameof(typeof(transition)))"
            t = @elapsed tr = solve_transition(sim, ss, transition)
            @info @sprintf("Transition solved in %.2f s: converged = %s after %d iterations", t, tr.converged, tr.iterations)
        end
        files = write_csv_data(dir, ss; transition=tr, closure=sim.model.closure)
        if tr !== nothing && tr.policy !== nothing
            append!(files, write_policy_data(joinpath(dir, "data"), tr, transition))
        end
        @info "Data written: $(join(files, ", "))"
        if plots
            pdir = joinpath(dir, "plots"); mkpath(pdir)
            prod = has_production(sim.model.closure)
            pf = plot_steady_state(pdir, ss; production=prod)
            if tr === nothing
                @info "No dynamics figures: " * (isempty(sim_no_dynamics_reason) ? "no transition was requested" : sim_no_dynamics_reason)
            else
                ref = tr.policy === nothing ? ss : tr.policy.terminal       # reference lines: the terminal steady state
                append!(pf, plot_transition(pdir, ref, tr; label=transition_label(transition), ρ=sim.model.household.ρ, production=prod))
                tr.policy === nothing || append!(pf, plot_policy(pdir, tr, transition; production=prod))
            end
            open(joinpath(pdir, "README.md"), "w") do io
                println(io, "# Figures\n\n| File | Content |\n|---|---|")
                for f in pf; n = splitext(basename(f))[1]; println(io, "| $(basename(f)) | $(PLOT_DESCRIPTIONS[n]) |"); end
            end
            @info "Plots written: $(length(pf)) files"
        end
        meta["finished"] = string(now())
        meta["duration_seconds"] = round((now() - started).value / 1000, digits=2)
        cfg = Dict{String,Any}("simulation" => to_dict(sim), "run" => meta)
        tr === nothing || (cfg["transition"] = to_dict(transition))
        open(io -> TOML.print(io, cfg; sorted=true), joinpath(dir, "configuration.toml"), "w")
        res = Dict{String,Any}("steady_state" => Dict(k => (isfinite(v) ? v : string(v)) for (k, v) in summary_statistics(ss)))
        res["steady_state"]["converged"] = ss.converged
        if tr !== nothing
            res["transition"] = Dict{String,Any}("converged" => tr.converged, "iterations" => tr.iterations, "max_abs_excess" => tr.distance)
            if tr.policy !== nothing
                res["terminal_steady_state"] = Dict(k => (isfinite(v) ? v : string(v)) for (k, v) in summary_statistics(tr.policy.terminal))
                res["transition"]["policy"] = tr.policy.description
            end
        end
        open(io -> TOML.print(io, res; sorted=true), joinpath(dir, "results.toml"), "w")
        write_configuration_txt(joinpath(dir, "configuration.txt"), sim, ss, meta; transition=tr)
        snapshot_source(dir, sim, command; transition=transition)
        open(joinpath(dir, "README.md"), "w") do io
            println(io, "# $(sim.name) — run of $(meta["started"])\n\n$(sim.description)\n")
            println(io, "- `configuration.txt`: every parameter with its meaning, results, convergence")
            println(io, "- `configuration.toml`: machine-readable specification; `results.toml`: results")
            println(io, "- `simulation.log`, `data/` (see data/README.md), `plots/` (see plots/README.md)")
            println(io, "- `reproducibility/`: source snapshot and `reproduce.jl` (`cd reproducibility && julia --project=. reproduce.jl`)")
        end
        @info "Backup complete: $dir"
    end
    return dir
end
