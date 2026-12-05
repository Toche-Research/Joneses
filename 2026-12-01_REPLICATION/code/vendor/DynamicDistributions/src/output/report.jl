# Human-readable configuration.txt: every parameter (with its full path, value and meaning),
# derived quantities, results and convergence information.

const RULE = "="^88

function _print_tree(io, d::AbstractDict, prefix::String)
    T = get(d, "type", "")
    isempty(T) || println(io, rpad(prefix == "" ? "(root)" : prefix, 44), " :: ", T)
    for k in sort(collect(keys(d)))
        k == "type" && continue
        v = d[k]
        path = prefix == "" ? k : prefix * "." * k
        if v isa AbstractDict
            _print_tree(io, v, path)
        else
            val = v isa AbstractVector ? (length(v) <= 12 ? string(v) : "[$(length(v)) values: $(first(v)) … $(last(v))]") : string(v)
            println(io, "  ", rpad(path, 42), " = ", rpad(val, 24), "  # ", describe_field(Symbol(k)))
        end
    end
end

section(io, title) = (println(io); println(io, RULE); println(io, title); println(io, RULE))

function write_configuration_txt(path, sim, ss, meta; transition=nothing)
    S = ss.state
    open(path, "w") do io
        println(io, RULE)
        println(io, "SIMULATION: ", sim.name)
        println(io, "Generated:  ", meta["finished"])
        println(io, RULE)
        println(io, sim.description)

        section(io, "0. RUN INFORMATION")
        for k in ("command", "output_directory", "started", "finished", "duration_seconds",
                  "julia_version", "hostname", "git_commit", "package")
            haskey(meta, k) && println(io, "  ", rpad(k, 20), meta[k])
        end
        println(io, "  Direct dependencies (all versions: reproducibility/Manifest.toml):")
        direct = keys(get(TOML.parsefile(joinpath(PKG_ROOT, "Project.toml")), "deps", Dict()))
        for (p, v) in sort(collect(meta["package_versions"])); p in direct && println(io, "    ", rpad(p, 20), v); end

        section(io, "1. MODEL AND ALGORITHM SPECIFICATION (every parameter; machine-readable copy: configuration.toml)")
        println(io, "Override any line from the command line with  path=value,  e.g.  model.household.ρ=0.04")
        println(io)
        _print_tree(io, to_dict(sim), "")

        section(io, "2. DERIVED QUANTITIES")
        @printf(io, "  Asset grid: na = %d on [%.4g, %.4g], min da = %.4g, max da = %.4g\n", S.na, S.a[1], S.a[end], minimum(S.daf), maximum(S.daf))
        println(io, "  Productivity grid z (nz = $(S.nz)): ", round.(S.z, sigdigits=6))
        πz = stationary_distribution(DiscretizedProcess(S.z, S.Λ, S.ωz))
        println(io, "  Stationary probability of each z: ", round.(πz .* S.ωz, sigdigits=6))
        @printf(io, "  Effective labor supply L = %.10g\n", ss.L)
        if S.nz <= 6
            println(io, "  Intensity matrix Λ (rates per year):")
            for i in 1:S.nz; println(io, "    ", round.(Matrix(S.Λ)[i, :], sigdigits=6)); end
        end
        println(io, "  States: na × nz = $(S.na * S.nz)")

        section(io, "3. STEADY-STATE RESULTS")
        for (k, v) in summary_statistics(ss); @printf(io, "  %-34s %.10g\n", k, v); end

        section(io, "4. CONVERGENCE")
        println(io, "  Steady state converged: ", ss.converged)
        println(io, "  Final HJB solve: $(ss.hjb_iterations) iterations, sup|ΔV| = $(ss.hjb_distance)")
        println(io, "  Equilibrium iterations (also in data/equilibrium_iterations.csv):")
        for h in ss.history
            println(io, "    ", join(["$k=$(v isa Float64 ? round(v, sigdigits=10) : v)" for (k, v) in pairs(h)], "  "))
        end

        if transition !== nothing
            section(io, "5. TRANSITION DYNAMICS")
            tr = transition
            println(io, "  Converged: $(tr.converged) after $(tr.iterations) iterations, max excess along the path = $(tr.distance)")
            @printf(io, "  r(0) = %.8g, r(T) = %.8g;  aggregate wealth(0) = %.8g, aggregate wealth(T) = %.8g\n",
                    tr.r[1], tr.r[end], tr.K_supply[1], tr.K_supply[end])
            println(io, "  Paths in data/transition.csv")
        end

        section(io, "6. FILES IN THIS DIRECTORY")
        println(io, "  configuration.txt        this file")
        println(io, "  configuration.toml       complete specification, machine-readable (input of reproduce.jl)")
        println(io, "  results.toml             scalar results (checked by reproduce.jl)")
        println(io, "  simulation.log           timestamped log of the run")
        println(io, "  data/                    CSV data, see data/README.md")
        println(io, "  plots/                   figures, see plots/README.md")
        println(io, "  reproducibility/         source snapshot, Project.toml, Manifest.toml, run script, reproduce.jl")

        section(io, "7. HOW TO REPRODUCE")
        println(io, "  cd reproducibility && julia --project=. reproduce.jl")
        println(io, "  (re-runs the simulation from configuration.toml with the saved source and package versions,")
        println(io, "   and compares the results with results.toml)")
    end
end
