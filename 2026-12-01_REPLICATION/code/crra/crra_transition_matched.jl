# Robustness of experiment (b) of crra_transition.jl: the local projection estimates the response of GDP growth, while
# the model is fed the path of trend (technology) growth g_t. Model GDP growth is g_t + dlog Ŷ/dt, which differs from g_t
# because capital per effective worker falls during the burst and recovers afterwards. Here the path g_t (annual steps,
# h = 0..10, 2% afterwards) is adjusted until the model's GDP growth from the start to the end of each year,
# log(A Ŷ)(h+1) - log(A Ŷ)(h), equals 2% + 0.01 β_h, h = 0..10 (fixed-point iteration g ← g + (target - model growth),
# year by year). Growth between annual averages of GDP (the data's definition) is not matched: with growth piecewise
# constant within years, matching it would require inverting a two-year moving average, which has a unit root.
# Usage: julia --project=.. crra_transition_matched.jl [na] [cases]. Writes out/data/transitions/matched_<na>.csv.
include(joinpath(@__DIR__, "crra_transition.jl"))
global_logger(ConsoleLogger(stderr, Logging.Warn))
na = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 4000
cases = length(ARGS) > 1 ? [Tuple(parse.(Float64, split(c, ":"))) for c in split(ARGS[2], ",")] : [(γ, θ) for γ in (2.0, 4.0) for θ in (0.0, 0.5, 1.0)]
lp = [parse.(Float64, split(l, ",")) for l in readlines(joinpath(@__DIR__, "..", "empirics", "out", "data", "lp_growth_on_growth.csv"))[2:end]]
β = [l[2] for l in lp]; H = length(β) - 1; g0 = 0.02; T = 200.0; dt = 0.25
"""GDP growth from the start to the end of each year, log(A Ŷ)(h+1) - log(A Ŷ)(h), years 0..H."""
function gdp_growth(tr, Y0)
    logA = [0.0; cumsum(tr.g .* dt)]; n(h) = round(Int, h/dt) + 1
    [logA[n(h+1)] - logA[n(h)] + log(tr.Y[n(h+1)]) - log(tr.Y[n(h)]) for h in 0:H]
end
dat = joinpath(@__DIR__, "out", "data", "transitions"); mkpath(dat)   # produced data (logs stay in out/transitions/)
io = open(joinpath(dat, "matched_na$(na).csv"), "w")
println(io, "gamma,theta,iteration,h,g_input,gdp_growth,target,ds_pp")
for (γ, θ) in cases
    ss = steady(γ, θ, 0.02, "moll"; na=na); J = jacobians(ss, round(Int, T/dt), dt)
    target = g0 .+ 0.01 .* β; gin = copy(target)
    for k in 0:4
        gf = t -> (h = floor(Int, t + 1e-9); h <= H ? gin[h+1] : g0)
        tr = transition(ss, ss, gf; T=T, dt=dt, J=J, verbose=false)
        gg = gdp_growth(tr, output(TECH, ss.K, ss.L)); sa = annual(tr, tr.s; H=H)
        for h in 0:H
            @printf(io, "%.1f,%.1f,%d,%d,%.8f,%.8f,%.8f,%.6f\n", γ, θ, k, h, gin[h+1], gg[h+1], target[h+1], 100*(sa[h+1] - ss.s))
        end
        flush(io)
        @printf("γ=%.0f θ=%.1f iteration %d: max|GDP growth - target| = %.2e; s - s0 (pp): %s\n", γ, θ, k, maximum(abs.(gg .- target)),
                join([@sprintf("%.3f", 100*(x - ss.s)) for x in sa], " ")); flush(stdout)
        maximum(abs.(gg .- target)) < 1e-6 && break
        gin .+= target .- gg
    end
end
close(io)
