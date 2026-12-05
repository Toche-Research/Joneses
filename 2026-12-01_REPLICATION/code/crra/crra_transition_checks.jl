# Checks of the transition solver crra_transition.jl.
# 1. Representative-agent limit (household block) (no income risk, z ≡ 1.5, all households at the same wealth): consumption is linear in
#    wealth with a common slope and the economy aggregates to a Ramsey model in which relative consumption enters only
#    through the long-run inverse elasticity κ = θ + (1-θ)γ:  dĈ/dt / Ĉ = (r - ρ)/κ - g  (eq. (euler) with c = C, φ = 0),
#    dK̂/dt = Ŷ - Ĉ - (g + δ)K̂. Its saddle path (computed by backward integration from the terminal steady state along
#    the stable eigenvector, RK4) after a permanent rise in g from 2% to 3% gives prices and Ĉ_t; the grid household
#    block, fed these paths from a point mass at K̂_0, must reproduce the saddle path's K̂_t and Ĉ_t.
#    With θ = 1 this tests the keeping-up term: without it (keepingup = false) households would respond with κ = γ.
# 2. The two formulations of the keeping-up term (utility weight ω_t vs discount rate) on the economy with risk.
# Usage: julia --project=.. crra_transition_checks.jl [na]. Writes out/data/transitions/checks_*.csv.
include(joinpath(@__DIR__, "crra_transition.jl"))
global_logger(ConsoleLogger(stderr, Logging.Warn))
na = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 4000
out = joinpath(@__DIR__, "out", "transitions"); mkpath(out)                     # logs and text reports
dat = joinpath(@__DIR__, "out", "data", "transitions"); mkpath(dat)             # produced data

"""Saddle path of the representative-agent model at growth g1, from K̂0: times, K̂, Ĉ (RK4, step h)."""
function ramsey_path(γ, θ, g1, K0; L=1.5, h=1e-3, ε=1e-9)
    κ = θ + (1 - θ)*γ
    f(X) = (K = X[1]; C = X[2]; r = interest_rate(TECH, K, L);
            [output(TECH, K, L) - C - (TECH.δ + g1)*K, C*((r - ρ)/κ - g1)])
    KT = capital_demand(TECH, ρ + κ*g1, L); CT = output(TECH, KT, L) - (TECH.δ + g1)*KT; XT = [KT, CT]
    Jm = zeros(2, 2); for j in 1:2; e = zeros(2); e[j] = 1e-7*XT[j]; Jm[:, j] = (f(XT + e) - f(XT - e))/(2e[j]); end
    E = eigen(Jm); i = argmin(real.(E.values)); v = real.(E.vectors[:, i]); v ./= v[1]
    X = XT + ε*KT*sign(K0 - KT)*v; τ = 0.0; path = [(0.0, X[1], X[2])]
    while (K0 - X[1])*sign(K0 - KT) > 0
        F(Y) = -f(Y); k1 = F(X); k2 = F(X + h/2*k1); k3 = F(X + h/2*k2); k4 = F(X + h*k3)
        X = X + h/6*(k1 + 2k2 + 2k3 + k4); τ += h; push!(path, (τ, X[1], X[2]))
    end
    # the last step overshoots K0 slightly: interpolate the time at which K = K0
    (τ1, k1_, _), (τ0, k0_, _) = path[end], path[end-1]
    τK0 = τ0 + (K0 - k0_)/(k1_ - k0_)*(τ1 - τ0)
    ts = [τK0 - p[1] for p in reverse(path)]; Ks = [p[2] for p in reverse(path)]; Cs = [p[3] for p in reverse(path)]
    (t=ts, K=Ks, C=Cs, λ=real(E.values[i]))
end
interp(x, y, x0) = (j = clamp(searchsortedlast(x, x0), 1, length(x) - 1); y[j] + (y[j+1] - y[j])*(x0 - x[j])/(x[j+1] - x[j]))

io = open(joinpath(dat, "checks_na$(na).csv"), "w")
println(io, "check,gamma,theta,variant,dt,max_abs_diff_s_0_50,diff_s_impact,s_impact_ref,s_impact_solver,max_rel_diff_K_0_50,max_rel_diff_C_0_50,seconds")
# The household block is fed the prices r_t, w_t and the reference consumption Ĉ_t of the Ramsey saddle path, from a
# point mass at K̂_0; its aggregate wealth and consumption must reproduce the saddle path (aggregation is exact without
# risk because consumption is linear in wealth with a common slope). The market-clearing fixed point itself is checked
# by the residuals of the transitions.
for (γ, θ) in ((4.0, 1.0), (4.0, 0.0), (2.0, 0.5), (2.0, 1.0))
    ss2 = steady_norisk(γ, θ, 0.02; na=na); ss3 = steady_norisk(γ, θ, 0.03; na=na)
    ref = ramsey_path(γ, θ, 0.03, ss2.K)
    variants = θ == 1.0 ? [("weight", :weight, true), ("discount", :discount, true), ("no_keeping_up", :weight, false)] : [("weight", :weight, true)]
    for dt in (0.25, 0.125), (lab, form, ku) in variants
        (dt == 0.125 && lab != "weight") && continue
        t1 = time(); T = 200.0; nt = round(Int, T/dt); t = collect(0:nt-1) .* dt; g = fill(0.03, nt)
        Kr = [interp(ref.t, ref.K, x) for x in t]; Cr = [interp(ref.t, ref.C, x) for x in t]
        ip = inputs(Kr, Cr, g, γ, θ, ss3.C, ss3.L, dt; form=form, keepingup=ku)
        A_t, c_t = backward(ss3.S, γ, ss3.V, ip.r, ip.w, ip.ω, ip.ρh, g, dt)
        fw = forward(ss3.S, A_t, c_t, ss2.m, dt)
        Y = [output(TECH, k, ss3.L) for k in Kr]
        s = 1 .- fw.Cs ./ Y; sref = 1 .- Cr ./ Y
        sel = t .<= 50
        d = maximum(abs.(s[sel] .- sref[sel])); dK = maximum(abs.(fw.Ks[sel] ./ Kr[sel] .- 1)); dC = maximum(abs.(fw.Cs[sel] ./ Cr[sel] .- 1))
        @printf(io, "ramsey,%.1f,%.1f,%s,%g,%.3e,%.3e,%.6f,%.6f,%.3e,%.3e,%.0f\n", γ, θ, lab, dt, d, s[1] - sref[1], sref[1], s[1], dK, dC, time() - t1); flush(io)
        @printf("Ramsey check γ=%.0f θ=%.1f %-14s dt=%.3f: max|s - s_ref| on [0,50] = %.2e, max rel. K gap %.2e, C gap %.2e (impact: ref %.5f, solver %.5f; s0 %.5f, sT %.5f; stable root %.4f)\n",
                γ, θ, lab, dt, d, dK, dC, sref[1], s[1], ss2.s, ss3.s, ref.λ); flush(stdout)
    end
end
# formulations of the keeping-up term, economy with risk (baseline calibration), growth path of experiment (b)
gLP = lp_growth_path()
for (γ, θ) in ((4.0, 1.0), (2.0, 1.0))
    ss2 = steady(γ, θ, 0.02, "moll"; na=na)
    J = jacobians(ss2, 800, 0.25)
    tw = transition(ss2, ss2, gLP; T=200.0, dt=0.25, form=:weight, J=J, verbose=false)
    td = transition(ss2, ss2, gLP; T=200.0, dt=0.25, form=:discount, J=J, verbose=false)
    tn = transition(ss2, ss2, gLP; T=200.0, dt=0.25, keepingup=false, J=J, verbose=false)
    aw, ad, an = annual(tw, tw.s), annual(td, td.s), annual(tn, tn.s)
    @printf(io, "form,%.1f,%.1f,discount_vs_weight,0.25,%.3e,%.3e,%.6f,%.6f,%.1e,%.1e,0\n", γ, θ, maximum(abs.(ad .- aw)), ad[1] - aw[1], aw[1], ad[1], td.gap, tw.gap)
    @printf(io, "form,%.1f,%.1f,no_keeping_up_vs_weight,0.25,%.3e,%.3e,%.6f,%.6f,%.1e,%.1e,0\n", γ, θ, maximum(abs.(an .- aw)), an[1] - aw[1], aw[1], an[1], tn.gap, tw.gap)
    @printf("forms γ=%.0f θ=%.1f: annual s - s0 (pp) weight: %s\n                discount: %s\n           no keeping up: %s\n", γ, θ,
            join([@sprintf("%.3f", 100*(x - ss2.s)) for x in aw], " "), join([@sprintf("%.3f", 100*(x - ss2.s)) for x in ad], " "),
            join([@sprintf("%.3f", 100*(x - ss2.s)) for x in an], " ")); flush(stdout)
end
close(io)
