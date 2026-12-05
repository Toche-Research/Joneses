# Transition dynamics of the closed-form exponential economy of joneses_model.jl: the one-dimensional stable manifold
# of the balanced growth path, and the response to an unexpected permanent rise in trend growth (capital per effective
# worker is predetermined, detrended consumption jumps onto the new saddle path). Included by make_results.jl, and run
# on its own writes code/out/data/closed_transition.csv, the data of the PGFPlots source figures/fig_transition.tex, which
# the submitted paper does not include; the saddle-path statements of Appendix C come from the printed output.
# Needs only the Julia standard library. Run from code/: julia src/dynamics.jl
include("joneses_model.jl")
using LinearAlgebra, Printf
"""Stable manifold (one-dimensional): integrate backward in time from the steady state along the stable
eigenvector, on both sides; returns the paths sorted by k̂ (each row: ĉ, x, m, k̂, μ = Ċ/C)."""
function stable_manifold(p, S; closed, kmin, kmax, ε=1e-6, dt=0.05, nmax=200_000)
    J = jacobian(p, S; closed=closed); E = eigen(J)
    i = argmin(real.(E.values)); v = real.(E.vectors[:, i]); v ./= v[4]       # normalized on k̂
    rows = Vector{Vector{Float64}}()
    for sgn in (-1, 1)
        X = S + sgn*ε*S[4]*v
        for n in 1:nmax
            # RK4 backward in time
            F(Y) = -rhs(p, Y; closed=closed)
            k1 = F(X); k2 = F(X + dt/2*k1); k3 = F(X + dt/2*k2); k4 = F(X + dt*k3)
            X = X + dt/6*(k1 + 2k2 + 2k3 + k4)
            (all(isfinite, X) && X[1] > 0 && X[2] > 1 && X[3] > 0 && kmin < X[4] < kmax) || break
            r = closed ? rate(p, X[4]) : p.r
            push!(rows, [X; r - p.ρ + Φ(p, X[2])])
        end
    end
    push!(rows, [S; (closed ? rate(p, S[4]) : p.r) - p.ρ + Φ(p, S[2])])
    sort!(rows, by = r -> r[4])
    rows, real(E.values[i])
end
interp_row(rows, k) = (j = clamp(searchsortedlast([r[4] for r in rows], k), 1, length(rows)-1);
                       t = (k - rows[j][4])/(rows[j+1][4] - rows[j][4]); (1-t)*rows[j] + t*rows[j+1])
if abspath(PROGRAM_FILE) == @__FILE__
    mkpath(joinpath(@__DIR__, "..", "out"))                            # logs and text reports
    mkpath(joinpath(@__DIR__, "..", "out", "data"))                    # produced data
    # closed economy: transition paths from below for g = 1, 2, 3%
    open(joinpath(@__DIR__, "..", "out", "data", "closed_transition.csv"), "w") do io
        println(io, "g,k,c,saving_rate,cons_growth,r")
        for g in (0.01, 0.02, 0.03)
            p = Params(g=g); b = bgp_closed(p); S = [b.c, b.x, b.m, b.k]
            rows, λs = stable_manifold(p, S; closed=true, kmin=0.3*b.k, kmax=1.5*b.k)
            @printf("closed g=%.2f: stable root %.4f, manifold k̂ ∈ [%.3f, %.3f], steady k̂ %.3f\n", g, λs, rows[1][4], rows[end][4], b.k)
            for r in rows[1:max(1, length(rows)÷300):end]
                r[4] <= b.k || continue
                @printf(io, "%.2f,%.6f,%.6f,%.6f,%.6f,%.6f\n", g, r[4], r[1], 1 - r[1]/f(p, r[4]), r[5], rate(p, r[4]))
            end
        end
    end
    # unexpected permanent rise in growth, closed economy: k̂ is predetermined, ĉ jumps onto the new saddle path
    println("growth shock (closed economy): saving rate on impact and in the new steady state")
    for (g0, g1) in ((0.01, 0.02), (0.02, 0.03))
        p0 = Params(g=g0); b0 = bgp_closed(p0); p1 = Params(g=g1); b1 = bgp_closed(p1)
        rows, = stable_manifold(p1, [b1.c, b1.x, b1.m, b1.k]; closed=true, kmin=0.5*b1.k, kmax=1.6*b0.k)
        r = interp_row(rows, b0.k)
        @printf("  g %.2f → %.2f: saving rate %.4f (old steady state) → %.4f (impact) → %.4f (new steady state); consumption growth on impact %.4f\n",
                g0, g1, b0.s, 1 - r[1]/f(p1, b0.k), b1.s, r[5])
    end
end
