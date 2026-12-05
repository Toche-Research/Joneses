# Exploration helper for the closed-form exponential economy: prints the balanced growth path of the open economy over
# a grid of risk aversion and growth rates, and of the closed economy with the eigenvalues of the linearized dynamics.
# No table, figure or number of the paper comes from here; it exists to inspect the calibration by hand. Prints to
# stdout; writes nothing. Needs only the Julia standard library. Run from code/: julia src/explore.jl
include("joneses_model.jl")
using LinearAlgebra, Printf
println("OPEN economy (r = 4%, ρ = 5%, λ = 10%, ψ = 1/3, w = 1)")
for η in (10.0, 20.0, 30.0), g in (0.0, 0.01, 0.02, 0.03)
    b = bgp_open(Params(η=η, g=g))
    b === nothing && continue
    @printf("η=%4.0f g=%.2f: x=%.4f Φ=%.4f m=%.4f ĉ=%.4f k̂=%.3f saving rate %.4f\n", η, g, b.x, b.Φ, b.m, b.c, b.k, b.s)
end
println("CLOSED economy (α = 1/3, δ = 5%, ρ = 5%, η = 20, λ = 10%, ψ = 1/3)")
for g in (0.0, 0.01, 0.02, 0.03, 0.04)
    p = Params(g=g); b = bgp_closed(p)
    X = [b.c, b.x, b.m, b.k]; ev = eigvals(jacobian(p, X; closed=true))
    @printf("g=%.2f: r=%.4f r-g=%.4f Φ=%.4f x=%.4f m=%.4f k̂=%.3f ĉ=%.4f s=%.4f | eig %s\n", g, b.r, b.r-g, b.Φ, b.x, b.m, b.k, b.c, b.s,
            join([@sprintf("%.3f%+.3fi", real(e), imag(e)) for e in ev], " "))
end
