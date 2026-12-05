# The risk aversion at which the steady-state slope Δs/Δg between g = 0 and 4% is zero under absolute consumption
# (θ = 0), found by regula falsi on γ in [2, 3] (the abstract: "saving falls with growth once risk aversion exceeds
# about 2.1"). Without income risk the threshold is 1 + ρ/δ = 2. Same economy and settings as crra_gamma_sweep.jl.
# Writes out/data/crra_gamma_zero.csv. Run of 23 November 2026: 2.104 (baseline), 2.022 (alternative).
# Usage: julia --project=.. crra_gamma_zero.jl
include("relative_crra.jl"); include("steady_state_common.jl")
out = joinpath(@__DIR__, "out", "data", "crra_gamma_zero.csv"); open(io -> println(io, "calibration,gamma_zero,slope_at_root"), out, "w")
for cal in ("moll", "joneses")
    f(γ) = (solve_economy(cal, γ, 0.0, 0.04).s - solve_economy(cal, γ, 0.0, 0.0).s)/0.04
    a, b = 2.0, 3.0; fa, fb = f(a), f(b); c = a; fc = fa; side = 0
    for n in 1:20
        c = (a*fb - b*fa)/(fb - fa); fc = f(c)
        abs(fc) < 1e-4 && break
        if fc > 0; a, fa = c, fc; side == 1 && (fb /= 2); side = 1 else b, fb = c, fc; side == -1 && (fa /= 2); side = -1 end
    end
    @printf("%s: slope zero under absolute consumption at γ = %.3f (slope %.5f)\n", cal, c, fc); flush(stdout)
    open(io -> @printf(io, "%s,%.4f,%.6f\n", cal, c, fc), out, "a")
end
