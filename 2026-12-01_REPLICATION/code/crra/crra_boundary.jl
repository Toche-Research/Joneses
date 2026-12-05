# The boundary of Figure 3(a) (Appendix A.2): for each risk aversion, the weight θ* on relative consumption at which the
# steady-state slope Δs/Δg between g = 0 and g = 4% (the slope of Table 3) is zero, found by regula falsi (Illinois)
# on θ in [0, 1]. At g = 0 the steady state does not depend on θ, so each step solves one economy (g = 4%).
# Same economy and settings as crra_gamma_sweep.jl. Writes out/data/crra_boundary_<calibration>.csv.
# Usage: julia --project=.. crra_boundary.jl <calibration>   (moll | joneses)
include("relative_crra.jl"); include("steady_state_common.jl")
cal = length(ARGS) > 0 ? ARGS[1] : "moll"
dat = joinpath(@__DIR__, "out", "data"); mkpath(dat)
out = joinpath(dat, "crra_boundary_$(cal).csv")
δ = BASE.model.closure.technology.δ
open(io -> println(io, "calibration,gamma,theta_star,slope_at_root,solves,theta_riskless"), out, "w")
for γ in (2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
    riskless = (γ - 1 - RHO/δ)/(γ - 1)
    s0 = solve_economy(cal, γ, 0.0, 0.0).s
    f(θ) = (solve_economy(cal, γ, θ, 0.04).s - s0)/0.04
    a, b = 0.0, 1.0; fa, fb = f(a), f(b); n = 2
    if fa > 0
        open(io -> @printf(io, "%s,%.1f,NaN,%.4f,%d,%.4f\n", cal, γ, fa, n, riskless), out, "a")
        @printf("%s γ=%.1f: slope %.3f > 0 at θ = 0, no boundary in [0, 1]\n", cal, γ, fa); continue
    end
    side = 0; c = b; fc = fb
    while b - a > 2e-3 && n < 30
        c = (a*fb - b*fa)/(fb - fa); fc = f(c); n += 1
        if fc < 0; a, fa = c, fc; side == -1 && (fb /= 2); side = -1
        else b, fb = c, fc; side == 1 && (fa /= 2); side = 1 end
        abs(fc) < 2e-3 && break
    end
    open(io -> @printf(io, "%s,%.1f,%.4f,%.4f,%d,%.4f\n", cal, γ, c, fc, n, riskless), out, "a")
    @printf("%s γ=%.1f: θ* = %.4f (slope %.4f, %d solves; riskless %.4f)\n", cal, γ, c, fc, n, riskless); flush(stdout)
end
println("wrote ", out)
