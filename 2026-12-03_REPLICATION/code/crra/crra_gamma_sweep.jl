# Steady states for risk aversions 1 to 10 (Figure 3(b), Appendix A.2): the economy of crra_sweep.jl at g = 0, 2% and 4%,
# for θ = 0, 1/2 and 1. Reads nothing; writes out/data/crra_gamma_<calibration>.csv.
# For γ > 6 the utility is rescaled (relative_crra.jl) and the time step of the value-function iteration is 10^2
# instead of 10^3; when a solve fails at that step, it is repeated at 10 and the log says so. At γ <= 6 the settings
# are those of crra_sweep.jl, whose results this script reproduces.
# Usage: julia --project=.. crra_gamma_sweep.jl <calibration>   (moll | joneses)
include("relative_crra.jl"); include("steady_state_common.jl")
cal = length(ARGS) > 0 ? ARGS[1] : "moll"
dat = joinpath(@__DIR__, "out", "data"); mkpath(dat)
out = joinpath(dat, "crra_gamma_$(cal).csv")
open(out, "w") do io
    println(io, "calibration,theta,gamma,g,r,r_minus_g,rho_hat,gap,K_Y,saving_rate,converged,hjb_step,utility_scale")
end
for γ in 1.0:1.0:10.0, θ in (0.0, 0.5, 1.0), g in (0.0, 0.02, 0.04)
    res = solve_economy(cal, γ, θ, g)
    open(out, "a") do io
        if res === nothing
            @printf(io, "%s,%.2f,%.1f,%.4f,NaN,NaN,NaN,NaN,NaN,NaN,false,NaN,NaN\n", cal, θ, γ, g)
        else
            @printf(io, "%s,%.2f,%.1f,%.4f,%.6f,%.6f,%.6f,%.6f,%.5f,%.5f,true,%g,%.6g\n", cal, θ, γ, g, res.r, res.r - g,
                    res.rho_hat, res.rho_hat + g - res.r, res.K_Y, res.s, res.step, res.S)
        end
    end
end
println("wrote ", out)
