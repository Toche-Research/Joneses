# First-order responses of the isoelastic economy with a gradually adjusting reference (crra_transition_reference.jl)
# to news about the level of technology, for a list of adjustment speeds ν, on which make_reference_lp.py runs the
# local projections of the paper. Same construction as crra_transition_linear.jl: for each economy (γ, θ), the steady
# state at g = 2% and the Jacobians of the household block are computed once (they do not depend on ν); for each ν the
# responses of K̂ and Ĉ to a unit-level impulse of trend growth at each fine time step m are solved to first order and
# the paths of the log GDP deviation x and of the saving-rate deviation ds are written in points per one-point impulse.
# ν = Inf reproduces crra_transition_linear.jl (the reference is current average consumption) and is checked against
# it; as ν → 0 the reference is frozen in levels, which is close to, but not the same as, the economy with term (iv)
# switched off (there the detrended reference is frozen). ν must be positive: at ν = 0 the detrended reference is zero.
# Usage: julia --project=.. crra_transition_reference_linear.jl [dt] [T] [cases] [nus] [na]
# Writes out/linear/F_ref_<γ>-<θ>_nu<ν>_dt<dt>_T<T>_{x,s}_<nt>x<Mmax>.bin (raw Float64, column-major).
include(joinpath(@__DIR__, "crra_transition_reference.jl"))
global_logger(ConsoleLogger(stderr, Logging.Warn))
dt = length(ARGS) > 0 ? parse(Float64, ARGS[1]) : 0.0625
T = length(ARGS) > 1 ? parse(Float64, ARGS[2]) : 100.0
cases = length(ARGS) > 2 && ARGS[3] != "all" ? [Tuple(parse.(Float64, split(c, ":"))) for c in split(ARGS[3], ",")] : [(2.0, 1.0), (4.0, 1.0)]
nus = length(ARGS) > 3 ? parse.(Float64, split(ARGS[4], ",")) : [Inf, 2.0, 1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02]
na = length(ARGS) > 4 ? parse(Int, ARGS[5]) : 4000
nt = round(Int, T/dt); t = collect(0:nt-1) .* dt
Mmax = round(Int, min(25.0, T/4)/dt)
out = joinpath(@__DIR__, "out", "linear"); mkpath(out)
α = TECH.α
for (γ, θ) in cases
    t0 = time()
    ss = steady(γ, θ, 0.02, "moll"; na=na)
    J = jacobians(ss, nt, dt; inputs=(:r, :w, :ω, :ρh, :g))
    tj = time() - t0
    dG = zeros(nt, Mmax); for m in 1:Mmax; dG[m, m] = 0.01/dt; end
    logA = vcat(zeros(1, Mmax), cumsum(dG .* dt, dims=1)[1:end-1, :])
    for ν in nus
        t1 = time()
        Fac = lu(residual_jacobian_ref(J, ss, nt, dt, ν))
        dK, dC = linear_irf_ref(ss, J, Fac, dG, ν, dt)
        x = logA .+ α .* dK ./ ss.K
        ds = -dC ./ ss.Y .+ (ss.C/ss.Y) .* α .* dK ./ ss.K
        tag = @sprintf("%g-%g_nu%g_dt%g_T%d", γ, θ, ν, dt, round(Int, T))
        write(joinpath(out, "F_ref_$(tag)_x_$(nt)x$(Mmax).bin"), 100 .* x)
        write(joinpath(out, "F_ref_$(tag)_s_$(nt)x$(Mmax).bin"), 100 .* ds)
        # check: ν = Inf against the baseline of crra_transition.jl
        if isinf(ν)
            Fb = lu(residual_jacobian(J, ss, nt, dt; keepingup=true))
            bK, bC = linear_irf(ss, J, Fb, dG)
            @printf("  check ν=Inf: max |reference − baseline| = %.2e (K), %.2e (C)\n", maximum(abs, dK .- bK), maximum(abs, dC .- bC))
        end
        @printf("  γ=%g θ=%g ν=%g: year-0 saving response to an impulse at t=0: %.4f pp (%.0f s)\n", γ, θ, ν,
                100*sum(ds[1:round(Int, 1/dt), 1])*dt, time() - t1); flush(stdout)
    end
    @printf("γ=%g θ=%g dt=%g T=%g: done in %.0f s (Jacobian %.0f s)\n", γ, θ, dt, T, time() - t0, tj); flush(stdout)
end
