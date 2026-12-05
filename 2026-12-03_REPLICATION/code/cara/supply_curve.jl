# Diagnostic for the relative-CARA economy with a borrowing limit (cara_constrained.jl): at the baseline calibration
# and g = 2%, the asset supply of the stationary distribution at a grid of interest rates, in partial equilibrium.
# Used to choose the bracket for the bisection on r and the top of the asset grid; no table, figure or number of the
# paper comes from here. Aggregate detrended consumption is fixed at the value of the solved equilibrium rather than
# iterated on, so the curve is a diagnostic, not an equilibrium object.
# Usage: julia --project=.. supply_curve.jl <phi> <amax>. Prints to stdout; writes nothing.
using DynamicDistributions, Printf, Logging
const DD = DynamicDistributions
global_logger(ConsoleLogger(stderr, Logging.Error))
struct RelativeCARA <: DD.AbstractUtility; ηc::Float64; Ĉ::Float64; end   # u = -exp(-ηc (c - Ĉ))/ηc: normalized at c = Ĉ
DD.u(U::RelativeCARA, c) = -exp(-U.ηc*(c - U.Ĉ))/U.ηc
DD.uprime(U::RelativeCARA, c) = exp(-U.ηc*(c - U.Ĉ))
DD.uprime_inv(U::RelativeCARA, x) = U.Ĉ - log(x)/U.ηc
DD.growth_curvature(::RelativeCARA) = 1.0
const ρ, η, ψ, λ, α, δ, g = 0.05, 20.0, 1/3, 0.10, 1/3, 0.05, 0.02
Ĉ = 1.4068; φ = parse(Float64, ARGS[1]); amax = parse(Float64, ARGS[2])
H = Household(RelativeCARA(η/Ĉ, Ĉ), ρ); proc = TwoStateMarkov(z1=1 - ψ/2, z2=1 + ψ/2, λ12=λ, λ21=λ)
grid = UniformGrid(amin=-φ*Ĉ, amax=amax, na=1500)
cl = ClosedEconomy(CobbDouglas(α=α, δ=δ, tfp=1.0), :stationary_mean, g)
for r in (0.030, 0.035, 0.040, 0.043, 0.045, 0.047, 0.050)
    w = (1 - α)*((α/(r + δ))^(α/(1 - α)))
    sim = Simulation("x", "x", Model(H, proc, grid, cl), ImplicitHJB(Δ=100.0, maxit=2000, tol=1e-13), FixedRowKFE(), PartialEquilibrium())
    p = DD.prices_at_interest_rate(cl, r, 1.0)
    S = DD.StateSpace(sim.model)
    sol = DD.solve_hjb(S, H, p, sim.hjb)
    up = DD.upwind(sol.V, S, H.utility, p); A = DD.generator(S, up)
    m = vec(DD.state_mass(S, DD.solve_kfe(S, A, DD.FixedRowKFE())))
    a = repeat(S.a, S.nz); c = vec(up.c)
    Kd = (α/(r + δ))^(1/(1 - α))
    @printf("φ=%4.1f r=%.3f: supply %.3f demand %.3f  C=%.4f  at limit %.4f  top %.1e  drift(top) H %.4f L %.4f\n", φ, r, sum(a .* m), Kd, sum(c .* m),
            sum(reshape(m, S.na, S.nz)[1, :]), sum(reshape(m, S.na, S.nz)[end, :]), up.s[end-5, 2], up.s[end-5, 1])
end
