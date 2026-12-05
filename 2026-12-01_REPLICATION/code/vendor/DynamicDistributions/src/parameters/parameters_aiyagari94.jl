# Aiyagari (1994, QJE), Section IV (biblio/Aiyagari(1994).pdf, p. 675-676), in continuous time:
#   model period one year, β = 0.96 (→ ρ = 1/β - 1 so the complete-markets r equals 1/β - 1),
#   α = 0.36, δ = 0.08, CRRA μ ∈ {1, 3, 5}; log labor endowment AR(1) with serial correlation
#   ρ ∈ {0, 0.3, 0.6, 0.9} and coefficient of variation σ ∈ {0.2, 0.4} (innovation sd σ√(1-ρ²)),
#   7-state chain (Aiyagari: Tauchen; here: Rouwenhorst); borrowing limit 0.
#   Table II (p. 678) is discrete time: a benchmark, not an exact target (QUESTIONS Q13).

"""
    aiyagari94_simulation(; μ=3.0, σ=0.2, ρ_ar1=0.6, na=600, amax=100.0, conversion=:linear)

Aiyagari (1994) economy for one cell of Table II (σ = coefficient of variation of the labor
endowment, ρ_ar1 = its serial correlation, μ = relative risk aversion).
"""
function aiyagari94_simulation(; μ=3.0, σ=0.2, ρ_ar1=0.6, na=600, amax=100.0, conversion=:linear)
    disc = 1 / 0.96 - 1
    Simulation(
        name = "aiyagari94", description = spec_description("aiyagari94"),
        model = Model(
            household = Household(CRRA(γ=μ), disc),
            process   = Rouwenhorst(n=7, ar1_persistence=ρ_ar1, ar1_sd=σ * sqrt(1 - ρ_ar1^2), period=1.0,
                                    conversion=conversion, normalize=true),
            grid      = PowerGrid(amin=0.0, amax=amax, na=na, power=2.0),
            closure   = ClosedEconomy(CobbDouglas(α=0.36, δ=0.08, tfp=1.0), :stationary_mean)),
        hjb = ImplicitHJB(Δ=1000.0, maxit=500, tol=1e-6),
        kfe = FixedRowKFE(),
        equilibrium = BisectionR(rmin=-0.05, rmax=0.999 * disc, r0=0.03, tol=1e-4, maxit=60))
end

register_spec!("aiyagari94";
    description = "Aiyagari (1994, QJE) calibration in continuous time: β = 0.96 (ρ = 1/β - 1), α = 0.36, δ = 0.08, CRRA μ = 3, 7-state Rouwenhorst chain for log labor endowment (serial correlation 0.6, coefficient of variation 0.2), zero borrowing limit (biblio/Aiyagari(1994).pdf, Section IV). Discrete-time Table II is a benchmark, not an exact target.",
    build = () -> aiyagari94_simulation(),
    dynamics = () -> InitialDistributionTransition(initial_condition=ScaledWealth(fraction=0.5), T=200.0, nt=400,
                                                   maxit=500, tol=1e-5, update=ConstantRelaxation(relax=0.1)))
