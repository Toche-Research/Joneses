# Aiyagari economy with two-state Poisson income (Moll, aiyagari_poisson_steadystate.m):
#   ga = 2; rho = 0.05; d = 0.05; al = 1/3; Aprod = 0.1; z = (1, 2); la = (1/3, 1/3);
#   I = 1000 on [0, 20]; Delta = 1000; bisection on r in [0.01, 0.99·rho], r0 = 0.04, crit_S = 1e-5.
# MIT-shock variant (aiyagari_poisson_MITshock.m): TFP falls 3% on impact, corr = 0.8 (persistence
# 0.2 per year), T = 200, N = 400, relax = 0.1. Moll uses amin = -0.8, which violates the natural
# borrowing limit along the transition (QUESTIONS Q3); this spec uses amin = -0.7.

_aiyagari_poisson(name, amin) = Simulation(
    name = name, description = spec_description(name),
    model = Model(
        household = Household(CRRA(γ=2.0), 0.05),
        process   = TwoStateMarkov(z1=1.0, z2=2.0, λ12=1 / 3, λ21=1 / 3),
        grid      = UniformGrid(amin=amin, amax=20.0, na=1000),
        closure   = ClosedEconomy(CobbDouglas(α=1 / 3, δ=0.05, tfp=0.1), :stationary_mean)),
    hjb = ImplicitHJB(Δ=1000.0, maxit=100, tol=1e-6),
    kfe = FixedRowKFE(),
    equilibrium = BisectionR(rmin=0.01, rmax=0.99 * 0.05, r0=0.04, tol=1e-5, maxit=40))

register_spec!("aiyagari_poisson";
    description = "Aiyagari economy with two-state Poisson income, closed economy, bisection on r (Moll, aiyagari_poisson_steadystate.m).",
    build = () -> _aiyagari_poisson("aiyagari_poisson", 0.0),
    dynamics = () -> InitialDistributionTransition(initial_condition=ScaledWealth(fraction=0.5), T=200.0, nt=400,
                                                   maxit=500, tol=1e-5, update=ConstantRelaxation(relax=0.1)))

register_spec!("aiyagari_poisson_mit";
    description = "Aiyagari economy with two-state Poisson income and a 3% MIT shock to TFP with persistence 0.8 (Moll, aiyagari_poisson_MITshock.m). Borrowing limit -0.7 instead of Moll's -0.8, which violates the natural borrowing limit along the transition (see QUESTIONS).",
    build = () -> _aiyagari_poisson("aiyagari_poisson_mit", -0.7),
    dynamics = () -> MITShock(shock=TFPShock(tfp_jump=-0.03, persistence=0.2), T=200.0, nt=400, maxit=300, tol=1e-5,
                              update=ConstantRelaxation(relax=0.1)))
