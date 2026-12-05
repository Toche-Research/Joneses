# Open-economy consumption-savings problem with two-state Poisson income: the household block of
# the Huggett economy at a given r (structure of references/moll_matlab/achdou/replication/
# partialeq_subroutine.m; illustrative values, no published target).

register_spec!("huggett_open_two_state";
    description = "Open-economy consumption-savings problem with two-state Poisson income (Achdou et al. 2022, partialeq_subroutine.m structure).",
    build = () -> Simulation(
        name = "huggett_open_two_state", description = spec_description("huggett_open_two_state"),
        model = Model(
            household = Household(CRRA(γ=2.0), 0.05),
            process   = TwoStateMarkov(z1=0.1, z2=0.2, λ12=1.2, λ21=1.2),
            grid      = UniformGrid(amin=-0.15, amax=5.0, na=500),
            closure   = OpenEconomy(r=0.035, w=1.0)),
        hjb = ImplicitHJB(Δ=1000.0, maxit=100, tol=1e-6),
        kfe = FixedRowKFE(),
        equilibrium = PartialEquilibrium()),
    dynamics = () -> InitialDistributionTransition(initial_condition=ScaledWealth(fraction=0.5), T=200.0, nt=400))
