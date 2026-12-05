# Huggett (1993)-type exchange economy, bonds in zero net supply (Moll's Huggett codes):
#   huggett_equilibrium_iterate.m: s = 2; rho = 0.05; z = (0.1, 0.2); la = (1.2, 1.2);
#   I = 500 on [-0.15, 5]; Delta = 40; bisection on r in [0.01, 0.04], r0 = 0.03.
#   Huggett_initial/terminal/transition.jl: la1 = 0.6, la2 = 0.5 → 0.8; I = 1000 on [-0.15, 4];
#   Delta = 100; T = 20, N = 100; r path update ξ = 20·exp(-0.05 n) - exp(-0.05 N).

register_spec!("huggett_bond";
    description = "Huggett (1993)-type exchange economy: two-state Poisson income, bonds in zero net supply, bisection on r (Moll, huggett_equilibrium_iterate.m).",
    build = () -> Simulation(
        name = "huggett_bond", description = spec_description("huggett_bond"),
        model = Model(
            household = Household(CRRA(γ=2.0), 0.05),
            process   = TwoStateMarkov(z1=0.1, z2=0.2, λ12=1.2, λ21=1.2),
            grid      = UniformGrid(amin=-0.15, amax=5.0, na=500),
            closure   = BondEconomy(w=1.0, bond_supply=0.0)),
        hjb = ImplicitHJB(Δ=40.0, maxit=100, tol=1e-6),
        kfe = FixedRowKFE(),
        equilibrium = BisectionR(rmin=0.01, rmax=0.04, r0=0.03, tol=1e-9, maxit=60)),
    # Wealth compressed ×0.5 around its (zero) mean; the r path clears the bond market. Moll's ξ0 = 20,
    # ξ_decay = 0.05 (tuned for T = 20, nt = 100) diverges here; ξ0 = 5 with ξ_decay = 2/nt converges
    # (test/transitions/). Near T, r(t) is weakly identified: with zero net supply a change in r
    # changes aggregate saving by Δr·∫a dm = 0 in the last periods, so r(T) can differ from r_ss by
    # a few basis points (QUESTIONS Q15).
    dynamics = () -> InitialDistributionTransition(initial_condition=CompressedWealth(factor=0.5), T=60.0, nt=300,
                                                   maxit=1500, tol=1e-5, update=ExcessDemandUpdate(ξ0=5.0, ξ_decay=0.0067)))

_huggett_tr(λ21, name) = Simulation(
    name = name, description = "Huggett bond economy with λ21 = $λ21 (two-state Poisson, λ12 = 0.6).",
    model = Model(household = Household(CRRA(γ=2.0), 0.05),
                  process   = TwoStateMarkov(z1=0.1, z2=0.2, λ12=0.6, λ21=λ21),
                  grid      = UniformGrid(amin=-0.15, amax=4.0, na=1000),
                  closure   = BondEconomy(w=1.0, bond_supply=0.0)),
    hjb = ImplicitHJB(Δ=100.0, maxit=100, tol=1e-6),
    kfe = FixedRowKFE(),
    equilibrium = BisectionR(rmin=0.01, rmax=0.04, r0=0.03, tol=1e-8, maxit=40))

register_spec!("huggett_bond_transition";
    description = "Huggett bond economy whose low-income state becomes more persistent (λ21: 0.5 → 0.8); transition from the old to the new steady state (Moll, Huggett_transition.jl).",
    build = () -> (s = _huggett_tr(0.8, "huggett_bond_transition");
                   Simulation(s.name, spec_description("huggett_bond_transition"), s.model, s.hjb, s.kfe, s.equilibrium)),
    dynamics = () -> SteadyStateTransition(initial=_huggett_tr(0.5, "huggett_bond_transition_initial"),
                                           T=20.0, nt=100, maxit=1000, tol=1e-5,
                                           update=ExcessDemandUpdate(ξ0=20.0, ξ_decay=0.05)))
