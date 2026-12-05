# Aiyagari economy with an Ornstein–Uhlenbeck income process in levels (Achdou et al. 2022,
# Section 4 / Moll's aiyagari_diffusion_equilibrium.m):
#   ga = 2; alpha = 0.35; delta = 0.1; rho = 0.05; zmean = 1; sig2 = 0.10^2; Corr = exp(-0.3);
#   J = 40 on [0.5, 1.5]; I = 100 on [-1, 30]; K = 3.8; relax = 0.99; Delta = 1000; L = 1.
# The MATLAB code upwinds the OU drift (upwind = true); the Julia port in references/moll_julia
# does not (upwind = false reproduces it to 13 digits).

register_spec!("achdou22_closed";
    description = "Aiyagari economy with OU income in levels, closed economy, relaxation on K (Moll, aiyagari_diffusion_equilibrium.m).",
    build = () -> Simulation(
        name = "achdou22_closed", description = spec_description("achdou22_closed"),
        model = Model(
            household = Household(CRRA(γ=2.0), 0.05),
            process   = OrnsteinUhlenbeck(θ=0.3, σ=0.10, zmean=1.0, zmin=0.5, zmax=1.5, nz=40, upwind=true),
            grid      = UniformGrid(amin=-1.0, amax=30.0, na=100),
            closure   = ClosedEconomy(CobbDouglas(α=0.35, δ=0.10, tfp=1.0), 1.0)),
        hjb = ImplicitHJB(Δ=1000.0, maxit=100, tol=1e-6),
        kfe = FixedRowKFE(),
        equilibrium = RelaxationK(K0=3.8, relax=0.99, tol=1e-5, maxit=100)),
    dynamics = () -> InitialDistributionTransition(initial_condition=ScaledWealth(fraction=0.5), T=200.0, nt=400,
                                                   maxit=500, tol=1e-5, update=ConstantRelaxation(relax=0.1)))

# Same economy, different equilibrium algorithm (swappability check).
register_spec!("achdou22_closed_bisection";
    description = "Same economy as achdou22_closed, solved by bisection on r instead of relaxation on K.",
    build = function ()
        base = simulation_spec("achdou22_closed")
        Simulation(name = "achdou22_closed_bisection", description = spec_description("achdou22_closed_bisection"),
                   model = base.model, hjb = base.hjb, kfe = base.kfe,
                   equilibrium = BisectionR(rmin=0.01, rmax=0.99 * 0.05, r0=0.04, tol=1e-5, maxit=60))
    end,
    dynamics = () -> InitialDistributionTransition(initial_condition=ScaledWealth(fraction=0.5), T=200.0, nt=400,
                                                   maxit=500, tol=1e-5, update=ConstantRelaxation(relax=0.1)))
