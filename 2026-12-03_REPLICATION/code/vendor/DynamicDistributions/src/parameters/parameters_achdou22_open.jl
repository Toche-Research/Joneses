# Achdou, Han, Lasry, Lions & Moll (2022): partial-equilibrium (open economy) model of the
# numerical-accuracy section. Source: references/moll_matlab/achdou/replication/cont_true_dist.m
#   ga = 2; r = 0.03; rho = 1/.95 - 1; Corr = 0.95 (the = -log(Corr)); Var(log z) = 0.2^2;
#   sig2 = Var*2*the; J = 9 points on exp(±2.33·sd), divided by the lognormal mean;
#   I = 10000 points, a = amin + (amax-amin)·x^2, amin = 0, amax = 50; Delta = 10, maxit = 1000.
#   Stored result (comparison/agg_c_cont.txt): aggregate consumption C = 1.0259.

register_spec!("achdou22_open";
    description = "Achdou et al. (2022) partial-equilibrium (open economy) model of the numerical-accuracy section: log-OU income, r = 0.03, power-spaced grid (references/moll_matlab/achdou/replication/cont_true_dist.m).",
    build = function ()
        θ = -log(0.95)                     # persistence 0.95 → mean-reversion speed
        σ = sqrt(0.2^2 * 2θ)               # stationary variance of log z = 0.2²
        Simulation(
            name = "achdou22_open", description = spec_description("achdou22_open"),
            model = Model(
                household = Household(CRRA(γ=2.0), 1 / 0.95 - 1),
                process   = LogOrnsteinUhlenbeck(θ=θ, σ=σ, nz=9, nsd=2.33, normalize=true, upwind=false),
                grid      = PowerGrid(amin=0.0, amax=50.0, na=1000, power=2.0),   # paper: na = 10000
                closure   = OpenEconomy(r=0.03, w=1.0)),
            hjb = ImplicitHJB(Δ=10.0, maxit=1000, tol=1e-6),
            kfe = FixedRowKFE(),
            equilibrium = PartialEquilibrium())
    end,
    dynamics = () -> InitialDistributionTransition(initial_condition=ScaledWealth(fraction=0.5), T=200.0, nt=400))
