# Shared by crra_gamma_sweep.jl and crra_boundary.jl: one steady state of the economy of crra_sweep.jl.
using Printf, Logging
global_logger(ConsoleLogger(stderr, Logging.Warn))
const BASE = simulation_spec("aiyagari_poisson")
const RHO = 0.05
const GRID = PowerGrid(amin=0.0, amax=4.0, na=4000, power=2.0)
income(cal) = cal == "moll" ? TwoStateMarkov(z1=1.0, z2=2.0, λ12=1/3, λ21=1/3) :     # income 1 or 2, spells of 3 years
                              TwoStateMarkov(z1=1.25, z2=1.75, λ12=0.1, λ21=0.1)       # gap 1/3 of the mean, spells of 10 years
function solve_economy(cal, γ, θ, g)
    tech = BASE.model.closure.technology
    S = utility_scale(γ, RHO)
    H = Household(RelativeCRRA(γ, θ, S), RHO)
    cl = ClosedEconomy(tech, BASE.model.closure.labor, g)
    rmax = 0.99*(RHO + DD.growth_curvature(H.utility)*g)          # r < ρ̂ + g
    e = BASE.equilibrium
    eq = BisectionR(e.rmin, rmax, clamp(e.r0, e.rmin, rmax), e.tol, e.maxit)
    steps = γ <= 6 ? (BASE.hjb.Δ,) : (1e2, 1e1)
    for (k, Δ) in enumerate(steps)
        hjb = γ <= 6 ? BASE.hjb : DD.ImplicitHJB(Δ=Δ, maxit=5000, tol=BASE.hjb.tol, strict=BASE.hjb.strict)
        sim = Simulation(BASE.name, BASE.description, Model(H, income(cal), GRID, cl), hjb, BASE.kfe, eq)
        ss = try
            solve_steady_state(sim)
        catch err
            @warn "steady state failed" cal γ θ g step=Δ error=sprint(showerror, err)[1:min(end, 120)]
            k < length(steps) && @warn "repeating with a smaller time step" step=steps[k+1]
            nothing
        end
        ss === nothing && continue
        r = ss.prices.r
        return (r=r, rho_hat=RHO + (DD.growth_curvature(H.utility) - 1)*g, K_Y=ss.K/output(tech, ss.K, ss.L),
                s=(tech.δ + g)*ss.K/output(tech, ss.K, ss.L), step=Δ, S=S)
    end
    return nothing
end
