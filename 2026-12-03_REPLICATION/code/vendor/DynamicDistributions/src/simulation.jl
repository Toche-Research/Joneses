# A Simulation = a model + one algorithm per step. This is what a parameters file builds.

# ---------------------------------------------------------------------------
"""
    Simulation(; name, model, hjb, kfe, equilibrium, description="")

Everything needed to reproduce a run: the model and the algorithm for each step.
"""
struct Simulation{M<:Model,H<:AbstractHJBSolver,F<:AbstractKFESolver,E<:AbstractEquilibrium}
    name::String
    description::String
    model::M
    hjb::H
    kfe::F
    equilibrium::E
end

Simulation(; name, model, hjb=ImplicitHJB(), kfe=FixedRowKFE(), equilibrium, description="") =
    Simulation(name, description, model, hjb, kfe, equilibrium)

function solve_steady_state(sim::Simulation; policy=NoPolicy())
    validate_simulation(sim; policy=policy)
    sim = calibrate_preferences(sim)        # preferences that depend on a benchmark (rank model); otherwise unchanged
    ss = solve_equilibrium(sim.model, sim.hjb, sim.kfe, sim.equilibrium; policy=policy)
    ss.extras["household"] = sim.model.household
    validate_upper_tail(ss.state, ss.g)
    return ss
end

"""
    with_growth(sim, g) -> Simulation

The same economy with trend growth g (`model.closure.growth = g`), solved relative to trend. The
bisection bracket on r is set to [rmin, 0.99·(ρ + γg)]: with growth the equilibrium r can exceed ρ
(the bound on a stationary detrended distribution is r - g < ρ + (γ - 1)g; article, Section 5).
"""
function with_growth(sim::Simulation, g::Real)
    s = with_overrides(sim, ["model.closure.growth" => string(Float64(g))])
    s.equilibrium isa BisectionR || return s
    e = s.equilibrium; rmax = 0.99 * return_bound(s.model.household, s.model.closure)
    Simulation(s.name, s.description, s.model, s.hjb, s.kfe, BisectionR(e.rmin, rmax, clamp(e.r0, e.rmin, rmax), e.tol, e.maxit))
end
