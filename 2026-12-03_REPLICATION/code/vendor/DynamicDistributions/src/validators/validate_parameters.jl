# Parameter validation of a Simulation, BEFORE solving. One `validate!(problems, x)` method per
# component type: a new component adds its own method here (or next to its definition) and
# nothing else changes. All problems are collected and reported together.

"""
    validate_simulation(sim) -> nothing

Check every component of `sim`; throw an `ArgumentError` listing all problems found.
Warnings (economically suspicious but allowed settings) are logged.
"""
function validate_simulation(sim; policy=NoPolicy())
    problems = String[]
    wedge = return_wedge(policy)      # a wealth tax lowers the return of the wealthy to r - τ: the bound is r - τ < ρ
    validate!(problems, sim.model.household)
    validate!(problems, sim.model.process)
    validate!(problems, sim.model.grid)
    validate!(problems, sim.model.household.mortality, sim.model.grid)
    validate!(problems, sim.model.closure, sim.model.household)
    validate!(problems, sim.hjb); validate!(problems, sim.kfe)
    validate_equilibrium!(problems, sim.equilibrium, sim.model.closure, sim.model.household, wedge)
    isempty(problems) && warn_natural_borrowing_limit(sim)
    isempty(problems) || throw(ArgumentError("Invalid specification '$(sim.name)':\n  - " * join(problems, "\n  - ")))
    return nothing
end

check!(problems, ok, msg) = (ok || push!(problems, msg); nothing)

validate!(problems, x, args...) = nothing      # components without specific checks

function validate!(problems, H::Household)
    check!(problems, H.ρ > 0, "household.ρ (discount rate) must be > 0, got $(H.ρ)")
    validate!(problems, H.utility)
    validate!(problems, H.mortality)
    if !(H.mortality isa NoMortality) && H.utility isa RankPreferences
        push!(problems, "mortality is not implemented for RankPreferences (the rank household block solves the base household without it)")
    end
end
validate!(problems, ::NoMortality) = nothing
validate!(problems, M::PerpetualYouth, g::AbstractAssetGrid) =
    check!(problems, g.amin <= M.a_newborn <= g.amax, "mortality.a_newborn = $(M.a_newborn) must lie on the asset grid [$(g.amin), $(g.amax)]")
function validate!(problems, M::PerpetualYouth)
    check!(problems, M.hazard >= 0, "mortality.hazard must be ≥ 0, got $(M.hazard)")
    check!(problems, isfinite(M.a_newborn), "mortality.a_newborn must be finite")
end
validate!(problems, U::CRRA) = check!(problems, U.γ > 0, "utility.γ must be > 0, got $(U.γ)")
validate!(problems, U::CARA) = check!(problems, U.η > 0, "utility.η must be > 0, got $(U.η)")
validate!(problems, U::Power) = check!(problems, U.σ > 0, "utility.σ must be > 0, got $(U.σ)")
validate!(problems, U::QuasiLinear) = (check!(problems, U.β > 0, "utility.β must be > 0, got $(U.β)");
                                       check!(problems, U.θ > 0, "utility.θ must be > 0, got $(U.θ)"))

function validate!(problems, g::Union{UniformGrid,PowerGrid})
    check!(problems, g.amin < g.amax, "grid: amin < amax required, got [$(g.amin), $(g.amax)]")
    check!(problems, g.na >= 3, "grid.na must be ≥ 3, got $(g.na)")
    g isa PowerGrid && check!(problems, g.power > 0, "grid.power must be > 0, got $(g.power)")
end

function validate!(problems, p::OrnsteinUhlenbeck)
    check!(problems, p.θ > 0, "process.θ must be > 0"); check!(problems, p.σ >= 0, "process.σ must be ≥ 0")
    check!(problems, p.zmin < p.zmax, "process: zmin < zmax required"); check!(problems, p.nz >= 2, "process.nz must be ≥ 2")
    check!(problems, p.zmin > 0, "process.zmin must be > 0 (productivity), got $(p.zmin)")
end
function validate!(problems, p::LogOrnsteinUhlenbeck)
    check!(problems, p.θ > 0, "process.θ must be > 0"); check!(problems, p.σ > 0, "process.σ must be > 0")
    check!(problems, p.nz >= 2, "process.nz must be ≥ 2")
end
function validate!(problems, p::Rouwenhorst)
    check!(problems, p.n >= 2, "process.n must be ≥ 2")
    check!(problems, abs(p.ar1_persistence) < 1, "process.ar1_persistence must be in (-1, 1)")
    check!(problems, p.ar1_sd > 0, "process.ar1_sd must be > 0"); check!(problems, p.period > 0, "process.period must be > 0")
    check!(problems, p.conversion in (:linear, :log), "process.conversion must be :linear or :log")
end
function validate!(problems, p::MarkovChain)
    try validate_intensity_matrix(p.z, p.Λ) catch e; push!(problems, sprint(showerror, e)) end
    check!(problems, all(>(0), p.z), "process.z must be > 0 (productivity)")
end

# Economic domain rules. Each message states the reason, so a failing specification explains itself.
const NO_STATIONARY_DISTRIBUTION = "with r ≥ ρ households accumulate wealth without bound and there is no stationary " *
    "distribution (Aiyagari 1994, Fig. I: asset supply diverges as r → ρ; Achdou et al. 2022, Props. 2–3 assume r < ρ); " *
    "on a bounded grid the mass would pile up at amax, an artifact"

"""
    return_bound(H, c, wedge=0) -> Float64

Upper bound on the interest rate for a stationary (detrended) distribution: r - g - τ < ρ + (γ - 1)g,
i.e. r < ρ + γg + τ, with g the closure's growth rate and τ the wedge of a wealth tax. ρ when g = τ = 0.
With mortality the household discounts at ρ + hazard and earns r + annuity premium, so the individual
wealth growth rate becomes (r + premium - ρ - hazard)/γ (CRRA); the population distribution has a
finite mean when that rate is below the hazard (Blanchard 1985: the tail exponent is hazard divided by
the growth rate), so the bound rises by hazard - premium + γ·hazard. For a non-homothetic utility only
the first term is added (a conservative bound).
"""
return_bound(H, c, wedge=0.0) = H.ρ + (growth_rate(c) == 0 ? 0.0 : growth_curvature(H.utility) * growth_rate(c)) + wedge +
    mortality_bound(H)
function mortality_bound(H)
    η = hazard(H.mortality); η == 0 && return 0.0
    γ = try growth_curvature(H.utility) catch; 0.0 end
    return η - annuity_premium(H.mortality) + γ * η
end
growth_rate(c::AbstractClosure) = hasfield(typeof(c), :growth) ? c.growth : 0.0
_bound_text(H, c, wedge) = mortality_bound(H) != 0 ? "ρ$(growth_rate(c) == 0 ? "" : " + γg")$(wedge == 0 ? "" : " + τ") + (1 + γ)·hazard - annuity premium = $(return_bound(H, c, wedge)) (with mortality the population distribution has a finite mean below this return)" :
    growth_rate(c) == 0 ? (wedge == 0 ? "household.ρ = $(H.ρ)" : "household.ρ + τ = $(H.ρ + wedge)") :
    "ρ + γg$(wedge == 0 ? "" : " + τ") = $(return_bound(H, c, wedge)) (growth g = $(growth_rate(c)): the return net of growth, r - g, must stay below ρ + (γ - 1)g)"

function _validate_growth!(problems, c, H)
    g = growth_rate(c); g == 0 && return
    check!(problems, isfinite(g) && g > -H.ρ, "closure.growth must be finite and > -ρ, got $g")
    ok = try growth_curvature(H.utility); true catch; false end
    check!(problems, ok, "closure.growth = $g ≠ 0 needs a CRRA utility (or a payoff built on one): only homothetic preferences have a balanced growth path")
end

validate!(problems, c::OpenEconomy, H) = begin
    check!(problems, c.w > 0, "closure.w must be > 0")
    _validate_growth!(problems, c, H)
    ok = try return_bound(H, c); true catch; false end
    ok && check!(problems, c.r < return_bound(H, c), "closure.r = $(c.r) must be < $(_bound_text(H, c, 0.0)): " * NO_STATIONARY_DISTRIBUTION)
end
function validate!(problems, c::ClosedEconomy, H)
    T = c.technology
    if T isa CobbDouglas
        check!(problems, 0 < T.α < 1, "technology.α must be in (0, 1)")
        check!(problems, T.δ >= 0, "technology.δ must be ≥ 0"); check!(problems, T.tfp > 0, "technology.tfp must be > 0")
    end
    if T isa CES
        check!(problems, 0 < T.α < 1, "technology.α must be in (0, 1)")
        check!(problems, T.δ >= 0, "technology.δ must be ≥ 0"); check!(problems, T.tfp > 0, "technology.tfp must be > 0")
        check!(problems, T.ε > 0, "technology.ε (elasticity of substitution) must be > 0")
    end
    check!(problems, c.labor isa Symbol ? c.labor == :stationary_mean : c.labor > 0, "closure.labor must be > 0 or :stationary_mean")
    _validate_growth!(problems, c, H)
end
validate!(problems, c::BondEconomy, H) = (check!(problems, c.w > 0, "closure.w must be > 0"); _validate_growth!(problems, c, H))

function validate!(problems, a::Union{ImplicitHJB,ExplicitHJB,HowardHJB})
    a isa Union{ImplicitHJB,HowardHJB} && check!(problems, a.Δ > 0, "hjb.Δ must be > 0")
    a isa HowardHJB && check!(problems, a.warmup >= 0, "hjb.warmup must be ≥ 0")
    a isa ExplicitHJB && check!(problems, 0 < a.cfl <= 1, "hjb.cfl must be in (0, 1]")
    check!(problems, a.maxit >= 1, "hjb.maxit must be ≥ 1"); check!(problems, a.tol > 0, "hjb.tol must be > 0")
end
validate!(problems, a::TimeSteppingKFE) = (check!(problems, a.dt > 0, "kfe.dt must be > 0"); check!(problems, a.tol > 0, "kfe.tol must be > 0"))

"""Checks of the equilibrium algorithm; `wedge` is the reduction of the return on wealth at the top
by a policy (a wealth tax τ: the bound on the bracket is then r_max - τ < ρ)."""
function validate_equilibrium!(problems, a::BisectionR, c, H, wedge=0.0)
    validate!(problems, a, c)
    c isa OpenEconomy && return
    ok = try return_bound(H, c, wedge); true catch; false end
    ok || return                                    # reported by the closure check
    check!(problems, a.rmax < return_bound(H, c, wedge), "equilibrium.rmax = $(a.rmax) must be < $(_bound_text(H, c, wedge))" *
           (wedge == 0 ? "" : " (the return of the wealthy, net of the wealth tax τ = $wedge)") * ": " * NO_STATIONARY_DISTRIBUTION)
end
validate_equilibrium!(problems, a::AbstractEquilibrium, c, H, wedge=0.0) = validate!(problems, a, c)
validate!(problems, a::BisectionR, c, H) = validate_equilibrium!(problems, a, c, H)

function validate!(problems, a::BisectionR, c)
    check!(problems, a.rmin < a.rmax, "equilibrium: rmin < rmax required")
    check!(problems, a.rmin <= a.r0 <= a.rmax, "equilibrium.r0 must lie in [rmin, rmax]")
    c isa ClosedEconomy && c.technology isa Union{CobbDouglas,CES} &&
        check!(problems, a.rmin > -c.technology.δ, "equilibrium.rmin must be > -δ (capital demand undefined below)")
    c isa OpenEconomy && push!(problems, "BisectionR needs a market-clearing closure (ClosedEconomy, BondEconomy); use PartialEquilibrium for OpenEconomy")
end
function validate!(problems, a::RelaxationK, c)
    check!(problems, 0 <= a.relax < 1, "equilibrium.relax must be in [0, 1)"); check!(problems, a.K0 > 0, "equilibrium.K0 must be > 0")
    c isa ClosedEconomy || push!(problems, "RelaxationK needs a ClosedEconomy")
end
validate!(problems, a::PartialEquilibrium, c) =
    c isa OpenEconomy || push!(problems, "PartialEquilibrium needs an OpenEconomy (prices given)")

# ---------------------------------------------------------------------------------------------
# Natural borrowing limit over the interest rates the solver may visit (a warning, not an error:
# the bisection may never reach the offending rates; if it does, `upwind` stops with a DomainError).
# At interest rate r the limit is  a_min > -w(r)·z_min / r  (income must stay positive at a_min).
# ---------------------------------------------------------------------------------------------
function warn_natural_borrowing_limit(sim)
    m = sim.model; c = m.closure; e = sim.equilibrium
    m.grid.amin >= 0 && return nothing
    zmin = try minimum(discretize(m.process).z) catch; return nothing end
    rs = if c isa OpenEconomy
        [c.r]
    elseif e isa BisectionR
        collect(range(max(e.rmin, 1e-6), e.rmax, length=200))
    else
        return nothing
    end
    L = try labor_supply(m, StateSpace(m)) catch; return nothing end
    bad = Float64[]
    for r in rs
        r > 0 || continue
        w = c isa OpenEconomy ? c.w : prices_at_interest_rate(c, r, L).w
        m.grid.amin <= -w * zmin / r && push!(bad, r)
    end
    isempty(bad) || @warn @sprintf("Simulations fail for interest rates r ∈ [%.5g, %.5g]: there a_min = %.4g is at or below the natural borrowing limit -w(r)·z_min/r, so income at a_min is not positive (the solver stops with a DomainError if it visits these rates)",
                                   minimum(bad), maximum(bad), m.grid.amin)
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Dynamics experiments (called by every solve_transition method)
# ---------------------------------------------------------------------------------------------
"""
    validate_transition(sim, alg)

Check a transition algorithm and its compatibility with the model; throw an `ArgumentError` listing
all problems found.
"""
function validate_transition(sim, alg)
    problems = String[]
    validate_transition!(problems, sim, alg)
    isempty(problems) || throw(ArgumentError("Invalid transition $(nameof(typeof(alg))) for '$(sim.name)':\n  - " * join(problems, "\n  - ")))
    return nothing
end

function validate_horizon!(problems, alg)
    check!(problems, alg.T > 0, "transition.T (horizon, years) must be > 0, got $(alg.T)")
    check!(problems, alg.nt >= 2, "transition.nt must be ≥ 2, got $(alg.nt)")
    check!(problems, alg.maxit >= 1, "transition.maxit must be ≥ 1"); check!(problems, alg.tol > 0, "transition.tol must be > 0")
end
validate_update!(problems, u::ConstantRelaxation) =
    check!(problems, 0 < u.relax <= 1, "update.relax must be in (0, 1] (weight of the new capital path), got $(u.relax)")
validate_update!(problems, u::DecayingRelaxation) =
    (check!(problems, u.ξ0 > 0, "update.ξ0 must be > 0"); check!(problems, u.ξ_decay >= 0, "update.ξ_decay must be ≥ 0"))
validate_update!(problems, u::ExcessDemandUpdate) =
    (check!(problems, u.ξ0 > 0, "update.ξ0 must be > 0"); check!(problems, u.ξ_decay >= 0, "update.ξ_decay must be ≥ 0"))

function validate_transition!(problems, sim, alg::InitialDistributionTransition)
    validate_horizon!(problems, alg); validate_update!(problems, alg.update)
    ic = alg.initial_condition
    ic isa ScaledWealth && check!(problems, 0 < ic.fraction <= 1, "initial_condition.fraction must be in (0, 1] (wealth is moved toward the borrowing limit), got $(ic.fraction)")
    ic isa CompressedWealth && check!(problems, 0 <= ic.factor <= 1, "initial_condition.factor must be in [0, 1], got $(ic.factor)")
    c = sim.model.closure
    c isa BondEconomy && ic isa ScaledWealth &&
        push!(problems, "ScaledWealth changes aggregate wealth, but bonds are in zero net supply in a BondEconomy: use CompressedWealth")
    c isa BondEconomy && !(alg.update isa ExcessDemandUpdate) && push!(problems, "a BondEconomy transition iterates on r(t): use update = ExcessDemandUpdate")
    c isa ClosedEconomy && alg.update isa ExcessDemandUpdate && push!(problems, "a ClosedEconomy transition iterates on the capital path: use ConstantRelaxation or DecayingRelaxation")
end
function validate_transition!(problems, sim, alg::MITShock)
    validate_horizon!(problems, alg); validate_update!(problems, alg.update)
    sim.model.closure isa ClosedEconomy || push!(problems, "MITShock (a TFP shock) needs a ClosedEconomy")
    check!(problems, alg.shock.tfp_jump > -1, "shock.tfp_jump must be > -1 (TFP stays positive)")
    check!(problems, alg.shock.persistence > 0, "shock.persistence must be > 0 (the shock fades out)")
end
function validate_transition!(problems, sim, alg::SteadyStateTransition)
    validate_horizon!(problems, alg); validate_update!(problems, alg.update)
    sim.model.closure isa BondEconomy || push!(problems, "SteadyStateTransition is implemented for a BondEconomy")
    alg.update isa ExcessDemandUpdate || push!(problems, "SteadyStateTransition iterates on r(t): use update = ExcessDemandUpdate")
end
validate_transition!(problems, sim, alg) = nothing
