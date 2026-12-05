# Abstract types of every swappable component. A new variant of a component is a struct that
# subtypes one of these and implements the component's interface (documented in its directory).

abstract type AbstractUtility end         # functions/utility_functions.jl:   u, uprime, uprime_inv
abstract type AbstractMortality end       # mortality.jl: hazard, annuity_premium, newborn_mass, population_generator
abstract type AbstractRankPayoff end      # rank/rank_payoff.jl: the form U(c, F): rank_payoff, rank_payoff_c, rank_payoff_F, cell_maximizer
abstract type AbstractTechnology end      # functions/production_functions.jl: output, interest_rate, wage, capital_demand
abstract type AbstractIncomeProcess end   # processes/:  discretize(p) -> DiscretizedProcess
abstract type AbstractAssetGrid end       # grids/:      asset_nodes(g), quadrature rule
abstract type AbstractClosure end         # equations/:  how prices are determined
abstract type AbstractHJBSolver end       # solvers/hjb/:         solve_hjb(S, H, p, alg; V0)
abstract type AbstractKFESolver end       # solvers/kfe/:         solve_kfe(S, A, alg)
abstract type AbstractEquilibrium end     # solvers/equilibrium/: solve_equilibrium(model, hjb, kfe, alg)
abstract type AbstractTransition end      # solvers/transition/:  solve_transition(sim, ss, alg)
abstract type AbstractShock end           # solvers/transition/transition_shocks.jl
abstract type AbstractPathUpdate end      # solvers/transition/transition_path_updates.jl
abstract type AbstractInitialCondition end # solvers/transition/transition_initial_distribution.jl
abstract type AbstractPolicy end          # policies/: redistribution policies (interface in policies/policy_interface.jl)
abstract type AbstractOneTimePolicy <: AbstractPolicy end    # acts once on the distribution at t = 0
abstract type AbstractBudgetPolicy <: AbstractPolicy end     # acts on the household budget while in force
abstract type AbstractBudget end          # a budget policy evaluated on a state space at a given transfer
