"""
    DynamicDistributions

Heterogeneous-agent models in continuous time (Achdou, Han, Lasry, Lions & Moll 2022).
Model ingredients and solution algorithms are separate, swappable types; each directory of src/
holds one kind of component, one file per variant, and a master file listing them:

| Directory            | Content (master file)                                                |
|----------------------|----------------------------------------------------------------------|
| `types.jl`           | abstract type of every swappable component                           |
| `utils/`             | helpers, symbol descriptions, serialization, logging (`utils.jl`)    |
| `processes/`         | income processes: Markov, Rouwenhorst, OU, log-OU (`processes.jl`)   |
| `grids/`             | asset grids: uniform, power; the (a, z) state space (`grids.jl`)     |
| `model.jl`           | Household, Model, Prices                                             |
| `functions/`         | utility, production, income, aggregation (`functions.jl`)            |
| `equations/`         | economy types: open, closed, bond (`equations.jl`)                   |
| `simulation.jl`      | Simulation = model + one algorithm per step                          |
| `solvers/`           | upwind/, hjb/, kfe/, equilibrium/, transition/ (`solvers.jl`)        |
| `validators/`        | all checks (`validators.jl`)                                         |
| `analysis/`          | inequality, distributions, aggregates (`analysis.jl`)                |
| `policies/`          | redistribution policies, one directory per scheme (`policies.jl`)    |
| `plotting/`          | figures (`plotting.jl`)                                              |
| `output/`            | configuration report, full backup of a run (`output.jl`)            |
| `parameters/`        | one file per model, registry (`parameters.jl`)                       |
"""
module DynamicDistributions

using LinearAlgebra, SparseArrays, Statistics, Printf, Dates, TOML, Logging, Random
using CSV, DataFrames, Plots, InteractiveUtils

include("types.jl")
include("utils/utils.jl")
include("processes/processes.jl")
include("grids/grids.jl")
include("mortality.jl")
include("model.jl")
include("functions/functions.jl")
include("equations/equations.jl")
include("simulation.jl")
include("solvers/solvers.jl")
include("validators/validators.jl")
include("analysis/analysis.jl")
include("policies/policies.jl")
include("rank/rank.jl")
include("portfolio/portfolio.jl")
include("plotting/plotting.jl")
include("output/output.jl")
include("parameters/parameters.jl")

export CRRA, CARA, u, uprime, uprime_inv
export Power, QuasiLinear, LinearHybrid, CESHybrid, uprime2, relative_risk_aversion
export CobbDouglas, CES, interest_rate, wage, capital_demand, output
export MarkovChain, TwoStateMarkov, Rouwenhorst, OrnsteinUhlenbeck, LogOrnsteinUhlenbeck, discretize, stationary_distribution
export UniformGrid, PowerGrid, StateSpace, Household, Model, Prices
export NoMortality, PerpetualYouth, hazard, annuity_premium, newborn_mass, population_generator
export OpenEconomy, ClosedEconomy, BondEconomy
export upwind, generator, income
export ImplicitHJB, ExplicitHJB, HowardHJB, solve_hjb
export FixedRowKFE, TimeSteppingKFE, solve_kfe
export PartialEquilibrium, BisectionR, RelaxationK, solve_equilibrium, SteadyState
export Simulation, solve_steady_state, validate_simulation
export summary_statistics, gini, lorenz, weighted_quantile
export inequality_measures, theil, mean_log_deviation, generalized_entropy, atkinson, kolm, palma, coefficient_of_variation, variance_of_logs, quantile_ratio
export to_dict, from_dict, with_overrides
export simulation_spec, available_specs, transition_spec, spec_description, register_spec!, no_dynamics_reason
export transition_statistics, steady_state_statistics, plot_transition, plot_steady_state, transition_label
export ScaledWealth, CompressedWealth, InitialDistributionTransition
export TFPShock, ConstantRelaxation, DecayingRelaxation, ExcessDemandUpdate, MITShock, SteadyStateTransition, solve_transition, TransitionPath
export run_simulation, compare_runs, compare_policy_runs, FIELD_DESCRIPTIONS
export NoPolicy, LinearLaborCompression, LogLinearLaborCompression, OneTimeWealthLevy, OneTimeIncomeStateTransfer, PermanentWealthTax
export RegimeChange, NoRegimeChange, SameProcess, PolicyTransition, PolicyResults, AutomaticUpdate, apply_once, wealth_map, budget, revenue, describe, available_policies, policy_experiment
export solve_portfolio_rank_open, solve_portfolio_wealth_rank_open, wealth_rank, RiskyAsset, merton_share, portfolio_choice, solve_portfolio_hjb, solve_portfolio_open, PortfolioSolution, survival, local_exponent, hill, inverted_pareto, pareto_distance, best_pareto_tail, tail_statistics, GrowthDispersion, process_at_growth, spread_factor, churn_factor, drift_income, discount_rate, with_growth, return_bound, growth_rate, pretax_income, with_budget, quantile_interpolated, bottom_share, pareto_tail, constrained_share, half_life, distribution_shape, top_share
export RankPreferences, calibrate_preferences, payoff
export AdditiveRank, MultiplicativeRank, GeneralRank, rank_payoff, rank_payoff_c, rank_payoff_F, cell_maximizer
export state_ranks, quantile_weights, BackwardSolver, transition_matrix, shorrocks, rank_correlation, corner_probabilities, mobility_summary, simulate_panel, rank_paths, panel_mobility, NullUtility, EntropicUtility, entropic_cdf, gibbs_distribution, entropic_temperature, solve_pure_rank_equilibrium, ConsumptionCDF, consumption_cdf, RankUtility, RelaxedRankUtility, concave_envelope, consumption_gaps, RankSettings, RankSolution, solve_rank_equilibrium, solve_rank_bond_equilibrium, rank_scale

end # module
