# Named policy experiments, for the command line (`run_simulation.jl <spec> --policy=<name>`). The
# horizon, number of periods and path update are those of the spec's own dynamics experiment (T = 200, 400
# periods if it has none). Any parameter can then be changed with transition.<path>=<value>, e.g.
# transition.budget_policy.τ=0.3 or transition.duration=10.

const POLICY_EXPERIMENTS = Dict{String,Tuple{String,Function}}(
    "labor_linear" => ("permanent linear labor-income compression, τ = 0.2 (two states: transfer from high to low income)",
                       () -> (onetime=NoPolicy(), budget_policy=LinearLaborCompression(τ=0.2))),
    "labor_loglinear" => ("permanent log-linear (progressive) labor-income compression, τ = 0.2",
                          () -> (onetime=NoPolicy(), budget_policy=LogLinearLaborCompression(τ=0.2))),
    "levy_all" => ("one-time levy of 50% of positive wealth, equal rebate",
                   () -> (onetime=OneTimeWealthLevy(τ=0.5, threshold_quantile=0.0), budget_policy=NoPolicy())),
    "levy_top10" => ("one-time levy of 50% of wealth above the 90th percentile, equal rebate",
                     () -> (onetime=OneTimeWealthLevy(τ=0.5, threshold_quantile=0.9), budget_policy=NoPolicy())),
    "transfer_income_states" => ("one-time transfer of 50% of positive wealth from high to low income states",
                                 () -> (onetime=OneTimeIncomeStateTransfer(φ=0.5), budget_policy=NoPolicy())),
    "wealth_tax" => ("permanent 1% wealth tax on positive wealth, equal rebate",
                     () -> (onetime=NoPolicy(), budget_policy=PermanentWealthTax(τ=0.01, exemption=0.0))),
)

"""Names and descriptions of the named policy experiments."""
available_policies() = sort([(k, v[1]) for (k, v) in POLICY_EXPERIMENTS])

"""
    policy_experiment(name, spec_name) -> PolicyTransition

The named policy experiment with the horizon of the spec's dynamics experiment.
"""
function policy_experiment(name::AbstractString, spec_name::AbstractString)
    haskey(POLICY_EXPERIMENTS, name) || error("unknown policy experiment '$name'; available: $(join(sort(collect(keys(POLICY_EXPERIMENTS))), ", "))")
    p = POLICY_EXPERIMENTS[name][2]()
    d = transition_spec(spec_name)
    T, nt, maxit, tol = d === nothing ? (200.0, 400, 300, 1e-5) :
                        (d.T, d.nt, hasfield(typeof(d), :maxit) ? d.maxit : 300, hasfield(typeof(d), :tol) ? d.tol : 1e-5)
    # the path update tuned for the spec's own experiment (e.g. the excess-demand weights of a bond economy)
    upd = d !== nothing && hasfield(typeof(d), :update) ? d.update : AutomaticUpdate()
    PolicyTransition(; onetime=p.onetime, budget_policy=p.budget_policy, T=T, nt=nt, maxit=maxit, tol=tol, update=upd)
end
