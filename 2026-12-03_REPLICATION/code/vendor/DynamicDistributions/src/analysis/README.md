# src/analysis/

Analysis of solved models. `analysis.jl` is the master file. `analyze_inequality.jl` holds the
inequality measures of a distribution given by values and probability masses (Gini, Lorenz, Theil,
Atkinson, top shares and the rest); `analyze_distribution_shape.jl` the shape measures (interpolated
quantiles, quantile ratios, top and bottom shares, the upper tail, the mass at the borrowing limit,
the speed of return to the steady state); `analyze_distributions.jl` the distributions of wealth,
income, labor income and consumption on the grid; `analyze_aggregates.jl` the aggregates and
summaries of a steady state; `analyze_transition.jl` the statistics along a transition path;
`analyze_policy.jl` those of a redistribution experiment; and `analyze_tail.jl` the tools that
compare an upper tail with a Pareto tail.

Everything is computed from the solved model and its grid masses. `mobility/` holds the mobility
measures.
