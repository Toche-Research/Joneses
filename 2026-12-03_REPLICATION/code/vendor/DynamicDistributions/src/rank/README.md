# src/rank/

The consumption-rank model: the flow payoff is utility plus a weight times the rank of the
household's consumption in the equilibrium cross-sectional CDF of consumption, solved by an outer
fixed point in that CDF. `rank.jl` is the master file.

`rank_cdf.jl` holds `ConsumptionCDF`, the CDF on a fixed grid computed from the consumption and mass
of each state; `rank_utility.jl` the payoff itself and its concave envelope; `rank_mixing.jl` the
relaxed controls that mix between the end points of a linear segment of that envelope;
`rank_equilibrium.jl` the outer fixed point, nested inside a bisection on the interest rate in a bond
economy; `rank_entropic.jl` the entropic (logit) consumption choice used where the payoff is not
concave, with a fictitious-play outer loop; and `rank_preferences.jl` the `RankPreferences` wrapper
that makes rank an ordinary household preference, so every economy and algorithm of the package can
use it.

The model is described in `tex/main-appendix-consumption-rank-overview.tex`, with the equations in
`tex/models/08_rank_utility.tex` and the algorithms in `tex/algorithms/07_rank_utility.tex`.
