# Mobility: how households move through the distribution (ranks of wealth or consumption) over time.
# Master file: one include line per component, so that components can be added or dropped.
#   mobility_ranks.jl  ranks of states and their split into quantile groups
#   mobility_exact.jl  exact measures from the generator A (no simulation): quantile transition matrices,
#                      the Shorrocks index, the rank-rank correlation and its decay
#   mobility_panel.jl  Monte Carlo panel of individual households: rank paths, crossings, overtaking
include("mobility_ranks.jl")
include("mobility_exact.jl")
include("mobility_panel.jl")
