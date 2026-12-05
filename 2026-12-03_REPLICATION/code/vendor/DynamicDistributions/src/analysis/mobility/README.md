# src/analysis/mobility/

How households move through the distribution — the ranks of wealth or of consumption — over time.
`mobility.jl` is the master file. `mobility_ranks.jl` computes the ranks of states and their split
into quantile groups; `mobility_exact.jl` the measures taken directly from the generator A, with no
simulation (quantile transition matrices, the Shorrocks index, the rank-rank correlation and its
decay); `mobility_panel.jl` a Monte Carlo panel of individual households, giving rank paths,
crossings and overtaking.
