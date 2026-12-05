# src/grids/

The asset grids and the joint state space. `grids.jl` is the master file. `grid_uniform.jl` and
`grid_power.jl` define the two grid types; the interface a grid must satisfy is `asset_nodes` and
`quadrature_weights`. `state_space.jl` builds the joint (a, z) state space from a grid and a
discretized income process, and holds the spacings and quadrature weights that the upwind scheme and
the distribution solvers use.
