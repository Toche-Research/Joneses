# Asset grids, one file per grid type (interface: asset_nodes(g), quadrature_weights(g, a, daf, dab)),
# and the joint (a, z) state space. Add a grid type: create grid_<name>.jl and add one include line here.

include("grid_uniform.jl")
include("grid_power.jl")
include("state_space.jl")
