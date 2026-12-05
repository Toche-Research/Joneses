# src/functions/

The economic functions of the model. `functions.jl` is the master file.
`utility_functions.jl` holds the utility specifications and their derivatives and inverses (CRRA,
CARA and the hybrid forms); `production_functions.jl` the production functions with the prices and
capital demand they imply (Cobb-Douglas, CES); `income_functions.jl` the income of a state; and
`aggregation.jl` the aggregation of individual quantities over the distribution.
