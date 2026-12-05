# src/

The source of the `DynamicDistributions` Julia package. `DynamicDistributions.jl` is the module file:
it lists the includes in dependency order and the exported names, and its docstring is the table of
what each directory holds. `types.jl` declares the abstract type of every swappable component,
`model.jl` the `Household`, `Model` and `Prices` types, `mortality.jl` the mortality ingredient of a
household (`NoMortality`, or a perpetual-youth death hazard with or without annuities), and
`simulation.jl` the `Simulation` type (a model plus one algorithm per solution step).

Every other directory holds one kind of component, one file per variant, and a master file of the
same name as the directory that lists the variants with one `include` line each. Adding a variant
means adding its file and one line to that master file; nothing else changes.
