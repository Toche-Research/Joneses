# src/parameters/

The registry of named specifications. `parameters.jl` defines `register_spec!` and the registry
itself, and lists one `include` line per model file. Each `parameters_<model>.jl` registers one or
more named specifications: `parameters_achdou22_closed.jl`, `parameters_achdou22_open.jl`,
`parameters_aiyagari94.jl`, `parameters_aiyagari_poisson.jl`, `parameters_huggett_bond.jl`,
`parameters_huggett_open.jl` and `parameters_rank.jl`.

A specification is a `Simulation` together with its dynamics experiment; a model with no
well-defined transition must state a reason instead, which is then written to the log, to
`configuration.txt` and to the run's `plots/README.md`. The source of each calibration is quoted in
the header of its file, and the test suite checks that the registered values match it.
