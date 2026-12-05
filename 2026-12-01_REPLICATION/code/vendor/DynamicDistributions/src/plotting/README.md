# src/plotting/

The figures. `plotting.jl` is the master file. `save_figure.jl` saves a figure with room above its
titles, and is used both by the package and by every script that writes a figure.
`plots_steady_state.jl` holds the figures saved with every run, `plots_transition.jl` the dynamics
figure set, and `plots_policy.jl` the additional figures of a redistribution experiment.

Every value plotted is computed from the solved model or path by the corresponding file in
`src/analysis/`; there is no placeholder data. Plots.jl with the GR backend is used throughout, which
needs `GKSwstype=100` when running headless.
