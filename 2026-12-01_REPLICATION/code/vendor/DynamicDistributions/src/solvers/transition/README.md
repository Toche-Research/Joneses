# src/solvers/transition/

The transition dynamics. `transition_common.jl` holds the abstract transition type and the
`TransitionPath` result. `transition_shocks.jl` holds the aggregate shocks that drive a transition,
and `transition_path_updates.jl` the swappable rules that update a guessed price or capital path
between iterations.

Three experiments are implemented. `transition_mit_shock.jl` is `MITShock`, the transition after an
unanticipated aggregate shock in a closed economy: guess a capital path, take prices from it, solve
the HJB backward from the terminal value function, run the KFE forward from the steady-state
distribution, and update the path until asset supply matches it. `transition_steady_state.jl` is
`SteadyStateTransition`, an unanticipated permanent change that moves the economy between two steady
states. `transition_initial_distribution.jl` is `InitialDistributionTransition`, a return to the
steady state from a non-stationary initial distribution, with the initial conditions `ScaledWealth`
and `CompressedWealth`.
