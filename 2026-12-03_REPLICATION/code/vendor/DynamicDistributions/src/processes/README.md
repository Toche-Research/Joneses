# src/processes/

The income processes, one file per process type. `processes.jl` is the master file and
`processes_common.jl` holds the interface that a process must satisfy, chiefly `discretize` and
`stationary_distribution`. `process_markov.jl` holds the finite Markov chain and the two-state
Poisson process, `process_rouwenhorst.jl` the Rouwenhorst discretization of an AR(1),
`process_ou.jl` and `process_log_ou.jl` the Ornstein-Uhlenbeck process in levels and in logs, and
`process_growth.jl` how the process depends on the trend growth rate.

Every process discretizes to a proper intensity matrix, which `src/validators/` checks.
