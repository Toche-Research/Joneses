# src/validators/

Every check the package makes, in one place; the solvers only call them. `validators.jl` is the
master file. `validate_process.jl` checks a discretized income process, `validate_generator.jl` the
generator matrix, `validate_borrowing_limit.jl` that the borrowing limit is above the natural limit,
`validate_distribution.jl` a stationary distribution, `validate_convergence.jl` that an iteration
converged, and `validate_parameters.jl` the admissible parameter values of a specification and of a
dynamics experiment.

Each rule states its reason in its error message, so an inadmissible parameter value is rejected
before solving rather than producing a silent result. The tests in `test/parameter_domains/` check
that each rule fires, with its reason.
