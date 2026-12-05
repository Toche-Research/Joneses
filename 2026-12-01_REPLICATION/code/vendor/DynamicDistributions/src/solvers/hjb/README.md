# src/solvers/hjb/

The stationary Hamilton-Jacobi-Bellman solvers. `hjb_common.jl` holds the `HJBSolution` type and the
helpers shared by the variants. `hjb_implicit.jl` is `ImplicitHJB`, the implicit upwind scheme of
Moll's codes, which is the one normally used. `hjb_explicit.jl` is `ExplicitHJB`, explicit time
stepping with a CFL-limited step: slow, and kept as an independent check of the implicit scheme.
`hjb_howard.jl` is `HowardHJB`, policy iteration with exact policy evaluation (the implicit scheme with
an infinite step, one Newton step per iteration), with optional warm-up iterations of the implicit scheme.

All call the single upwind implementation in `src/solvers/upwind/`, and all report whether they
converged; `strict` turns a failure to converge into an error rather than a warning.
