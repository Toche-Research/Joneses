# src/solvers/

The solution algorithms, one directory per step of the solution and one file per algorithm within it.
`solvers.jl` is the master file and lists every algorithm file in dependency order.

`upwind/` holds the upwind scheme and the generator matrix, which every other algorithm calls;
`hjb/` the stationary Hamilton-Jacobi-Bellman solvers; `kfe/` the stationary Kolmogorov forward
solvers; `equilibrium/` the stationary equilibrium, from the household block up to market clearing;
and `transition/` the transition dynamics. Adding or retiring an algorithm means adding or removing
its file and its `include` line.
