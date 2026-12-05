# src/solvers/kfe/

The stationary Kolmogorov forward (Fokker-Planck) solvers, which find the probability mass per state
that the transpose of the generator annihilates, and normalize it to a density. `kfe_common.jl`
holds the conversion between mass and density and the helpers shared by the variants.

`kfe_fixed_row.jl` is `FixedRowKFE`, Moll's method: one equation of the system is replaced by a
normalization that pins the scale. `kfe_time_stepping.jl` is `TimeSteppingKFE`, implicit time
stepping from the uniform distribution to the fixed point. The two must agree, which the test suite
checks.
