# src/solvers/upwind/

The two pieces of discretization that every other algorithm depends on, each with a single
implementation so that the algorithm variants cannot drift apart.

`upwind.jl` holds the upwind consumption and savings choice with state constraints at both ends of
the asset grid: a forward difference where the forward drift is positive, a backward difference where
the backward drift is negative, and consumption equal to income where the drift is zero.
`generator.jl` builds the generator matrix of the joint process of wealth and income from those
drifts and the income intensity matrix. The reference is the numerical appendix of Achdou, Han,
Lasry, Lions and Moll (2022).
