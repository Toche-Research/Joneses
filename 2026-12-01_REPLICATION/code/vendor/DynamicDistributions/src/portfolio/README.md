# src/portfolio/

Portfolio choice. Besides consumption a household chooses a non-negative amount held in a risky
asset with an expected excess return and a volatility, the risk being idiosyncratic and independent
across households, and holds the rest in the safe asset. `portfolio.jl` defines `RiskyAsset`, the
Merton share, the first-order condition in terms of absolute risk tolerance, and the solvers for the
open economy; the diffusion term is discretized by central second differences and consumption by the
package's own upwind scheme.

`portfolio_rank.jl` adds consumption rank and wealth rank to that problem: the fixed point in the
consumption CDF of `src/rank/` with the portfolio HJB as the household block. The model is described
in `tex/models/08c_portfolio.tex`.
