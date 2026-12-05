# The consumption-rank model (tex/main-appendix-consumption-rank-overview.tex; Appendix A §8, Appendix B §7):
# flow payoff U(c, F(c)), F = cross-sectional CDF of consumption, solved by an outer fixed point in F.
# The form of U (rank_payoff.jl) is a swappable ingredient; the default is u(c) + ωκ·F(c). Master file: one include line per component.

include("rank_cdf.jl")
include("rank_payoff.jl")
include("rank_utility.jl")
include("rank_mixing.jl")
include("rank_equilibrium.jl")
include("rank_entropic.jl")
include("rank_preferences.jl")
