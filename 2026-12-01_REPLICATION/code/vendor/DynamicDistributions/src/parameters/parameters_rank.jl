# The benchmark economies with consumption rank: the household of the base spec with the payoff
# u(c) + ωκF(c) (src/rank/rank_preferences.jl); κ, the kernel scale and the grid of F are fixed by the
# base spec's stationary equilibrium (ω = 0). Change ω with model.household.utility.ω=<value>.

_with_rank(base_name, name; ω=0.05) = (s = simulation_spec(base_name);
    Simulation(name, spec_description(name),
               Model(Household(RankPreferences(base=s.model.household.utility, ω=ω), s.model.household.ρ),
                     s.model.process, s.model.grid, s.model.closure),
               s.hjb, s.kfe, s.equilibrium))

register_spec!("aiyagari_poisson_rank";
    description = "aiyagari_poisson with consumption rank: payoff u(c) + ωκF(c), ω = 0.05 (κ, grid and smoothing from aiyagari_poisson).",
    build = () -> _with_rank("aiyagari_poisson", "aiyagari_poisson_rank"),
    dynamics = () -> transition_spec("aiyagari_poisson"))

register_spec!("huggett_open_rank";
    description = "huggett_open_two_state with consumption rank: payoff u(c) + ωκF(c), ω = 0.05 (κ, grid and smoothing from huggett_open_two_state).",
    build = () -> _with_rank("huggett_open_two_state", "huggett_open_rank"),
    dynamics = () -> transition_spec("huggett_open_two_state"))

register_spec!("huggett_bond_rank";
    description = "huggett_bond with consumption rank: payoff u(c) + ωκF(c), ω = 0.05 (κ, grid and smoothing from huggett_bond).",
    build = () -> _with_rank("huggett_bond", "huggett_bond_rank"),
    dynamics = () -> transition_spec("huggett_bond"))
