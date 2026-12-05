# code/cara

The economy with exponential utility of relative consumption, u(c/C) = −exp(−η c/C)/η, two-state income risk and labor-augmenting growth (Appendix A.5 and Appendix G of the working paper). Julia scripts are run from this folder with `julia --project=.. <script> <arguments>`.

| Script | What it does |
|---|---|
| `cara_constrained.jl` | the economy with a borrowing limit, in general equilibrium, against trend growth (writes `out/data/cara_constrained.csv`) |
| `cara_wealth_distribution.jl 80 4000 0` | the stationary wealth distribution against trend growth |
| `make_rg_tables.py` | Figure 6 and Tables G.1 and G.3 of the working paper |
| `bgp_one_sweep.jl` | run from `code/` with `julia cara/bgp_one_sweep.jl`: counts the balanced growth paths over a grid of parameters and records whether the two conditions of the lemma on uniqueness hold, which shows that they are sufficient and not necessary (writes `../out/bgp_one_sweep.csv`) |
| `checks_weil_hybrid.py`, `check_weil_limits.py`, `check_weil_constrained.py`, `check_saving_rates.py` | checks of the closed form under recursive preferences, with and without a borrowing limit, and of the accounting of saving rates across wealth |

`cara_constrained.jl` computes, beside the economy without a limit (the closed form), the borrowing limits of 5 and 10 times average consumption; `make_rg_tables.py` uses the closed form and the wealth distribution.
