# code/crra

The isoelastic economy: utility u(c/C^θ) with risk aversion γ, two-state income risk, a borrowing limit at zero, Cobb-Douglas technology and labor-augmenting growth g. Steady states, wealth distributions, transitions, and the data's regressions run on model panels. Julia scripts are run from this folder with `julia --project=.. <script> <arguments>`; with no argument they use the settings of the published run. The run order and the time of each step are in the top-level `README.md`.

The two calibrations are named `moll` (income 1 or 2, spells of three years; the baseline) and `joneses` (income plus or minus one sixth of the mean, spells of ten years). Run tags spell the preferences as `<gamma>-<theta>`, for instance `4-0.5`, and file names carry the settings that produced them: `na` the number of asset points, `T` the horizon in years, `dt` the time step.

## Risk aversions 1 to 10 and the boundary (Figure 3, Appendix A.2)

`crra_gamma_sweep.jl moll` and `joneses` solve 90 steady states each (γ = 1 to 10, θ = 0, 1/2, 1, g = 0, 2%, 4%); `crra_boundary.jl` finds, for ten risk aversions, the weight θ* at which the steady-state slope between g = 0 and 4% is zero (regula falsi on θ); `crra_gamma_zero.jl` finds the risk aversion at which that slope is zero under absolute consumption. `make_boundary_figure.py` then writes `../out/figures/fig_crra_boundary.pdf` and `../out/macros/boundary_numbers.tex`, and stops if a steady state did not converge. `relative_crra.jl` defines the utility and its scale; `steady_state_common.jl` solves one steady state.

At risk aversions above 6 the value function near the borrowing limit reaches about 10^12, its rounding exceeds the solver's absolute tolerance (10^-6), and the value-function iteration cannot meet its stopping test. The scripts then divide utility by S = 0.2^(1-γ)/((γ-1)ρ), which changes no choice, price or distribution, and use a time step of 10^2 instead of 10^3 in that iteration (10 if a solve fails at 10^2; no solve needed it). The vendored solver is unchanged. At risk aversions up to 6 the settings are those of `crra_sweep.jl`, and the results at γ = 2 and 4 are those of Table 3. The steady states for γ > 6 agree with those of a run that used a relative stopping test instead of the scale (largest difference 10^-6 in r).

## News about trend growth (Table J.1, Figures J.1 and J.2 of the working paper)

`crra_transition_trend_linear.jl 0.0625 200 <case> default`, for each case `2:0 2:0.5 2:1 4:0 4:0.5 4:1` (one case per process on a machine with 8 GB), after `crra_transition_linear.jl` and `crra_transition_reference_linear.jl` have written the level-news files; then `python3 make_trend_lp.py 50 1000` (`--tables` rebuilds the macros, table and figures from the stored csv files) and `python3 make_trend_lp.py --profile 300`, which fixes the decay rate of the trend news at each grid value from 0.1 to 0.5, refits the other two parameters and writes `out/data/linear/trend_lambda_profile.csv` and the macros `\trendProf...`. The commands of the published run are in `out/linear/run_linear_news.sh` and `out/linear/run_trend_linear_by_case.sh`.

## What is not shipped

The response files `out/linear/F_*.bin` written by the three `*_linear.jl` scripts are large binary intermediates and are not shipped; the scripts that read them say so in their headers.
