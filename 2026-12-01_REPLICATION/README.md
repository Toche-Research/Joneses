# Keeping Up with the Joneses, Income Risk, and the Growth-Saving Relation

Replication package for the paper of this title by Patrick Toche. It holds the code that produces every table, figure and computed number of the paper and of its working paper, the outputs of that code, and the working paper (`working_paper/joneses_growth_saving_wp.pdf`). The working paper contains the article, two tables that describe the data (Tables A.1 and A.2) and Appendices B to K, which give the further evidence and the details of the computations.

## The paper

The paper studies how risk aversion and relative consumption determine the response of saving to expected growth. Consumers care about their consumption relative to average consumption, with a weight θ, and have isoelastic utility with risk aversion γ; their income is risky and uninsurable, and they cannot borrow. On a balanced growth path the response of saving to growth depends on κ = θ + (1 − θ)γ, the inverse of the long-run elasticity of intertemporal substitution. In the baseline calibration, with risk aversion between 2 and 4, a one-point rise in trend growth raises the long-run saving rate by about 1.3 points under pure relative consumption (θ = 1), against a change of between +0.1 and −1.1 points under absolute consumption (θ = 0), where saving falls with growth once risk aversion exceeds about 2.1.

The code does four things:

1. It estimates the relation between growth and national saving in an international panel, 1950 to 2023 (Python).
2. It solves the model for its steady states and wealth distributions, by finite differences, with the solver DynamicDistributions (Julia).
3. It computes perfect-foresight transitions and first-order responses to news about growth, and runs the data's own regressions (local projections, five-year within-country regressions) on panels simulated from the model (Julia and Python).
4. It computes the closed-form economy with exponential utility (Julia, standard library only).

## Layout

```
README.md                 this file
MANIFEST.md               size and SHA-256 of every file
working_paper/            joneses_growth_saving_wp.pdf (70 pages)
code/
  empirics/               the panel, the regressions and the local projections (Python)
  crra/                   the isoelastic economy: steady states, wealth distribution, transitions (Julia and Python)
  cara/                   the exponential economy with a borrowing limit (Julia and Python)
  src/                    the closed-form exponential economy (Julia, standard library only)
  vendor/                 a copy of the solver DynamicDistributions (Julia)
  data/                   where the raw data go, with their sources and terms (data not shipped; see below)
  out/                    the tables, figures and macro files that the paper reads
  figstyle.py             the figure style shared by every Python figure script
  Project.toml, Manifest.toml   the Julia environment
  requirements.txt        the Python environment
  LICENSE, LICENSES.md    licences
```

Each of `empirics/`, `crra/` and `cara/` has its own `out/` folder with the intermediate results and the run logs of its scripts: machine-readable files (`.csv`, `.json`) under `out/data/`, logs and text reports in `out/`. The files that the paper reads are in `code/out/`: table bodies in `out/tables/`, figures in `out/figures/`, and in `out/macros/` the LaTeX macro files that define every computed number quoted in the text.

Every script begins with a header saying what it computes, what it reads, what it writes and how it is run. Some headers number figures, tables and appendices as in an earlier version of the paper; the tables at the end of this file give the current numbers.

## Data

No raw data are shipped. The three sources are listed in `code/data/README.md`, with the files the scripts read, how to download them (one `git clone` each, into `code/data/`), their citations and their terms of use:

| Source | What is taken from it |
|---|---|
| Global Macro Database, release 2025-01, with the World Development Indicators and the Jordà-Schularick-Taylor Macrohistory Database (release 6) that it aggregates | national saving, investment, the current account, real GDP per capita, interest rates, inflation, broad money, private credit, government balance, region |
| Penn World Table 10.01 | real GDP per capita at PPP, TFP growth, consumption shares, the return on capital |
| United Nations, World Population Prospects 2019 | population by age, for the dependency ratios |

The panels built from these sources are shipped: `code/empirics/out/data/panel.csv`, `panel_ext.csv` and `panel5_ext.csv`. Every script after the two panel builders reads only these, so every table and figure is reproduced without downloading anything. The raw sources are needed only to rebuild the panels with `build_panel.py` and `build_panel_ext.py`. `code/data/DATA_DESCRIPTION.md` describes each sample (period, countries, observations, means and standard deviations), by region and by country; the same tables are Tables A.1 and A.2 of the working paper.

## Requirements

**Python** 3.13 with numpy 2.5.3, scipy 1.18.1, pandas 3.0.5 and matplotlib 3.11.2, the four packages that the code imports (`pip install -r code/requirements.txt`). The econometrics is written out with numpy in `code/empirics/econ.py` and `econ_ext.py`, and the R data files of the Penn World Table and of the population projections are read by `code/empirics/rdata_reader.py`, so neither R, statsmodels nor pyreadr is needed.

**Julia** 1.13.1. `code/Project.toml` declares the project and its dependency on the vendored solver; `code/Manifest.toml` pins every package to the versions with which the shipped results were produced. Install once, from the folder that contains `code/`:

```
julia --project=code -e 'using Pkg; Pkg.instantiate()'
```

`code/vendor/DynamicDistributions/` is a verbatim copy of the solver's source (version 0.1.0), written by the author for several papers and released under the same licence; `VENDORED.md` beside it gives the SHA-256 of each of its files. `code/src/` needs only the Julia standard library.

**LaTeX** is needed by the figure scripts only: `code/figstyle.py` has matplotlib typeset the labels with pdflatex (packages amsmath and amssymb), through its pgf backend, so that the figures use the fonts of the paper. Any standard TeX distribution provides these. Table bodies and macro files are written as plain text.

## How to run

Each command is run from the folder named in its group. Julia scripts are run with the project in `code/`, which is `..` from `code/crra/` and `code/cara/`. With no argument, each Julia script uses the settings of the published run; the arguments below are the published settings, written out. Times are wall-clock times of the clean run described at the end of this file, on a machine with two cores, with two commands running at the same time.

### 1. Data to download (optional): the panels

```
cd code/empirics
python3 build_panel.py            # writes out/data/panel.csv
python3 build_panel_ext.py        # writes out/data/panel_ext.csv and out/data/panel5_ext.csv
```

### 2. Shipped data: the empirical results (about 6 minutes)

```
cd code/empirics
python3 analysis.py               # Tables 1, 5 and B.2, Figures 1 and D.1                          1 min
python3 lp_growth_path.py         # the path of growth after a growth shock, fed to the model       1 s
python3 stage_timing.py           # Tables C.1 to C.4, Figure C.1                                    3 min
python3 robustness.py             # Tables B.3, B.4, E.1 to E.5, F.1, F.2, Figure E.1; panel5_ext.csv   1.5 min
python3 persistence_and_regional_iv.py   # Tables E.6 and E.7, persistence_numbers.tex               5 s
python3 paper_tables.py           # Tables 2 and B.1                                                 1 s
python3 text_numbers.py           # text_numbers.tex: every empirical number quoted in the text      1 s
python3 data_description.py       # Tables A.1 and A.2 of the working paper, data/DATA_DESCRIPTION.md 1 s
```

`paper_tables.py`, `text_numbers.py` and `data_description.py` run no estimation: they format the results that the scripts before them leave in `out/data/`, and `data_description.py` stops if its counts differ from the counts of Table 1.

### 3. No data: steady states, wealth distributions and the closed form (about 40 minutes)

```
cd code/crra
julia --project=.. crra_sweep.jl moll                  # Table 3, baseline calibration           1.5 min
julia --project=.. crra_sweep.jl joneses               # Table 3, alternative calibration        1.5 min
python3 decompose.py moll                              # the decomposition of Table 4            1 s
python3 make_crra_tables.py                            # Tables 3 and 4, Figure 2                2 s
python3 grid_check.py                                  # grid_numbers.tex (Appendix A.3)          1 s
julia --project=.. crra_supply_curve.jl                # the regularity assumed in Remark 1       2.5 min
julia --project=.. crra_wealth_distribution.jl 4 4000  # wealth shares at γ = 4                   30 s
julia --project=.. crra_gamma_sweep.jl moll            # risk aversions 1 to 10                   2 min
julia --project=.. crra_gamma_sweep.jl joneses         #                                          2.5 min
julia --project=.. crra_boundary.jl moll               # the boundary θ*(γ) with income risk      3 min
julia --project=.. crra_boundary.jl joneses            #                                          2.5 min
julia --project=.. crra_gamma_zero.jl                  # the zero-slope risk aversion at θ = 0    40 s
python3 make_boundary_figure.py                        # Figure 3, boundary_numbers.tex           2 s

cd ../cara
julia --project=.. cara_constrained.jl                 # the exponential economy with a borrowing limit   3 min
julia --project=.. cara_wealth_distribution.jl 80 4000 0                                          3 min
python3 make_rg_tables.py                              # Figure 6, Tables G.1 and G.3             2 s

cd ..
julia src/make_results.jl                              # Table G.2, closed_numbers.tex (Section 6)       8 s
julia src/numbers.jl                                   # prints the quantities quoted in Appendix A.5    1 s
julia src/checks.jl                                    # prints the residual of the closed form          1 s
julia cara/bgp_one_sweep.jl                            # out/bgp_one_sweep.csv: the lemma on uniqueness of the balanced growth path is sufficient, not necessary   5 s
```

For risk aversions above 6 the value function near the borrowing limit is of the order of 10^12, its rounding exceeds the solver's absolute tolerance, and the value-function iteration cannot meet its stopping test. `crra/relative_crra.jl` then divides utility by a constant, which changes no choice, price or distribution, and the scripts use a smaller time step in that iteration (see `crra/README.md`). At risk aversions up to 6 the scripts use the settings of `crra_sweep.jl`.

### 4. No data: transitions and model panels (about 5 hours)

```
cd code/crra
julia --project=.. crra_transition.jl moll 4000 200 0.25          # nonlinear transitions                  40 min
julia --project=.. crra_transition_linear.jl 0.0625 100           # first-order responses to news          15 min
julia --project=.. crra_transition_linear.jl 0.125 100            #                                        7 min
python3 make_transition_lp.py                                     # local projections on model panels      13 min
python3 make_transition_figures.py                                # Figure 4, Tables H.1, H.2, transition_numbers.tex     5 s
julia --project=.. crra_transition_reference_linear.jl 0.0625 100 2:1,4:1 Inf,3,1,0.5,0.3,0.2,0.15,0.1,0.07,0.05,0.035,0.025   10 min
julia --project=.. crra_transition_reference_linear.jl 0.0625 200 2:1,4:1 Inf,0.05,0.035,0.025,0.015,0.01,0.005,0.002,0.001   20 min
julia --project=.. crra_transition_reference.jl 4000 2:1,4:1 Inf,1,0.3,0.1,0.05,0.025 permanent,lp                  30 min
julia --project=.. crra_transition_reference.jl 4000 2:1,4:1 0.015,0.005 permanent,lp                               12 min
python3 make_reference_lp.py                                      # the same projections, reference adjusting gradually   35 min
python3 make_reference_figures.py                                 # Figure 5, Table I.1, reference_numbers.tex            2 s
python3 make_fiveyear_slope.py                                    # Table I.2, fiveyear_numbers.tex                       36 min
python3 make_derived_numbers.py                                   # derived_numbers.tex                                   1 s
for c in 2:0 2:0.5 2:1 4:0 4:0.5 4:1; do julia --project=.. crra_transition_trend_linear.jl 0.0625 200 $c default; done   5-7 min per case
python3 make_trend_lp.py 50 1000                                  # Table J.1, Figures J.1 and J.2, trend_numbers.tex     17 min
python3 make_trend_lp.py --profile 300                            # the five-year slope against the decay of trend news   4 min
```

The four speeds computed on both horizons (Inf, 0.05, 0.035 and 0.025) are the check on the horizon: `make_reference_lp.py` uses the longer horizon for each speed and writes the largest difference between the two to `out/data/linear/reference_checks.csv`. The order matters. `crra_transition_linear.jl` and `crra_transition_reference_linear.jl` write the response files `out/linear/F_*.bin`, which are large binary intermediates and are not shipped; `make_transition_lp.py`, `make_reference_lp.py`, `make_fiveyear_slope.py` and `make_trend_lp.py` read them, and without them `make_transition_lp.py` skips every economy. `make_transition_figures.py` also reads the stored outputs of the check scripts listed below.

### Checks not needed for the tables

These scripts check the numerical methods. Their outputs are shipped in `crra/out/` and `cara/out/`, several are quoted in Appendix H of the working paper through `transition_numbers.tex`, and none produces a table or figure. They were not rerun in the clean run.

| Script | What it checks |
|---|---|
| `crra/crra_transition_checks.jl` | the household block reproduces the saddle path of a Ramsey model without risk; the two formulations of the keeping-up term agree |
| `crra/crra_transition_dtcheck.jl` | convergence of the two formulations of the keeping-up term in the time step |
| `crra/crra_transition_keepingup.jl` | the contribution of the keeping-up term, with the weight on average consumption frozen |
| `crra/crra_transition_newscheck.jl` | the first-order responses against the nonlinear transition |
| `crra/crra_transition_matched.jl` | the transition when model GDP growth, not trend growth, matches the estimated path |
| `crra/check_chat_after_jump.py` | detrended average consumption falls after news of a jump in the level of technology |
| `cara/checks_weil_hybrid.py`, `check_weil_limits.py`, `check_weil_constrained.py`, `check_saving_rates.py` | the closed form under recursive preferences, with and without a borrowing limit, and the accounting of saving rates across wealth |

`crra/out/data/_grid/` holds the grid-refinement evidence for the isoelastic economy (3,000 against 6,000 and 4,000 against 8,000 asset points).

## How a number reaches the paper

Every number of the paper that comes from a computation is written by a script into a macro file in `code/out/macros/` (for example `\enPhi` in `text_numbers.tex`, or `\bdGammaZeroMoll` in `boundary_numbers.tex`), and the paper reads these files. Table bodies (rows only, without caption) are written to `code/out/tables/`, figures to `code/out/figures/`. Every table body begins with a comment naming the script that wrote it. Nothing in `code/out/` is edited by hand.

## What produces each table and figure

The article and the working paper number Sections 1 to 9 and Appendix A in the same way. The working paper adds Tables A.1 and A.2 and Appendices B to K, whose numbers carry the letter of their appendix.

### Article

| Output | Script | File | Content |
|---|---|---|---|
| Table 1 | `empirics/analysis.py` | `tbl_emp_pooled.tex` | within-country slopes of saving on growth, five-year averages, three saving measures; mean-group and CCE estimators on annual data |
| Table 2 | `empirics/paper_tables.py` | `tbl_emp_ident.tex` | identification and the open economy: OLS, two-stage least squares with TFP growth and with regional growth as instruments, the components of national saving |
| Table 3 | `crra/make_crra_tables.py` (after `crra_sweep.jl`) | `tbl_crra_sweep.tex` | steady-state saving rate and r − g against trend growth, two calibrations, six preferences |
| Table 4 | `crra/make_crra_tables.py` (after `decompose.py`) | `tbl_crra_decomposition.tex` | the steady-state slope split into capital widening, the interest-rate effect and precaution |
| Table 5 | `empirics/analysis.py` | `tbl_emp_phi.tex` | national saving against growth and the real interest rate, and against r − g |
| Figure 1 | `empirics/analysis.py` | `fig_emp_lp.pdf` | panel local projections: saving after a growth shock, growth after a saving shock |
| Figure 2 | `crra/make_crra_tables.py` | `fig_crra_sweep.pdf` | steady-state saving rate and r − g against trend growth, baseline calibration |
| Figure 3 | `crra/make_boundary_figure.py` (after `crra_gamma_sweep.jl`, `crra_boundary.jl`) | `fig_crra_boundary.pdf` | where saving rises with growth: (a) the boundary θ*(γ), without risk (closed form) and with income risk; (b) the steady-state slope against risk aversion, 1 to 10 |
| Figure 4 | `crra/make_transition_figures.py` | `fig_crra_transition.pdf` | saving after a one-point growth shock: local projections on model panels against the data |
| Figure 5 | `crra/make_reference_figures.py` | `fig_crra_reference.pdf` | the same with a reference level that adjusts gradually, and the distance to the data against the half-life of the reference |
| Figure 6 | `cara/make_rg_tables.py` | `fig_rg_inequality.pdf` | r − g and the top 10 per cent share of wealth against trend growth |
| Table 6 | `crra/make_fiveyear_slope.py`, `make_transition_figures.py`, `make_reference_figures.py`, `make_trend_lp.py` | typeset in the paper from `fiveyear_numbers.tex`, `transition_numbers.tex`, `reference_numbers.tex` and `trend_numbers.tex` | the five-year slope and the distance to the data's local projection on model panels, with level news and with level and trend news |
| Section 5 | `crra/crra_gamma_zero.jl`, `make_boundary_figure.py` | `boundary_numbers.tex` | the zero-slope risk aversion under absolute consumption (2.10 baseline, 2.02 alternative) and the boundary with income risk |
| Appendix A.3 | `crra/grid_check.py` | `grid_numbers.tex` | changes in r − g when the asset grid is refined or widened |
| Appendix A.5 | `src/make_results.jl`; `src/numbers.jl` and `src/checks.jl` print to the screen | `tbl_closed_bgp.tex` (quoted, not typeset), `closed_numbers.tex` | the closed-form exponential economy |
| Numbers in the text | `empirics/text_numbers.py`, `analysis.py`, `persistence_and_regional_iv.py`; `crra/make_transition_figures.py`, `make_reference_figures.py`, `make_fiveyear_slope.py`, `make_derived_numbers.py`, `make_trend_lp.py` | `text_numbers.tex`, `empirics_numbers.tex`, `persistence_numbers.tex`, `transition_numbers.tex`, `reference_numbers.tex`, `fiveyear_numbers.tex`, `derived_numbers.tex`, `trend_numbers.tex` | every computed number quoted in the text |

### Working paper only

| Output | Script | File | Content |
|---|---|---|---|
| Tables A.1, A.2 | `empirics/data_description.py` | `tbl_dd_samples.tex`, `tbl_dd_regions.tex` | the samples, and the main sample by region |

### Working paper, Appendices B to K

| Output | Script | File | Content |
|---|---|---|---|
| Table B.1 | `empirics/paper_tables.py` (after `stage_timing.py`) | `tbl_emp_stage_short.tex` | growth and saving by stage of development |
| Table B.2 | `empirics/analysis.py` | `tbl_emp_eras.tex` | twenty advanced economies by period, from 1870 |
| Table B.3 | `empirics/robustness.py` | `tbl_rob_gradient.tex` | the development gradient with financial depth and demographics |
| Table B.4 | `empirics/robustness.py` | `tbl_rob_steepening.tex` | the post-1974 steepening under six sample variations |
| Tables C.1 to C.4 | `empirics/stage_timing.py`, `paper_tables.py` | `tbl_emp_stage_timing.tex`, `_fe`, `_threshold`, `_crossers` | stage regressions: four timings, fixed effects, threshold regressions, countries crossing 40 per cent of US income |
| Tables E.1, E.2 | `empirics/robustness.py` | `tbl_rob_decomp.tex`, `tbl_rob_decomp_other.tex` | national saving and its components |
| Table E.3 | `empirics/robustness.py` | `tbl_rob_controls.tex` | the slope under controls |
| Tables E.4, E.5 | `empirics/robustness.py` | `tbl_rob_iv_main.tex`, `tbl_rob_iv_components.tex` | instrumental variables: Anderson-Rubin sets, first-stage F statistics, components |
| Table E.6 | `empirics/persistence_and_regional_iv.py` | `tbl_rob_iv_regional.tex` | the regional-growth instrument |
| Table E.7 | `empirics/persistence_and_regional_iv.py` | `tbl_rob_lp_order.tex` | local projections with current saving controlled, and other orderings |
| Table F.1 | `empirics/robustness.py` | `tbl_rob_gradient_euro.tex` | the gradient with euro-area broad money |
| Table F.2 | `empirics/robustness.py` | `tbl_rob_credit_jst.tex` | private credit and dependency, eighteen Macrohistory economies |
| Table G.1 | `cara/make_rg_tables.py` | `tbl_rg_cara.tex` | the exponential case: Φ and the saving rate, with and without a borrowing limit; wealth shares and inequality |
| Table G.2 | `src/make_results.jl` | `tbl_sensitivity.tex` | sensitivity of the exponential closed form |
| Table G.3 | `cara/make_rg_tables.py` | `tbl_rg_crra.tex` | isoelastic utility, γ = 2, absolute and relative consumption |
| Tables H.1, H.2 | `crra/make_transition_figures.py` | `tbl_crra_transition.tex`, `tbl_crra_transition_oa.tex` | transitions: model local projections, a permanent rise in growth, three news processes |
| Table I.1 | `crra/make_reference_figures.py` | `tbl_crra_reference.tex` | a reference level that adjusts gradually, for each speed |
| Table I.2 | `crra/make_fiveyear_slope.py` | `tbl_fiveyear_slope.tex` | the five-year and ten-year regressions on model panels |
| Table J.1 | `crra/make_trend_lp.py` | `tbl_trend_shocks.tex` | model panels with news about trend growth |
| Figure C.1 | `empirics/stage_timing.py` | `fig_emp_binscatter_pre.pdf` | saving against growth by stage |
| Figure D.1 | `empirics/analysis.py` | `fig_emp_breaks.pdf` | country-level structural breaks |
| Figure E.1 | `empirics/robustness.py` | `fig_rob_lp_decomp.pdf` | responses of saving, investment and the current account |
| Figures J.1, J.2 | `crra/make_trend_lp.py` | `fig_crra_transition_trend.pdf`, `fig_crra_reference_trend.pdf` | Figures 4 and 5(c) with news about trend growth |

`analysis.py` and `paper_tables.py` also write a few tables and figures that the current version of the paper does not use (`fig_emp_binscatter.pdf`, `fig_emp_threshold.pdf`, `tbl_emp_stage.tex`, written by `analysis.py`, and `tbl_emp_stage_pre.tex`, written by `paper_tables.py`); `src/make_results.jl` writes `code/out/data/saving_growth.csv` and `growth_shock.csv`, which no figure of the current version reads. `empirics/stage_start.py` writes `tbl_emp_stage_start.tex` and `fig_emp_binscatter_start.pdf`, which the paper does not use either. `stage_start.py` measures income in the first year of each period. `stage_timing.py` supersedes `stage_start.py` and measures income in the year before the period. Three more scripts are kept for the record and produce no output of the paper: `cara/make_cara_tables.py`, which `make_rg_tables.py` replaced, `cara/supply_curve.jl`, which prints the asset supply used to choose the bisection bracket and the top of the asset grid, and `src/explore.jl`, an exploration helper for the closed-form economy.

### The solvers behind these scripts

| Script | What it solves |
|---|---|
| `src/joneses_model.jl`, `src/dynamics.jl` | the closed-form exponential economy: balanced growth paths, the dynamic system, the stable manifold |
| `crra/crra_sweep.jl`, `crra/relative_crra.jl`, `crra/steady_state_common.jl` | steady states of the isoelastic economy: implicit upwind finite differences for the Hamilton-Jacobi-Bellman and Kolmogorov forward equations, bisection on the interest rate |
| `crra/crra_wealth_distribution.jl`, `cara/cara_wealth_distribution.jl` | stationary wealth distributions |
| `crra/crra_transition.jl` | perfect-foresight transitions along an announced growth path: quasi-Newton iteration with a Jacobian from the fake-news algorithm |
| `crra/crra_transition_linear.jl`, `crra_transition_reference_linear.jl`, `crra_transition_trend_linear.jl` | first-order responses to news about the level of technology and about trend growth, on a fine time grid |
| `crra/crra_transition_reference.jl` | the economy with a reference stock of past average consumption, dR/dt = ν(C − R) |
| `crra/make_transition_lp.py`, `make_reference_lp.py`, `make_trend_lp.py` | model panels with the data's countries and years, the data's local projections on them, and the fitted variance of measurement error |
| `cara/cara_constrained.jl` | the exponential economy with a borrowing limit, in general equilibrium |
| `empirics/econ.py`, `econ_ext.py` | the estimators: two-way fixed effects, clustered and Driscoll-Kraay standard errors, mean group and CCE, threshold regressions, break tests, local projections, two-stage least squares, Anderson-Rubin sets, wild-cluster bootstrap |
| `empirics/rdata_reader.py`, `oilfin.py` | the reader of R data files; the list of oil exporters and financial centres |

## Random seeds

Every random draw is seeded, so every p-value and every simulated panel is reproduced to the last digit: the wild-cluster bootstrap (`econ_ext.py`, seed 7), the threshold bootstraps (`econ_ext.py`, 11; `econ.py`, 1), the break test (`econ.py`, 0), the model panels (`make_transition_lp.py`, 12345) and the five-year regressions on model panels (`make_fiveyear_slope.py`, 20261110). The per-country placebo in `analysis.py` seeds from the country code. All use numpy's `default_rng` (PCG64). No Julia script draws random numbers.

## The clean run

The package was run from a clean copy on 23 November 2026, in a Linux container with two cores and 7 GB of memory, with Python 3.13.18 (numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, matplotlib 3.11.2) and Julia 1.13.1. Every command of groups 2 to 4 was run as written above and ended without error; the whole run took about four and a half hours of wall-clock time, with two commands at a time. The vendored solver was loaded without its plotting and file-output modules (which import CSV, DataFrames and Plots, packages that could not be installed in that container); no script of this package calls them, and the numerical code was unchanged.

What the run reproduced:
- Every table body in `code/out/tables/` and every macro file in `code/out/macros/` that the paper reads is identical, byte for byte, to the file the paper was compiled from, with two exceptions. Three convergence diagnostics in `transition_numbers.tex` (`\trMaxGapPerm`, `\trConvHorPermZero`, `\trConvHorPermRest`) differ in their last digit (for example 8 x 10^-6 against 10^-5). Appendix H of the working paper quotes the first two, and the paper does not quote the third. They concern the permanent rise in growth under absolute consumption, the one transition whose iteration stops falling above its tolerance, where the stopping point depends on rounding. Likewise `\trendCheckMax` in `trend_numbers.tex`, the largest difference in a check that is zero up to rounding, is 5 x 10^-16 against 6 x 10^-16. Such small differences between machines are to be expected in an iterative computation, and they change no conclusion.
- Every figure is identical, as an image, to the figure of the paper (the PDF files differ only in their creation date).
- The CSV files under the `out/data/` folders are identical to the CSV files of the published run, except the summaries and paths of the main transition run, which differ in late digits and feed the diagnostics above, and the projections of the economy with a gradually adjusting reference, which differ in the thirteenth decimal place. `cara/out/data/cara_constrained.csv` also contains rows for the borrowing limits of 5 and 10 times average consumption, which the script computes and which no table uses.

The outputs shipped in this package are the outputs of the clean run, so `transition_numbers.tex` and `trend_numbers.tex` carry the clean-run values of the four macros named above; every other output file is identical to the one the paper was compiled from. Not rerun: the two panel builders of group 1 (the raw data are not shipped), and the check scripts listed above, whose stored outputs `make_transition_figures.py` reads. The logs of the run are in `code/out/cleanrun_2026-11-23/`.

On 27 November 2026, after the clean run, the comments and printed messages of ten scripts were changed to give the table numbers of the working paper. The code that computes was not changed, so the shipped outputs are still the outputs of the scripts as shipped.

## Licences

The code is released under the MIT licence (`code/LICENSE`), including the vendored solver (`code/vendor/DynamicDistributions/LICENSE`); the outputs in `code/out/` and in the `out/` folders under the CC BY 4.0 licence. The data belong to their providers, under the terms given in `code/data/README.md`; the built panels are derived from them and carry their terms. Details in `code/LICENSES.md`.
