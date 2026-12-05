# Code

Start at the top-level `../README.md`: it has the libraries, the data sources, the run order from a clean checkout,
the computational cost, and the table by table and figure by figure map from script to output. This file holds only
what belongs at code level.

## Layout

| Folder | Language | What is in it |
|---|---|---|
| `src/` | Julia, standard library only | The closed-form exponential economy of Appendix A.5, solved on paper and checked numerically |
| `cara/` | Julia and Python | The same economy with a borrowing limit, solved in general equilibrium, and its wealth distribution |
| `crra/` | Julia and Python | The isoelastic economy: steady states, wealth distribution and perfect-foresight transitions |
| `empirics/` | Python | The international panel, the growth-saving regressions and the local projections |
| `out/` | outputs | The table bodies, figures and macro files that the paper reads, and the logs of the clean run |
| `vendor/` | Julia | A copy of the DynamicDistributions solver; see `vendor/DynamicDistributions/VENDORED.md` |

Each of `cara/`, `crra/` and `empirics/` has its own `out/` folder holding the outputs and the run log of every
script in it. Within each of them the produced machine-readable files (`.csv`, `.json`) are under `out/data/`,
keeping whatever subdirectory they belong to (`crra/out/data/_grid/`, `out/data/linear/`, `out/data/transitions/`);
the run logs and text reports stay in `out/` itself. Each module defines a second path constant (`DAT`, `dat`,
`TRD`, `LND`) beside its `OUT`/`out` for that folder.
Those outputs are distributed, so the tables and figures can be rebuilt without re-solving anything.
The one exception is noted in the top-level README: the fine-grid binary intermediates
`crra/out/linear/F_*_{x,s}_*.bin` are not distributed.

## Reading a script

Every script in `src/`, `cara/`, `crra/` and `empirics/` begins with a header saying what it computes or plots, which
table, figure or appendix of the paper it feeds, what it reads, what it writes, and how it is run. The header is the
authoritative description; this README does not repeat it.

## Conventions inside the code

- Julia scripts in `cara/` and `crra/` take their settings as positional command-line arguments, in the order given
  in their `Usage:` line, and fall back to the settings of the published runs when called with none.
- The two economies are referred to by calibration name: `moll` (income 1 or 2, spells of three years) and `joneses`
  (income plus or minus one sixth of the mean, spells of ten years). `moll` is the baseline of the paper.
- Preferences are indexed by the curvature `gamma` and the weight `theta` on relative consumption, and the inverse
  long-run elasticity of intertemporal substitution is `kappa = theta + (1 - theta) gamma`. Run tags spell the pair
  as `<gamma>-<theta>`, for instance `4-0.5`.
- Output file names carry the settings that produced them: `na` the number of asset-grid points, `T` the horizon in
  years, `dt` the time step. Comparing two files with different `na` or `dt` is the convergence check.
- Scripts never overwrite another script's outputs. A script that supersedes an earlier one writes under its own
  name, and the earlier outputs stay where they are.
- `crra/make_transition_figures.py` concatenates the main run of a tag with any single-case runs of the same tag and
  keeps the last, which is how a long run that was interrupted was completed case by case.
