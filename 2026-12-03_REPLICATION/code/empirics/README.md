# code/empirics

The empirical analysis: Section 2 of the paper, Tables A.1 and A.2 and Appendices B to F of the working paper (Python: numpy, pandas, scipy, matplotlib). Every script begins with a header saying what it computes, what it reads and what it writes; some headers number tables as in an earlier version, and the top-level `README.md` gives the current numbers.

## Run order (from `code/empirics/`)

| Step | Command | Time | Writes (table bodies and macro files go to `../out/`) |
|---|---|---|---|
| 1 | `python3 build_panel.py`, `python3 build_panel_ext.py` | | the panels in `out/data/`; only with the raw data of `../data/` (the built panels are shipped) |
| 2 | `python3 analysis.py` | 1 min | Tables 1, 5 and B.2, Figures 1 and D.1, `empirics_numbers.tex`, `out/data/results.json` |
| 3 | `python3 lp_growth_path.py` | 1 s | `out/data/lp_growth_on_growth.csv`, the path of growth fed to the model |
| 4 | `python3 stage_timing.py` | 3 min | Tables C.1 to C.4, Figure C.1, `out/data/results_stage.json` |
| 5 | `python3 robustness.py` | 1.5 min | Tables B.3, B.4, E.1 to E.5, F.1 and F.2, Figure E.1, `out/data/robustness.json`, `out/data/panel5_ext.csv` |
| 6 | `python3 persistence_and_regional_iv.py` | 5 s | Tables E.6 and E.7, the regional-instrument rows of Table 2, `persistence_numbers.tex`, `out/data/persistence_iv.json` |
| 7 | `python3 paper_tables.py` | 1 s | Tables 2 and B.1, from the results of steps 2 to 6 |
| 8 | `python3 text_numbers.py` | 1 s | `text_numbers.tex`, every empirical number quoted in the text |
| 9 | `python3 data_description.py` | 1 s | Tables A.1 and A.2 of the working paper, `../data/DATA_DESCRIPTION.md`; stops if its counts differ from those of Table 1 |

`econ.py` and `econ_ext.py` hold the estimators, `rdata_reader.py` reads the R data files of the Penn World Table and of the population projections, and `oilfin.py` lists the oil exporters and financial centres excluded from the preferred samples.

Rounding: a number that the text gives at two decimals is the table's three-decimal entry rounded half up (`text_numbers.py`, function `rnd`), so text and tables agree. The two ends of an Anderson-Rubin set are located by bisection between the last accepted and the first rejected point of the grid (`econ_ext.iv_fe`, `ar_exact`) and rounded outward (`econ_ext.ar_round_out`).
