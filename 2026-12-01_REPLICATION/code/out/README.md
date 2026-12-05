# code/out

The files that the paper reads, all written by the scripts; nothing here is edited by hand.

| Folder | What it holds |
|---|---|
| `tables/` | table bodies (rows only); the caption and the label are in the paper. Each begins with a comment naming its script |
| `figures/` | figure PDFs |
| `macros/` | LaTeX macro files: every computed number quoted in the text is defined here |
| `data/` | two series written by `src/make_results.jl` |
| `bgp_one_sweep.csv` | written by `cara/bgp_one_sweep.jl` |
| `cleanrun_2026-11-23/` | the logs of the clean run described in the top-level `README.md` |

The top-level `README.md` maps each file to its script and to the table, figure or appendix of the paper that uses it.
