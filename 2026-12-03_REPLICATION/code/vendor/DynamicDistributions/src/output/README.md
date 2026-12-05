# src/output/

Writing a run to disk. `output.jl` is the master file. `report.jl` writes the human-readable
`configuration.txt`, which lists every parameter with its full path, value and meaning, together
with the derived quantities, results and convergence information. `backup.jl` holds
`run_simulation`, which solves a `Simulation` and writes the complete, reproducible backup
directory. `policy_output.jl` writes the extra data files of a redistribution experiment.

`compare.jl` and `compare_policies.jl` compare saved runs side by side. Both read everything back
from the runs' own `results.toml` and `data/*.csv` files, so any set of runs, of any age or model,
can be compared without re-solving.
