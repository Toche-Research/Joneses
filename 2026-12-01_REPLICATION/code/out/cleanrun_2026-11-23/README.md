# Logs of the clean run of 23 November 2026

`STEPS_*.log`: one line per command, with the time it ended (UTC), the folder it ran in, the command, its wall-clock time and its exit status. `A`, `B1`, `B2a` to `B2d` and `B3` are the successive groups of the run; the other files are the full output of each group.

`STEPS_B2b_superseded.log` records a first pass at the reference-level steps that was stopped and repeated: it had followed the earlier README, which listed the two runs of `crra_transition_reference_linear.jl` with fewer adjustment speeds than the published results used (the commands in the top-level README are now those of the published runs). In `STEPS_B2a.log`, the first run of `crra_transition_reference_linear.jl 0.0625 200` ended with status 137 (stopped for lack of memory while another job ran); it was repeated and ended normally (`STEPS_B2a.log`, `STEPS_B2c.log`).
