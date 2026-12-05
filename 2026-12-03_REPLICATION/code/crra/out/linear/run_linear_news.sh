#!/bin/bash
# Run from code/ (Julia 1.13.1): computes the level-news response files (not distributed), the reference
# responses and the trend-news response files. Each step's log is beside this file. The trend-news step runs
# all cases in one process; on a machine with 8 GB it completes the cases 2:0 and 2:0.5, and
# run_trend_linear_by_case.sh runs the other cases one per process.
cd "$(dirname "$0")/../../.."   # code/
L=crra/out/linear
{ time julia --project=. crra/crra_transition_linear.jl 0.0625 100 2:0,2:0.5,4:0,4:0.5,4:1 4000 ; } > $L/log_level_T100.txt 2>&1
{ time julia --project=. crra/crra_transition_reference_linear.jl 0.0625 100 2:1,4:1 3,1,0.5,0.3,0.2,0.15,0.1,0.07 4000 ; } > $L/log_reference_T100.txt 2>&1
{ time julia --project=. crra/crra_transition_reference_linear.jl 0.0625 200 2:1,4:1 Inf,0.05,0.035,0.025,0.015,0.01,0.005,0.002,0.001 4000 ; } > $L/log_reference_T200.txt 2>&1
{ time julia --project=. crra/crra_transition_trend_linear.jl 0.0625 200 all default ; } > $L/log_trend_linear_2-0_2-0.5.txt 2>&1
echo QUEUE DONE >> $L/log_trend_linear_2-0_2-0.5.txt
