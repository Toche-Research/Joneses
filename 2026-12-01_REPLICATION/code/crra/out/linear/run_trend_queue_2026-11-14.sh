#!/bin/bash
# Queue run on 14 November 2026 in the cloud workspace (Julia 1.13.1), from code/: regenerates the level-news response
# files (not distributed) and computes the new trend-news response files. Each step's log is beside this file.
cd "$(dirname "$0")/../../.."   # code/
L=crra/out/linear
{ time julia --project=. crra/crra_transition_linear.jl 0.0625 100 2:0,2:0.5,4:0,4:0.5,4:1 4000 ; } > $L/log_regen_level_2026-11-14.txt 2>&1
{ time julia --project=. crra/crra_transition_reference_linear.jl 0.0625 100 2:1,4:1 3,1,0.5,0.3,0.2,0.15,0.1,0.07 4000 ; } > $L/log_regen_reference_T100_2026-11-14.txt 2>&1
{ time julia --project=. crra/crra_transition_reference_linear.jl 0.0625 200 2:1,4:1 Inf,0.05,0.035,0.025,0.015,0.01,0.005,0.002,0.001 4000 ; } > $L/log_regen_reference_T200_2026-11-14.txt 2>&1
{ time julia --project=. crra/crra_transition_trend_linear.jl 0.0625 200 all default ; } > $L/log_trend_linear_2026-11-14.txt 2>&1
echo QUEUE DONE >> $L/log_trend_linear_2026-11-14.txt
