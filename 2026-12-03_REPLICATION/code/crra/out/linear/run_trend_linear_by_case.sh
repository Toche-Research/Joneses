#!/bin/bash
# Run from code/: the trend-news cases 4:0, 4:0.5, 2:1 and 4:1, one per process (one process for all cases needs
# more than 8 GB of memory; the cases 2:0 and 2:0.5 are written by run_linear_news.sh).
cd "$(dirname "$0")/../../.."   # code/
L=crra/out/linear
for c in 4:0 4:0.5 2:1 4:1; do
  { time julia --project=. crra/crra_transition_trend_linear.jl 0.0625 200 $c default ; } > $L/log_trend_linear_${c/:/-}.txt 2>&1
done
