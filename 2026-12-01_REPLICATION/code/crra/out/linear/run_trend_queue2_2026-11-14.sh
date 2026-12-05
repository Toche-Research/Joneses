#!/bin/bash
# Second queue (14 November 2026): the trend-news cases one per process, after the first queue's process ran out of
# memory on its third case (the first two cases, 2:0 and 2:0.5, were written by the first queue).
cd "$(dirname "$0")/../../.."   # code/
L=crra/out/linear
for c in 4:0 4:0.5 2:1 4:1; do
  { time julia --project=. crra/crra_transition_trend_linear.jl 0.0625 200 $c default ; } > $L/log_trend_linear_${c/:/-}_2026-11-14.txt 2>&1
done
echo QUEUE2 DONE > $L/queue2_done.txt
