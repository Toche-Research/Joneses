#!/bin/bash
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/../.."
J="julia --project=.."
$J crra_transition.jl moll 4000 200 0.25 4:1 > out/transitions/log_moll_na4000_T200_dt0.25_4-1.txt 2>&1
$J crra_transition_checks.jl 4000 > out/transitions/log_checks_na4000.txt 2>&1
$J crra_transition_matched.jl 4000 > out/transitions/log_matched_na4000.txt 2>&1
$J crra_transition.jl moll 4000 200 0.125 2:1,4:0 > out/transitions/log_moll_na4000_T200_dt0.125.txt 2>&1
$J crra_transition.jl moll 4000 300 0.25 2:1,4:0 > out/transitions/log_moll_na4000_T300_dt0.25.txt 2>&1
echo QUEUE_A_DONE
