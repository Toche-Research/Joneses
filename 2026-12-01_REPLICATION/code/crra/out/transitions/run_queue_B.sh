#!/bin/bash
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/../.."
J="julia --project=.."
$J crra_transition_dtcheck.jl 4000 > out/transitions/log_dtcheck_na4000.txt 2>&1
$J crra_transition_keepingup.jl 4000 > out/transitions/log_keepingup_na4000.txt 2>&1
$J crra_transition.jl moll 2000 200 0.25 2:1,4:0 > out/transitions/log_moll_na2000_T200_dt0.25.txt 2>&1
echo QUEUE_B_DONE
